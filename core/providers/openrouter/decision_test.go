package openrouter_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	bifrost "github.com/maximhq/bifrost/core"
	"github.com/maximhq/bifrost/core/providers/openrouter"
	"github.com/maximhq/bifrost/core/providers/typesafe"
	providerUtils "github.com/maximhq/bifrost/core/providers/utils"
	"github.com/maximhq/bifrost/core/schemas"
)

const decisionResponseBody = `{
  "id": "gen-dec-1",
  "model": "typesafe/jev-1.13-20260917",
  "provider": "TypeSafe",
  "answers": {
    "is_frustrated": {"type": "noul", "noul": 0.96},
    "category": {"type": "choice", "choice": "billing", "confidence": 0.9, "probabilities": {"billing": 0.95, "other": 0.05}},
    "urgency": {"type": "score", "score": 0.99, "confidence": 0.98, "probabilities": {"0": 0.01, "1": 0.99}, "legend": {"0": "can wait a week", "1": "needs a reply today"}}
  },
  "usage": {"input_tokens": 476, "output_tokens": 70, "cost": 0.000019992}
}`

func newDecisionTestProvider(baseURL string) *openrouter.OpenRouterProvider {
	return openrouter.NewOpenRouterProvider(&schemas.ProviderConfig{
		NetworkConfig: schemas.NetworkConfig{BaseURL: baseURL},
	}, bifrost.NewDefaultLogger(schemas.LogLevelError))
}

func newDecisionRequest(model string) *schemas.BifrostDecisionRequest {
	return &schemas.BifrostDecisionRequest{
		Provider: schemas.OpenRouter,
		Model:    model,
		Input:    schemas.DecisionInput{Text: schemas.Ptr("I was double charged and nobody replied. I want a refund today.")},
		Questions: []schemas.DecisionQuestion{
			{Type: schemas.DecisionTypePredicate, Name: schemas.Ptr("is_frustrated"), Instructions: schemas.NewDecisionText("Is the customer frustrated?")},
			{Type: schemas.DecisionTypeChoice, Name: schemas.Ptr("category"), Instructions: schemas.NewDecisionText("Pick the ticket category"), Choices: []schemas.DecisionChoice{
				{Value: schemas.DecisionScalar{Str: schemas.Ptr("billing")}, Description: schemas.NewDecisionText("charges and refunds")},
				{Value: schemas.DecisionScalar{Str: schemas.Ptr("other")}, Description: schemas.NewDecisionText("anything else")},
			}},
			{Type: schemas.DecisionTypeScore, Name: schemas.Ptr("urgency"), Instructions: schemas.NewDecisionText("Rate how urgently this needs a human reply"), Levels: []schemas.DecisionLevel{
				{Label: "0", Description: schemas.NewDecisionText("can wait a week")},
				{Label: "1", Description: schemas.NewDecisionText("needs a reply today")},
			}},
		},
	}
}

func TestDecision_TypesafeModelUsesNativeEndpoint(t *testing.T) {
	for _, model := range []string{"typesafe/jev-1.13", "~typesafe/jev-latest"} {
		t.Run(model, func(t *testing.T) {
			var capturedPath, capturedAuth string
			var capturedBody map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				capturedPath = r.URL.Path
				capturedAuth = r.Header.Get("Authorization")
				body, _ := io.ReadAll(r.Body)
				if err := json.Unmarshal(body, &capturedBody); err != nil {
					t.Errorf("request body is not JSON: %v", err)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = fmt.Fprint(w, decisionResponseBody)
			}))
			defer server.Close()

			provider := newDecisionTestProvider(server.URL)
			ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
			key := schemas.Key{Value: schemas.SecretVar{Val: "test-api-key"}}
			resp, bifrostErr := provider.Decision(ctx, key, newDecisionRequest(model))
			if bifrostErr != nil {
				t.Fatalf("Decision: %v", bifrostErr.Error.Message)
			}

			if capturedPath != "/alpha/decisions" {
				t.Errorf("path = %q, want /alpha/decisions", capturedPath)
			}
			if capturedAuth != "Bearer test-api-key" {
				t.Errorf("Authorization = %q", capturedAuth)
			}
			if capturedBody["model"] != model {
				t.Errorf("wire model = %v, want %q", capturedBody["model"], model)
			}
			question := capturedBody["questions"].(map[string]any)["category"].(map[string]any)
			if question["type"] != "choice" || question["kind"] != nil {
				t.Errorf("wire question must use the native type field, got %v", question)
			}

			if resp.ID != "gen-dec-1" {
				t.Errorf("id = %q, want generation id", resp.ID)
			}
			if resp.Model != "typesafe/jev-1.13-20260917" {
				t.Errorf("model = %q, want resolved upstream model", resp.Model)
			}
			if len(resp.Answers) != 3 {
				t.Fatalf("answers = %+v", resp.Answers)
			}
			frustrated, category, urgency := resp.Answers[0], resp.Answers[1], resp.Answers[2]
			if *frustrated.Probability != 0.96 || *category.Choice.Str != "billing" || *urgency.Score != 0.99 {
				t.Errorf("answers not preserved: %+v", resp.Answers)
			}
			if category.Probabilities[0].Probability != 0.95 || *category.Probabilities[0].Value.Str != "billing" || *category.Confidence != 0.9 {
				t.Errorf("choice probabilities or confidence lost: %+v", category)
			}
			if urgency.Legend["1"] != "needs a reply today" {
				t.Errorf("score legend lost: %+v", urgency)
			}
			if resp.Usage == nil || resp.Usage.PromptTokens != 476 || resp.Usage.CompletionTokens != 70 || resp.Usage.TotalTokens != 546 {
				t.Fatalf("usage tokens = %+v", resp.Usage)
			}
			if resp.Usage.Cost == nil || resp.Usage.Cost.TotalCost != 0.000019992 {
				t.Errorf("billed cost not carried: %+v", resp.Usage.Cost)
			}
		})
	}
}

// TestDecision_EveryModelReachesNativeEndpoint pins that OpenRouter, not
// Bifrost, decides which models its decisions endpoint serves: every model is
// sent there, including one with no TypeSafe name (a newly served decisions
// model such as Clef, or a chat model OpenRouter rejects itself) and one whose
// datasheet row says it does not serve decisions.
func TestDecision_EveryModelReachesNativeEndpoint(t *testing.T) {
	var calls []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var wire map[string]any
		_ = json.Unmarshal(body, &wire)
		calls = append(calls, fmt.Sprintf("%s %v", r.URL.Path, wire["model"]))
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, decisionResponseBody)
	}))
	defer server.Close()

	notDecisions := false
	schemas.SetCapabilityResolver(func(_ schemas.ModelProvider, model string) *schemas.ModelCapabilities {
		if model == "typesafe/jev-router" {
			return &schemas.ModelCapabilities{SupportsDecisions: &notDecisions}
		}
		return nil
	})
	t.Cleanup(func() { schemas.SetCapabilityResolver(nil) })

	provider := newDecisionTestProvider(server.URL)
	key := schemas.Key{Value: schemas.SecretVar{Val: "test-api-key"}}
	for _, model := range []string{"cloudflare/clef", "openai/gpt-4o", "typesafe/jev-router", "~typesafe/jev-latest"} {
		t.Run(model, func(t *testing.T) {
			calls = nil
			ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
			if _, bifrostErr := provider.Decision(ctx, key, newDecisionRequest(model)); bifrostErr != nil {
				t.Fatalf("expected the native endpoint, got %v", bifrostErr.Error.Message)
			}
			if len(calls) != 1 || calls[0] != "/alpha/decisions "+model {
				t.Errorf("expected one native call for %s, got %v", model, calls)
			}
		})
	}
}

func TestDecision_UpstreamErrorPreserved(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusPaymentRequired)
		_, _ = fmt.Fprint(w, `{"error":{"code":402,"message":"Insufficient credits. Add more using https://openrouter.ai/credits"}}`)
	}))
	defer server.Close()

	provider := newDecisionTestProvider(server.URL)
	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	_, bifrostErr := provider.Decision(ctx, schemas.Key{}, newDecisionRequest("typesafe/jev-1.13"))
	if bifrostErr == nil || bifrostErr.StatusCode == nil || *bifrostErr.StatusCode != http.StatusPaymentRequired {
		t.Fatalf("expected upstream 402, got %+v", bifrostErr)
	}
	if !strings.Contains(bifrostErr.Error.Message, "Insufficient credits") {
		t.Errorf("upstream message lost: %q", bifrostErr.Error.Message)
	}
}

func TestToBifrostDecisionResponse_CostOnlyWhenBilled(t *testing.T) {
	request := &schemas.BifrostDecisionRequest{Questions: []schemas.DecisionQuestion{
		{Type: schemas.DecisionTypePredicate, Name: schemas.Ptr("is_spam"), Instructions: schemas.NewDecisionText("Is this spam?")},
	}}
	tests := []struct {
		name string
		cost *float64
	}{
		{"absent", nil},
		{"zero", schemas.Ptr(0.0)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var native openrouter.OpenRouterDecisionResponse
			if err := json.Unmarshal([]byte(`{"model":"typesafe/jev-1.13","answers":{"is_spam":{"type":"noul","noul":0.2}},"usage":{"input_tokens":3,"output_tokens":0}}`), &native); err != nil {
				t.Fatal(err)
			}
			native.Usage.Cost = tt.cost
			resp, bifrostErr := openrouter.ToBifrostDecisionResponse(&native, request)
			if bifrostErr != nil {
				t.Fatalf("ToBifrostDecisionResponse: %v", bifrostErr.Error.Message)
			}
			if resp.Usage == nil || resp.Usage.PromptTokens != 3 {
				t.Fatalf("token usage lost: %+v", resp.Usage)
			}
			if resp.Usage.Cost != nil {
				t.Errorf("cost must stay nil so the datasheet prices the request, got %+v", resp.Usage.Cost)
			}
		})
	}
}

func TestToBifrostDecisionResponse_Refusal(t *testing.T) {
	request := newDecisionRequest("openai/gpt-6-luna-decisions")
	for _, tc := range []struct {
		name    string
		answers string
		refused []int
		wantErr string
	}{
		{
			name:    "mixed answers",
			answers: `{"is_frustrated":{"type":"noul","noul":0.92},"category":{"type":"refusal"},"urgency":{"type":"score","score":0.99,"confidence":0.98}}`,
			refused: []int{1},
		},
		{
			name:    "all refused",
			answers: `{"is_frustrated":{"type":"refusal"},"category":{"type":"refusal"},"urgency":{"type":"refusal"}}`,
			refused: []int{0, 1, 2},
		},
		{
			name:    "refusal carries no score or metadata",
			answers: `{"is_frustrated":{"type":"refusal","noul":0.92,"confidence":0.9},"category":{"type":"refusal","choice":"billing","probabilities":{"billing":0.9}},"urgency":{"type":"refusal","score":0.99,"legend":{"1":"urgent"}}}`,
			refused: []int{0, 1, 2},
		},
		{
			name:    "missing answer",
			answers: `{"is_frustrated":{"type":"refusal"},"category":{"type":"refusal"}}`,
			wantErr: "no answer for question \"urgency\"",
		},
		{
			name:    "unexpected answer type",
			answers: `{"is_frustrated":{"type":"refusal"},"category":{"type":"score","score":0.9},"urgency":{"type":"refusal"}}`,
			wantErr: "answered question \"category\" as \"score\"; expected \"choice\"",
		},
		{
			name:    "null answer",
			answers: `{"is_frustrated":null,"category":{"type":"refusal"},"urgency":{"type":"refusal"}}`,
			wantErr: "expected \"noul\"",
		},
		{
			name:    "missing choice value",
			answers: `{"is_frustrated":{"type":"refusal"},"category":{"type":"choice"},"urgency":{"type":"refusal"}}`,
			wantErr: "choice answer for question \"category\" carries no value",
		},
		{
			name:    "out of range probability",
			answers: `{"is_frustrated":{"type":"noul","noul":1.2},"category":{"type":"refusal"},"urgency":{"type":"refusal"}}`,
			wantErr: "outside [0,1]",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var native openrouter.OpenRouterDecisionResponse
			body := fmt.Sprintf(`{"id":"gen-refusal","model":"fixture-model","answers":%s,"usage":{"input_tokens":42,"output_tokens":3,"cost":0.00002}}`, tc.answers)
			if err := json.Unmarshal([]byte(body), &native); err != nil {
				t.Fatal(err)
			}
			response, bifrostErr := openrouter.ToBifrostDecisionResponse(&native, request)
			if tc.wantErr != "" {
				if response != nil || bifrostErr == nil || bifrostErr.Error == nil || !strings.Contains(bifrostErr.Error.Message, tc.wantErr) {
					t.Fatalf("want error %q, got response %+v, error %+v", tc.wantErr, response, bifrostErr)
				}
				return
			}
			if bifrostErr != nil {
				t.Fatalf("decision refusal must be returned as unanswered: %+v", bifrostErr.Error.Message)
			}
			if response.ID != "gen-refusal" || response.Model != "fixture-model" || len(response.Answers) != len(request.Questions) {
				t.Fatalf("response identity or answer count changed: %+v", response)
			}
			if response.Usage == nil || response.Usage.PromptTokens != 42 || response.Usage.CompletionTokens != 3 || response.Usage.TotalTokens != 45 ||
				response.Usage.Cost == nil || response.Usage.Cost.TotalCost != 0.00002 {
				t.Fatalf("usage or billed cost lost: %+v", response.Usage)
			}
			for i, answer := range response.Answers {
				if answer.Name == nil || *answer.Name != *request.Questions[i].Name {
					t.Fatalf("answer order or name changed: %+v", answer)
				}
				if slices.Contains(tc.refused, i) {
					want := schemas.DecisionAnswer{Type: schemas.DecisionTypeRefusal, Name: request.Questions[i].Name}
					if !reflect.DeepEqual(answer, want) {
						t.Errorf("refusal must carry only its type and name, got %+v", answer)
					}
					encoded, err := json.Marshal(typesafe.ToTypesafeAnswers(response.Answers)[*answer.Name])
					if err != nil || string(encoded) != `{"type":"refusal"}` {
						t.Errorf("native refusal lost or has a fabricated value: %s, %v", encoded, err)
					}
				} else {
					switch i {
					case 0:
						if answer.Type != schemas.DecisionTypePredicate || answer.Probability == nil || *answer.Probability != 0.92 {
							t.Errorf("predicate answer changed: %+v", answer)
						}
					case 2:
						if answer.Type != schemas.DecisionTypeScore || answer.Score == nil || *answer.Score != 0.99 || answer.Confidence == nil || *answer.Confidence != 0.98 {
							t.Errorf("score answer changed: %+v", answer)
						}
					}
				}
			}
			// Other systemone providers keep their existing strict answer contract.
			_, strictErr := typesafe.ToBifrostDecisionResponse(&typesafe.TypesafeDecisionResponse{Answers: native.Answers}, request)
			if strictErr == nil {
				t.Fatal("the strict Typesafe converter must not change behaviour")
			}
		})
	}
}

func TestDecision_ProviderRefusalIsNotRetried(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Method != http.MethodPost || r.URL.Path != "/alpha/decisions" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		if r.Header.Get("Authorization") != "Bearer test-api-key" {
			t.Errorf("unexpected authorization header")
		}
		var body struct {
			Model     string                               `json:"model"`
			Questions map[string]typesafe.TypesafeQuestion `json:"questions"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("invalid native request: %v", err)
		}
		if body.Model != "openai/gpt-6-luna-decisions" || body.Questions["is_frustrated"].Type != "noul" ||
			body.Questions["category"].Type != "choice" || body.Questions["urgency"].Type != "score" {
			t.Errorf("native request changed: %+v", body)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"id":"gen-refusal","model":"fixture-model","answers":{"is_frustrated":{"type":"noul","noul":0.92},"category":{"type":"refusal"},"urgency":{"type":"score","score":0.99,"confidence":0.98}},"usage":{"input_tokens":42,"output_tokens":3,"cost":0.00002}}`)
	}))
	defer server.Close()
	provider := newDecisionTestProvider(server.URL)
	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	resp, bifrostErr := provider.Decision(ctx, schemas.Key{Value: schemas.SecretVar{Val: "test-api-key"}}, newDecisionRequest("openai/gpt-6-luna-decisions"))
	if bifrostErr != nil {
		t.Fatalf("refusal must remain an unanswered decision: %+v", bifrostErr.Error.Message)
	}
	if calls.Load() != 1 {
		t.Fatalf("expected one native provider call, got %d", calls.Load())
	}
	if len(resp.Answers) != 3 || resp.Answers[1].Type != schemas.DecisionTypeRefusal || resp.Answers[1].Choice != nil || resp.Answers[1].Probability != nil || resp.Answers[1].Score != nil {
		t.Fatalf("wrong refusal response: %+v", resp.Answers)
	}
	if resp.Usage == nil || resp.Usage.Cost == nil || resp.Usage.Cost.TotalCost != 0.00002 {
		t.Fatalf("billed usage lost: %+v", resp.Usage)
	}
}

// TestListModels_MergesLiveDecisionModels pins that unfiltered public catalog
// discovery merges OpenRouter's decisions listing (deduplicated), while normal
// key-scoped discovery reads all modalities from /v1/models/user?output_modalities=all
// and applies per-key filtering.
func TestListModels_MergesLiveDecisionModels(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.URL.Path == "/v1/models/user" && r.URL.Query().Get("output_modalities") == "all":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/gpt-4o"},{"id":"microsoft/microsoft-decision-1"},{"id":"perplexity/pplx-decider-v1.1-27b"},{"id":"typesafe/jev-1.13"}]}`)
		case r.URL.Path == "/v1/models" && r.URL.Query().Get("output_modalities") == "decisions":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"microsoft/microsoft-decision-1"},{"id":"perplexity/pplx-decider-v1.1-27b"},{"id":"typesafe/jev-1.13"}]}`)
		case r.URL.Path == "/v1/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/gpt-4o"},{"id":"typesafe/jev-1.13"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	provider := newDecisionTestProvider(server.URL)
	for name, tt := range map[string]struct {
		allowed    []string
		unfiltered bool
		want       []string
	}{
		"unfiltered public catalog merges decisions": {
			allowed:    []string{"*"},
			unfiltered: true,
			want:       []string{"openrouter/microsoft/microsoft-decision-1", "openrouter/openai/gpt-4o", "openrouter/perplexity/pplx-decider-v1.1-27b", "openrouter/typesafe/jev-1.13"},
		},
		"user catalog lists all permitted modalities": {
			allowed: []string{"*"},
			want:    []string{"openrouter/microsoft/microsoft-decision-1", "openrouter/openai/gpt-4o", "openrouter/perplexity/pplx-decider-v1.1-27b", "openrouter/typesafe/jev-1.13"},
		},
		"allowed list filters decision models too": {
			allowed: []string{"openai/gpt-4o", "perplexity/pplx-decider-v1.1-27b"},
			want:    []string{"openrouter/openai/gpt-4o", "openrouter/perplexity/pplx-decider-v1.1-27b"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
			resp, bifrostErr := provider.ListModels(ctx, []schemas.Key{{Models: tt.allowed}}, &schemas.BifrostListModelsRequest{
				Provider:   schemas.OpenRouter,
				Unfiltered: tt.unfiltered,
			})
			if bifrostErr != nil {
				t.Fatalf("ListModels: %v", bifrostErr.Error.Message)
			}
			ids := make([]string, 0, len(resp.Data))
			for _, model := range resp.Data {
				ids = append(ids, model.ID)
			}
			slices.Sort(ids)
			if !slices.Equal(ids, tt.want) {
				t.Errorf("models = %v, want %v", ids, tt.want)
			}
		})
	}
}

// TestListModels_DecisionListingFailureKeepsOtherModels pins that on the unfiltered
// public catalog path, the decisions listing is best-effort like embeddings:
// when it fails, the rest of the list is served.
func TestListModels_DecisionListingFailureKeepsOtherModels(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("output_modalities") == "decisions" {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/gpt-4o"}]}`)
	}))
	defer server.Close()

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	resp, bifrostErr := newDecisionTestProvider(server.URL).ListModels(ctx, []schemas.Key{{Models: []string{"*"}}}, &schemas.BifrostListModelsRequest{
		Provider:   schemas.OpenRouter,
		Unfiltered: true,
	})
	if bifrostErr != nil {
		t.Fatalf("ListModels: %v", bifrostErr.Error.Message)
	}
	if len(resp.Data) != 1 || resp.Data[0].ID != "openrouter/openai/gpt-4o" {
		t.Errorf("models = %+v, want only the chat model", resp.Data)
	}
}

func TestListModels_UsesUserCatalogWithoutPublicSupplements(t *testing.T) {
	var (
		mu         sync.Mutex
		calledPath []string
		gotAuth    string
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calledPath = append(calledPath, r.URL.RequestURI())
		gotAuth = r.Header.Get("Authorization")
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		switch r.URL.RequestURI() {
		case "/v1/models/user?output_modalities=all":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/gpt-4o"},{"id":"openai/blocked-model"}]}`)
		case "/v1/embeddings/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"qwen/restricted-embedding"}]}`)
		case "/v1/models?output_modalities=decisions":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"typesafe/restricted-decision"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	// Even when ValidateKeys is set (e.g. background filtered refresh), /v1/models/user
	// authenticates directly and must not issue an extra /v1/auth/key request.
	ctx.SetValue(schemas.BifrostContextKeyValidateKeys, true)

	key := schemas.Key{
		ID:                "key-1",
		Value:             schemas.SecretVar{Val: "sk-or-restricted"},
		Models:            schemas.WhiteList{"*"},
		BlacklistedModels: schemas.BlackList{"openai/blocked-model"},
		Aliases: schemas.KeyAliases{
			"fast": {ModelID: "openai/gpt-4o"},
		},
	}
	resp, bifrostErr := newDecisionTestProvider(server.URL).ListModels(ctx, []schemas.Key{key}, &schemas.BifrostListModelsRequest{
		Provider: schemas.OpenRouter,
	})
	if bifrostErr != nil {
		t.Fatalf("ListModels: %v", bifrostErr.Error.Message)
	}

	wantPaths := []string{"/v1/models/user?output_modalities=all"}
	if !slices.Equal(calledPath, wantPaths) {
		t.Fatalf("upstream requests = %v, want %v", calledPath, wantPaths)
	}
	if gotAuth != "Bearer sk-or-restricted" {
		t.Errorf("Authorization = %q, want %q", gotAuth, "Bearer sk-or-restricted")
	}

	ids := make([]string, 0, len(resp.Data))
	for _, m := range resp.Data {
		ids = append(ids, m.ID)
	}
	slices.Sort(ids)
	wantIDs := []string{"openrouter/fast", "openrouter/openai/gpt-4o"}
	if !slices.Equal(ids, wantIDs) {
		t.Errorf("models = %v, want %v", ids, wantIDs)
	}
}

func TestListModels_UserCatalogPreservesPatternAliases(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.RequestURI() != "/v1/models/user?output_modalities=all" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/gpt-4o"}]}`)
	}))
	defer server.Close()

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	key := schemas.Key{
		ID:     "key-regex",
		Value:  schemas.SecretVar{Val: "sk-or-regex"},
		Models: schemas.WhiteList{"friendly-gpt-4o", "friendly-restricted"},
		Aliases: schemas.KeyAliases{
			"regex:friendly-(.+)": {ModelID: "openai/$1"},
		},
	}
	resp, bifrostErr := newDecisionTestProvider(server.URL).ListModels(ctx, []schemas.Key{key}, &schemas.BifrostListModelsRequest{
		Provider: schemas.OpenRouter,
	})
	if bifrostErr != nil {
		t.Fatalf("ListModels: %v", bifrostErr.Error.Message)
	}
	if len(resp.Data) != 1 || resp.Data[0].ID != "openrouter/friendly-gpt-4o" || resp.Data[0].Alias == nil || *resp.Data[0].Alias != "openai/gpt-4o" {
		t.Errorf("models = %+v, want only openrouter/friendly-gpt-4o aliased to openai/gpt-4o", resp.Data)
	}
}

func TestListModels_UserCatalogDropsExcludedBackfill(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.RequestURI() != "/v1/models/user?output_modalities=all" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/permitted"},{"id":"anthropic/claude-sonnet-4"}]}`)
	}))
	defer server.Close()

	provider := newDecisionTestProvider(server.URL)
	for name, tc := range map[string]struct {
		key  schemas.Key
		want []string
	}{
		"explicit allowlist drops models absent from user catalog": {
			key: schemas.Key{
				ID:     "key-allowlist",
				Value:  schemas.SecretVar{Val: "sk-or-1"},
				Models: schemas.WhiteList{"openai/permitted", "openai/restricted"},
			},
			want: []string{"openrouter/openai/permitted"},
		},
		"explicit allowlist keeps variant suffixes whose base model is in user catalog": {
			key: schemas.Key{
				ID:     "key-variant",
				Value:  schemas.SecretVar{Val: "sk-or-variant"},
				Models: schemas.WhiteList{"anthropic/claude-sonnet-4:nitro", "openai/restricted:nitro"},
			},
			want: []string{"openrouter/anthropic/claude-sonnet-4:nitro"},
		},
		"wildcard allowlist drops aliases targeting models absent from user catalog": {
			key: schemas.Key{
				ID:     "key-alias",
				Value:  schemas.SecretVar{Val: "sk-or-2"},
				Models: schemas.WhiteList{"*"},
				Aliases: schemas.KeyAliases{
					"good-alias":    {ModelID: "openai/permitted"},
					"variant-alias": {ModelID: "anthropic/claude-sonnet-4:nitro"},
					"bad-alias":     {ModelID: "openai/restricted"},
					"bad-variant":   {ModelID: "openai/restricted:nitro"},
				},
			},
			want: []string{
				"openrouter/anthropic/claude-sonnet-4",
				"openrouter/good-alias",
				"openrouter/openai/permitted",
				"openrouter/variant-alias",
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
			resp, bifrostErr := provider.ListModels(ctx, []schemas.Key{tc.key}, &schemas.BifrostListModelsRequest{
				Provider: schemas.OpenRouter,
			})
			if bifrostErr != nil {
				t.Fatalf("ListModels: %v", bifrostErr.Error.Message)
			}
			ids := make([]string, 0, len(resp.Data))
			for _, m := range resp.Data {
				ids = append(ids, m.ID)
			}
			slices.Sort(ids)
			if !slices.Equal(ids, tc.want) {
				t.Errorf("models = %v, want %v", ids, tc.want)
			}
		})
	}
}

func TestListModels_UserCatalogPropagatesAuthErrors(t *testing.T) {
	for _, status := range []int{http.StatusUnauthorized, http.StatusForbidden} {
		t.Run(fmt.Sprintf("status_%d", status), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v1/auth/key" {
					t.Errorf("unexpected /v1/auth/key call on user catalog path")
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(status)
				_, _ = fmt.Fprint(w, `{"error":{"code":401,"message":"invalid key"}}`)
			}))
			defer server.Close()

			ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
			ctx.SetValue(schemas.BifrostContextKeyValidateKeys, true)
			_, bifrostErr := newDecisionTestProvider(server.URL).ListModels(ctx, []schemas.Key{{
				ID:     "key-bad",
				Value:  schemas.SecretVar{Val: "sk-or-bad"},
				Models: schemas.WhiteList{"*"},
			}}, &schemas.BifrostListModelsRequest{Provider: schemas.OpenRouter})
			if bifrostErr == nil {
				t.Fatalf("expected error for status %d, got nil", status)
			}
			if bifrostErr.StatusCode == nil || *bifrostErr.StatusCode != status {
				t.Errorf("status = %v, want %d", bifrostErr.StatusCode, status)
			}
		})
	}
}

func TestListModels_UserCatalogSoftFailsOnTransientErrorWhenValidating(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/auth/key" {
			t.Errorf("unexpected /v1/auth/key call on user catalog path")
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = fmt.Fprint(w, `{"error":{"code":503,"message":"service unavailable"}}`)
	}))
	defer server.Close()

	provider := newDecisionTestProvider(server.URL)
	key := schemas.Key{
		ID:     "key-transient",
		Value:  schemas.SecretVar{Val: "sk-or-good"},
		Models: schemas.WhiteList{"openai/gpt-4o"},
	}

	t.Run("ValidateKeys keeps key healthy and preserves backfill", func(t *testing.T) {
		ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
		ctx.SetValue(schemas.BifrostContextKeyValidateKeys, true)
		resp, bifrostErr := provider.ListModels(ctx, []schemas.Key{key}, &schemas.BifrostListModelsRequest{
			Provider: schemas.OpenRouter,
		})
		if bifrostErr != nil {
			t.Fatalf("ListModels returned error on transient 503 with ValidateKeys: %v", bifrostErr.Error.Message)
		}
		if len(resp.Data) != 1 || resp.Data[0].ID != "openrouter/openai/gpt-4o" {
			t.Errorf("models = %+v, want [openrouter/openai/gpt-4o]", resp.Data)
		}
		if len(resp.KeyStatuses) != 1 || resp.KeyStatuses[0].Status != schemas.KeyStatusSuccess {
			t.Errorf("key statuses = %+v, want success", resp.KeyStatuses)
		}
	})

	t.Run("without ValidateKeys propagates 503 error", func(t *testing.T) {
		ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
		_, bifrostErr := provider.ListModels(ctx, []schemas.Key{key}, &schemas.BifrostListModelsRequest{
			Provider: schemas.OpenRouter,
		})
		if bifrostErr == nil {
			t.Fatal("expected 503 error, got nil")
		}
		if bifrostErr.StatusCode == nil || *bifrostErr.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("status = %v, want %d", bifrostErr.StatusCode, http.StatusServiceUnavailable)
		}
	})

	dropServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/auth/key" {
			t.Errorf("unexpected /v1/auth/key call on user catalog path")
		}
		hj, ok := w.(http.Hijacker)
		if !ok {
			t.Fatal("ResponseWriter does not implement http.Hijacker")
		}
		conn, _, err := hj.Hijack()
		if err != nil {
			t.Fatalf("Hijack: %v", err)
		}
		_ = conn.Close()
	}))
	defer dropServer.Close()

	dropProvider := newDecisionTestProvider(dropServer.URL)

	t.Run("ValidateKeys keeps key healthy on dropped connection", func(t *testing.T) {
		ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
		ctx.SetValue(schemas.BifrostContextKeyValidateKeys, true)
		resp, bifrostErr := dropProvider.ListModels(ctx, []schemas.Key{key}, &schemas.BifrostListModelsRequest{
			Provider: schemas.OpenRouter,
		})
		if bifrostErr != nil {
			t.Fatalf("ListModels returned error on dropped connection with ValidateKeys: %v", bifrostErr.Error.Message)
		}
		if len(resp.Data) != 0 {
			t.Errorf("models = %+v, want empty slice", resp.Data)
		}
		if len(resp.KeyStatuses) != 1 || resp.KeyStatuses[0].Status != schemas.KeyStatusSuccess {
			t.Errorf("key statuses = %+v, want success", resp.KeyStatuses)
		}
	})

	t.Run("without ValidateKeys propagates dropped connection error", func(t *testing.T) {
		ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
		_, bifrostErr := dropProvider.ListModels(ctx, []schemas.Key{key}, &schemas.BifrostListModelsRequest{
			Provider: schemas.OpenRouter,
		})
		if bifrostErr == nil {
			t.Fatal("expected transport error on dropped connection, got nil")
		}
	})
}

func TestListModels_UserCatalogMultiKeyUnionAndPartialFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.RequestURI() != "/v1/models/user?output_modalities=all" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch r.Header.Get("Authorization") {
		case "Bearer sk-key-a":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/model-a"}]}`)
		case "Bearer sk-key-b":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"anthropic/model-b"}]}`)
		default:
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = fmt.Fprint(w, `{"error":{"code":401,"message":"unauthorized"}}`)
		}
	}))
	defer server.Close()

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	keys := []schemas.Key{
		{ID: "key-a", Value: schemas.SecretVar{Val: "sk-key-a"}, Models: schemas.WhiteList{"*"}},
		{ID: "key-b", Value: schemas.SecretVar{Val: "sk-key-b"}, Models: schemas.WhiteList{"*"}},
		{ID: "key-c", Value: schemas.SecretVar{Val: "sk-key-bad"}, Models: schemas.WhiteList{"*"}},
	}
	resp, bifrostErr := newDecisionTestProvider(server.URL).ListModels(ctx, keys, &schemas.BifrostListModelsRequest{
		Provider: schemas.OpenRouter,
	})
	if bifrostErr != nil {
		t.Fatalf("ListModels: %v", bifrostErr.Error.Message)
	}

	ids := make([]string, 0, len(resp.Data))
	for _, m := range resp.Data {
		ids = append(ids, m.ID)
	}
	wantIDs := []string{"openrouter/anthropic/model-b", "openrouter/openai/model-a"}
	if !slices.Equal(ids, wantIDs) {
		t.Errorf("models = %v, want %v", ids, wantIDs)
	}

	statuses := make(map[string]schemas.KeyStatusType, len(resp.KeyStatuses))
	for _, ks := range resp.KeyStatuses {
		statuses[ks.KeyID] = ks.Status
	}
	if statuses["key-a"] != schemas.KeyStatusSuccess ||
		statuses["key-b"] != schemas.KeyStatusSuccess ||
		statuses["key-c"] != schemas.KeyStatusListModelsFailed {
		t.Errorf("key statuses = %+v", statuses)
	}
}

func TestListModels_UnfilteredPreservesPublicCatalogAndKeyValidation(t *testing.T) {
	var (
		mu    sync.Mutex
		calls = make(map[string]int)
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls[r.URL.RequestURI()]++
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		switch r.URL.RequestURI() {
		case "/v1/auth/key":
			_, _ = fmt.Fprint(w, `{"data":{"label":"valid"}}`)
		case "/v1/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/gpt-4o"}]}`)
		case "/v1/embeddings/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/text-embedding-3-small"}]}`)
		case "/v1/models?output_modalities=decisions":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"typesafe/jev-1.13"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	ctx.SetValue(schemas.BifrostContextKeyValidateKeys, true)
	resp, bifrostErr := newDecisionTestProvider(server.URL).ListModels(ctx, []schemas.Key{{
		ID:     "key-admin",
		Value:  schemas.SecretVar{Val: "sk-or-admin"},
		Models: schemas.WhiteList{"openai/gpt-4o"},
	}}, &schemas.BifrostListModelsRequest{
		Provider:   schemas.OpenRouter,
		Unfiltered: true,
	})
	if bifrostErr != nil {
		t.Fatalf("ListModels: %v", bifrostErr.Error.Message)
	}

	for _, path := range []string{"/v1/auth/key", "/v1/models", "/v1/embeddings/models", "/v1/models?output_modalities=decisions"} {
		if calls[path] != 1 {
			t.Errorf("calls[%s] = %d, want 1", path, calls[path])
		}
	}
	if calls["/v1/models/user?output_modalities=all"] != 0 {
		t.Errorf("unexpected call to user catalog on unfiltered request")
	}

	ids := make([]string, 0, len(resp.Data))
	for _, m := range resp.Data {
		ids = append(ids, m.ID)
	}
	wantIDs := []string{
		"openrouter/openai/gpt-4o",
		"openrouter/openai/text-embedding-3-small",
		"openrouter/typesafe/jev-1.13",
	}
	if !slices.Equal(ids, wantIDs) {
		t.Errorf("models = %v, want %v", ids, wantIDs)
	}
}

func BenchmarkOpenRouterListModels(b *testing.B) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.RequestURI() {
		case "/v1/models/user?output_modalities=all":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/gpt-4o"},{"id":"anthropic/claude-sonnet-4"}]}`)
		case "/v1/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/gpt-4o"},{"id":"anthropic/claude-sonnet-4"}]}`)
		case "/v1/embeddings/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"openai/text-embedding-3-small"}]}`)
		case "/v1/models?output_modalities=decisions":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"typesafe/jev-1.13"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	provider := newDecisionTestProvider(server.URL)
	keys := []schemas.Key{{
		ID:     "bench-key",
		Value:  schemas.SecretVar{Val: "sk-or-bench"},
		Models: schemas.WhiteList{"*"},
	}}

	for _, tc := range []struct {
		name       string
		unfiltered bool
	}{
		{name: "user_catalog", unfiltered: false},
		{name: "public_unfiltered_catalog", unfiltered: true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			req := &schemas.BifrostListModelsRequest{
				Provider:   schemas.OpenRouter,
				Unfiltered: tc.unfiltered,
			}
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
				resp, err := provider.ListModels(ctx, keys, req)
				if err != nil || resp == nil {
					b.Fatalf("ListModels failed: %v", err)
				}
			}
		})
	}
}

const testImageURL = "data:image/png;base64,iVBORw0KGgo="

func encodeOpenRouterDecision(t *testing.T, request *schemas.BifrostDecisionRequest) string {
	t.Helper()
	native, err := openrouter.ToOpenRouterDecisionRequest(request)
	if err != nil {
		t.Fatalf("ToOpenRouterDecisionRequest: %v", err)
	}
	data, err := providerUtils.MarshalProviderRequest(native)
	if err != nil {
		t.Fatalf("MarshalProviderRequest: %v", err)
	}
	return string(data)
}

// TestToOpenRouterDecisionRequest_IsTypesafeBodyPlusUser pins that without images the
// body is exactly Typesafe's, plus OpenRouter's user field from safety_identifier.
func TestToOpenRouterDecisionRequest_IsTypesafeBodyPlusUser(t *testing.T) {
	request := newDecisionRequest("typesafe/jev-1.13")
	native, err := typesafe.ToTypesafeDecisionRequest(request)
	if err != nil {
		t.Fatal(err)
	}
	want, err := providerUtils.MarshalProviderRequest(native)
	if err != nil {
		t.Fatal(err)
	}
	if got := encodeOpenRouterDecision(t, request); got != string(want) {
		t.Errorf("body without safety_identifier =\n%s\nwant Typesafe's\n%s", got, want)
	}

	request.SafetyIdentifier = schemas.Ptr("user-123")
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(encodeOpenRouterDecision(t, request)), &body); err != nil {
		t.Fatal(err)
	}
	if string(body["user"]) != `"user-123"` {
		t.Errorf("user = %s, want the safety_identifier", body["user"])
	}
}

// TestToOpenRouterDecisionRequest_SendsImagesAsStateItems pins OpenRouter's documented
// multimodal layout: plain-string text items and image_url items, in order, at the top
// level of the state array. A message object there reaches the model as JSON text.
func TestToOpenRouterDecisionRequest_SendsImagesAsStateItems(t *testing.T) {
	request := newDecisionRequest("perplexity/pplx-decider-v1.1-27b")
	request.Input = schemas.DecisionInput{Messages: []schemas.DecisionInputMessage{{
		Role: "user",
		Content: schemas.DecisionInputContent{Parts: []schemas.DecisionInputPart{
			{Type: schemas.DecisionInputPartTypeText, Text: schemas.NewDecisionText("Look at this")},
			{Type: schemas.DecisionInputPartTypeImage, ImageURL: schemas.Ptr(testImageURL)},
		}},
	}}}
	body := encodeOpenRouterDecision(t, request)
	want := `"state":["Look at this",{"type":"image_url","image_url":{"url":"` + testImageURL + `"}}]`
	if !strings.Contains(body, want) {
		t.Errorf("body =\n%s\nwant state\n%s", body, want)
	}
}

// TestDecision_ForwardsProviderHeaders pins that OpenRouter's response headers reach the
// caller on success (in the response) and on failure (on the context, where the HTTP
// layer reads them for an error reply).
func TestDecision_ForwardsProviderHeaders(t *testing.T) {
	for name, status := range map[string]int{"success": http.StatusOK, "error": http.StatusTooManyRequests} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("X-Generation-Id", "gen-dec-1")
				w.Header().Set("Retry-After", "7")
				w.WriteHeader(status)
				if status == http.StatusOK {
					_, _ = fmt.Fprint(w, decisionResponseBody)
					return
				}
				_, _ = fmt.Fprint(w, `{"error":{"code":429,"message":"Rate limit exceeded"}}`)
			}))
			defer server.Close()

			ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
			resp, _ := newDecisionTestProvider(server.URL).Decision(ctx, schemas.Key{Value: schemas.SecretVar{Val: "k"}}, newDecisionRequest("typesafe/jev-1.13"))
			headers, _ := ctx.Value(schemas.BifrostContextKeyProviderResponseHeaders).(map[string]string)
			if status == http.StatusOK {
				if resp == nil {
					t.Fatal("expected a response")
				}
				headers = resp.ExtraFields.ProviderResponseHeaders
			}
			got := make(map[string]string, len(headers))
			for k, v := range headers {
				got[strings.ToLower(k)] = v
			}
			if got["x-generation-id"] != "gen-dec-1" || got["retry-after"] != "7" {
				t.Errorf("headers = %v, want x-generation-id and retry-after", headers)
			}
		})
	}
}
