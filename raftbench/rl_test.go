package main

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func TestLoadRLPolicyAndForwardPass(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "policy.json")
	content := `{
		"policy_type": "mappo_timeout_policy",
		"actor_critic": {
			"actor.0.weight": [[1, 0, 0, 0, 0]],
			"actor.0.bias": [0],
			"actor.2.weight": [[1]],
			"actor.2.bias": [0],
			"actor.4.weight": [[0], [0], [1], [0], [0]],
			"actor.4.bias": [0, 0, 2, 0, 0]
		}
	}`
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write policy: %v", err)
	}
	p, err := loadRLPolicy(path)
	if err != nil {
		t.Fatalf("loadRLPolicy: %v", err)
	}
	obs := []float64{1.0, 0.2, 0.0, 0.0, 0.0}
	logits, err := p.actorLogits(obs)
	if err != nil {
		t.Fatalf("actorLogits: %v", err)
	}
	want2 := math.Tanh(math.Tanh(1.0)) + 2.0
	if math.Abs(logits[2]-want2) > 1e-9 {
		t.Fatalf("logits[2] = %v, want %v", logits[2], want2)
	}
	arm, err := p.armIndex(obs)
	if err != nil || arm != 2 {
		t.Fatalf("armIndex = (%d, %v), want (2, nil)", arm, err)
	}
	timeoutMs, err := p.SampleTimeout(obs, rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatalf("SampleTimeout: %v", err)
	}
	if timeoutMs < rlArmBounds[2].lowMs || timeoutMs > rlArmBounds[2].highMs {
		t.Fatalf("timeoutMs = %v outside medium arm bounds", timeoutMs)
	}
	if _, err := p.actorLogits([]float64{1.0, 2.0}); err == nil {
		t.Fatal("expected error for wrong observation dimension")
	}
}

func TestLoadRLPolicyRejectsInvalidArtifacts(t *testing.T) {
	dir := t.TempDir()
	cases := map[string]string{
		"wrong_type.json": `{"policy_type": "tabular_q", "actor_critic": {}}`,
		"bad_in_dim.json": `{
			"policy_type": "mappo_timeout_policy",
			"actor_critic": {
				"actor.0.weight": [[1, 0]],
				"actor.0.bias": [0],
				"actor.2.weight": [[1]],
				"actor.2.bias": [0],
				"actor.4.weight": [[0],[0],[0],[0],[0]],
				"actor.4.bias": [0,0,0,0,0]
			}
		}`,
		"bad_out_dim.json": `{
			"policy_type": "mappo_timeout_policy",
			"actor_critic": {
				"actor.0.weight": [[1,0,0,0,0]],
				"actor.0.bias": [0],
				"actor.2.weight": [[1]],
				"actor.2.bias": [0],
				"actor.4.weight": [[0],[0]],
				"actor.4.bias": [0,0]
			}
		}`,
		"ragged.json": `{
			"policy_type": "mappo_timeout_policy",
			"actor_critic": {
				"actor.0.weight": [[1,0,0,0,0],[1,0]],
				"actor.0.bias": [0,0],
				"actor.2.weight": [[1,0],[0,1]],
				"actor.2.bias": [0,0],
				"actor.4.weight": [[0,0],[0,0],[0,0],[0,0],[0,0]],
				"actor.4.bias": [0,0,0,0,0]
			}
		}`,
	}
	for name, body := range cases {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		if _, err := loadRLPolicy(path); err == nil {
			t.Errorf("expected loadRLPolicy(%s) to fail", name)
		}
	}
}
