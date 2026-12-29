package main

// rl.go implements optional decentralized execution of a trained MAPPO actor
// for Raft election timeouts, loading an actor-critic JSON artifact produced
// by the legacy training pipeline (see git tag archive/python-mappo).
//
// The actor takes the local observation vector [bias, rtt_norm, loss_rate,
// log_gap_norm, recent_split] and emits logits over five timeout arms. At
// execution time each node picks the argmax arm and samples uniformly within
// that arm, matching the offline evaluation policy.

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
)

type rlPolicy struct {
	w0 [][]float64
	b0 []float64
	w2 [][]float64
	b2 []float64
	w4 [][]float64
	b4 []float64
}

// Arm order matches the simulator's TIMEOUT_ARMS definition order.
var rlArmBounds = []struct {
	name   string
	lowMs  float64
	highMs float64
}{
	{"very_short", 150.0, 230.0},
	{"short", 280.0, 420.0},
	{"medium", 520.0, 760.0},
	{"long", 900.0, 1300.0},
	{"very_long", 1450.0, 2100.0},
}

func validateLayer(name string, w [][]float64, b []float64, expectedIn int) (int, error) {
	if len(w) == 0 {
		return 0, fmt.Errorf("layer %s has empty weight matrix", name)
	}
	if len(b) != len(w) {
		return 0, fmt.Errorf("layer %s bias length %d != rows %d", name, len(b), len(w))
	}
	cols := len(w[0])
	if cols == 0 {
		return 0, fmt.Errorf("layer %s has zero input columns", name)
	}
	if expectedIn > 0 && cols != expectedIn {
		return 0, fmt.Errorf("layer %s input width %d != expected %d", name, cols, expectedIn)
	}
	for i, row := range w {
		if len(row) != cols {
			return 0, fmt.Errorf("layer %s row %d width %d != %d", name, i, len(row), cols)
		}
	}
	return len(w), nil
}

func loadRLPolicy(path string) (*rlPolicy, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read policy %s: %w", path, err)
	}
	var art struct {
		PolicyType  string                     `json:"policy_type"`
		ActorCritic map[string]json.RawMessage `json:"actor_critic"`
	}
	if err := json.Unmarshal(raw, &art); err != nil {
		return nil, fmt.Errorf("parse policy %s: %w", path, err)
	}
	if art.PolicyType != "mappo_timeout_policy" {
		return nil, fmt.Errorf("unsupported policy_type %q", art.PolicyType)
	}

	decode := func(key string, dst any) error {
		v, ok := art.ActorCritic[key]
		if !ok {
			return fmt.Errorf("missing actor key %q", key)
		}
		return json.Unmarshal(v, dst)
	}
	p := &rlPolicy{}
	if err := decode("actor.0.weight", &p.w0); err != nil {
		return nil, err
	}
	if err := decode("actor.0.bias", &p.b0); err != nil {
		return nil, err
	}
	if err := decode("actor.2.weight", &p.w2); err != nil {
		return nil, err
	}
	if err := decode("actor.2.bias", &p.b2); err != nil {
		return nil, err
	}
	if err := decode("actor.4.weight", &p.w4); err != nil {
		return nil, err
	}
	if err := decode("actor.4.bias", &p.b4); err != nil {
		return nil, err
	}
	h1, err := validateLayer("actor.0", p.w0, p.b0, 5)
	if err != nil {
		return nil, err
	}
	h2, err := validateLayer("actor.2", p.w2, p.b2, h1)
	if err != nil {
		return nil, err
	}
	out, err := validateLayer("actor.4", p.w4, p.b4, h2)
	if err != nil {
		return nil, err
	}
	if out != len(rlArmBounds) {
		return nil, fmt.Errorf("actor output dim %d != %d timeout arms", out, len(rlArmBounds))
	}
	return p, nil
}

func matMulRow(w []float64, x []float64) float64 {
	sum := 0.0
	for i, v := range x {
		sum += w[i] * v
	}
	return sum
}

// actorLogits returns the 5-way timeout-arm logits for one observation.
func (p *rlPolicy) actorLogits(x []float64) ([]float64, error) {
	if len(x) != len(p.w0[0]) {
		return nil, fmt.Errorf("observation dim %d != %d", len(x), len(p.w0[0]))
	}
	hidden := make([]float64, len(p.w0))
	for i, row := range p.w0 {
		hidden[i] = math.Tanh(matMulRow(row, x) + p.b0[i])
	}
	h2 := make([]float64, len(p.w2))
	for i, row := range p.w2 {
		h2[i] = math.Tanh(matMulRow(row, hidden) + p.b2[i])
	}
	logits := make([]float64, len(p.w4))
	for i, row := range p.w4 {
		logits[i] = matMulRow(row, h2) + p.b4[i]
	}
	return logits, nil
}

func argmax(v []float64) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// armIndex picks the greedy timeout arm for one observation.
func (p *rlPolicy) armIndex(x []float64) (int, error) {
	logits, err := p.actorLogits(x)
	if err != nil {
		return 0, err
	}
	arm := argmax(logits)
	if arm < 0 {
		return 0, nil
	}
	if arm >= len(rlArmBounds) {
		return len(rlArmBounds) - 1, nil
	}
	return arm, nil
}

func (p *rlPolicy) SampleTimeoutArm(arm int, rng *rand.Rand) float64 {
	if arm < 0 || arm >= len(rlArmBounds) {
		arm = 0
	}
	b := rlArmBounds[arm]
	return b.lowMs + rng.Float64()*(b.highMs-b.lowMs)
}

func (p *rlPolicy) SampleTimeout(x []float64, rng *rand.Rand) (float64, error) {
	arm, err := p.armIndex(x)
	if err != nil {
		return 0, err
	}
	return p.SampleTimeoutArm(arm, rng), nil
}
