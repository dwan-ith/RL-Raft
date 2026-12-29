package main

import (
	"math/rand"
	"testing"
	"time"
)

func TestTimeoutControllerInstabilityBackoff(t *testing.T) {
	cfg := controllerConfig{
		lease:             30 * time.Millisecond,
		heartbeatHeadroom: 2.5,
		electionHeadroom:  6.0,
		backoff:           0.25,
		timeoutMin:        150 * time.Millisecond,
		timeoutMax:        4 * time.Second,
	}
	ctrl := newTimeoutController(cfg, 1, nil)
	now := time.Now()
	rng := rand.New(rand.NewSource(1))

	hb1, el1, usedRL, err := ctrl.compute(100*time.Millisecond, 0, 1, now, rng)
	if err != nil || usedRL {
		t.Fatalf("steady compute err=%v usedRL=%v", err, usedRL)
	}
	if ctrl.instability != 0 {
		t.Fatalf("steady instability = %v, want 0", ctrl.instability)
	}
	if el1 != 600*time.Millisecond {
		t.Fatalf("steady el = %s, want 600ms", el1)
	}
	// hb raw is 250ms, capped to el/3 = 200ms.
	if hb1 != 200*time.Millisecond {
		t.Fatalf("steady hb = %s, want 200ms", hb1)
	}

	// Advancing terms must raise instability and inflate election timeout.
	_, el2, _, err := ctrl.compute(100*time.Millisecond, 0, 2, now.Add(time.Second), rng)
	if err != nil {
		t.Fatalf("term bump compute err=%v", err)
	}
	if ctrl.instability <= 0 {
		t.Fatalf("expected instability > 0 after term bump, got %v", ctrl.instability)
	}
	if el2 <= el1 {
		t.Fatalf("expected el after term bump (%s) > steady el (%s)", el2, el1)
	}

	// Repeated bumps cap instability at 2.0.
	for term := uint64(3); term < 20; term++ {
		ctrl.observeTerm(term, now.Add(time.Duration(term)*time.Second))
	}
	if ctrl.instability != 2.0 {
		t.Fatalf("instability cap = %v, want 2.0", ctrl.instability)
	}

	// Steady terms decay instability back to zero.
	for i := 0; i < 20; i++ {
		ctrl.observeTerm(19, now.Add(time.Duration(20+i)*time.Second))
	}
	if ctrl.instability != 0.0 {
		t.Fatalf("instability after decay = %v, want 0", ctrl.instability)
	}
}

func TestTimeoutControllerLeaseInvariants(t *testing.T) {
	// LAN case: lease=30ms, tiny RTT -> timeoutMin=150ms, hb=50ms, lease <= hb <= el/3.
	lanCfg := controllerConfig{
		lease:             30 * time.Millisecond,
		heartbeatHeadroom: 2.5,
		electionHeadroom:  6.0,
		backoff:           0.25,
		timeoutMin:        150 * time.Millisecond,
		timeoutMax:        4 * time.Second,
	}
	lanCtrl := newTimeoutController(lanCfg, 1, nil)
	hb, el, _, err := lanCtrl.compute(2*time.Millisecond, 0, 1, time.Now(), rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatalf("lan compute: %v", err)
	}
	if hb < lanCfg.lease || hb > el/3 {
		t.Fatalf("LAN invariant violated: lease=%s hb=%s el=%s", lanCfg.lease, hb, el)
	}

	// WAN case: lease=300ms, moderate RTT -> el must stay >= 3*lease so hb >= lease.
	wanCfg := controllerConfig{
		lease:             300 * time.Millisecond,
		heartbeatHeadroom: 2.5,
		electionHeadroom:  6.0,
		backoff:           0.25,
		timeoutMin:        150 * time.Millisecond,
		timeoutMax:        4 * time.Second,
	}
	wanCtrl := newTimeoutController(wanCfg, 1, nil)
	hb, el, _, err = wanCtrl.compute(50*time.Millisecond, 0, 1, time.Now(), rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatalf("wan compute: %v", err)
	}
	if hb < wanCfg.lease || hb > el/3 {
		t.Fatalf("WAN invariant violated: lease=%s hb=%s el=%s", wanCfg.lease, hb, el)
	}
}

func TestShouldReloadDeadband(t *testing.T) {
	if shouldReload(200*time.Millisecond, 600*time.Millisecond, 210*time.Millisecond, 630*time.Millisecond) {
		t.Fatal("expected <=10% change to skip reload")
	}
	if !shouldReload(200*time.Millisecond, 600*time.Millisecond, 200*time.Millisecond, 900*time.Millisecond) {
		t.Fatal("expected >10% election change to trigger reload")
	}
	if shouldReload(200*time.Millisecond, 600*time.Millisecond, 0, 600*time.Millisecond) {
		t.Fatal("expected zero heartbeat to skip reload")
	}
}

func TestTimeoutControllerRLNoThrashAndLeaseFloor(t *testing.T) {
	// Bias chooses arm 0 (very_short: 150-230ms) when recent_split=0,
	// and arm 4 (very_long: 1450-2100ms) when recent_split=1.
	p := &rlPolicy{
		w0: [][]float64{{0, 0, 0, 0, 1}},
		b0: []float64{0},
		w2: [][]float64{{1}},
		b2: []float64{0},
		w4: [][]float64{{-1}, {0}, {0}, {0}, {1}},
		b4: []float64{0.5, 0, 0, 0, 0},
	}
	cfg := controllerConfig{
		lease:             300 * time.Millisecond,
		heartbeatHeadroom: 2.5,
		electionHeadroom:  6.0,
		backoff:           0.25,
		timeoutMin:        150 * time.Millisecond,
		timeoutMax:        4 * time.Second,
	}
	ctrl := newTimeoutController(cfg, 1, p)
	rng := rand.New(rand.NewSource(7))
	now := time.Now()

	hb1, el1, usedRL, err := ctrl.compute(50*time.Millisecond, 0, 1, now, rng)
	if err != nil || !usedRL {
		t.Fatalf("compute err=%v usedRL=%v", err, usedRL)
	}
	// Arm 0 is 150-230ms, so lease=300ms must raise el to 3*lease=900ms.
	if el1 != 900*time.Millisecond || hb1 != 300*time.Millisecond {
		t.Fatalf("lease floor violated: hb=%s el=%s, want (300ms, 900ms)", hb1, el1)
	}
	// Same arm on the next tick must not re-sample / thrash.
	hb2, el2, _, err := ctrl.compute(50*time.Millisecond, 0, 1, now.Add(250*time.Millisecond), rng)
	if err != nil {
		t.Fatalf("second compute err=%v", err)
	}
	if hb2 != hb1 || el2 != el1 {
		t.Fatalf("same arm re-sampled: (%s, %s) != (%s, %s)", hb2, el2, hb1, el1)
	}
	// Term bump flips recent_split=1 -> switches to arm 4 (1450-2100ms).
	_, el3, _, err := ctrl.compute(50*time.Millisecond, 0, 2, now.Add(500*time.Millisecond), rng)
	if err != nil {
		t.Fatalf("third compute err=%v", err)
	}
	if el3 < 1450*time.Millisecond || el3 > 2100*time.Millisecond {
		t.Fatalf("arm 4 timeout out of bounds: %s", el3)
	}
	// Next tick stays on arm 4 and reuses el3 exactly.
	_, el4, _, err := ctrl.compute(50*time.Millisecond, 0, 2, now.Add(750*time.Millisecond), rng)
	if err != nil {
		t.Fatalf("fourth compute err=%v", err)
	}
	if el4 != el3 {
		t.Fatalf("same arm 4 re-sampled: %s != %s", el4, el3)
	}
}
