package main

import (
	"math/rand"
	"testing"
	"time"
)

func TestTimeoutControllerInstabilityBackoff(t *testing.T) {
	cfg := controllerConfig{
		lease:             30 * time.Millisecond,
		heartbeatHeadroom: 5.0,
		electionHeadroom:  6.0,
		backoff:           0.25,
		timeoutMin:        150 * time.Millisecond,
		timeoutMax:        4 * time.Second,
	}
	ctrl := newTimeoutController(cfg, 1, nil)
	now := time.Now()
	rng := rand.New(rand.NewSource(1))

	// Initial leader term 2 must NOT trigger instability backoff.
	hb1, el1, usedRL, err := ctrl.compute(100*time.Millisecond, 0, 2, now, rng)
	if err != nil || usedRL {
		t.Fatalf("steady compute err=%v usedRL=%v", err, usedRL)
	}
	if ctrl.instability != 0 {
		t.Fatalf("bootstrap term=2 instability = %v, want 0", ctrl.instability)
	}
	if hb1 != 500*time.Millisecond {
		t.Fatalf("steady hb = %s, want 500ms", hb1)
	}
	if el1 != 600*time.Millisecond {
		t.Fatalf("steady el = %s, want 600ms", el1)
	}
	if ctrl.recentSplit(now) {
		t.Fatal("expected bootstrap term=2 not to trigger recentSplit")
	}

	// Post-bootstrap term advance (2 -> 3) raises instability and inflates timeouts.
	hb2, el2, _, err := ctrl.compute(100*time.Millisecond, 0, 3, now.Add(time.Second), rng)
	if err != nil {
		t.Fatalf("term bump compute err=%v", err)
	}
	if ctrl.instability <= 0 {
		t.Fatalf("expected instability > 0 after term bump, got %v", ctrl.instability)
	}
	if hb2 <= hb1 || el2 <= el1 {
		t.Fatalf("expected timeouts after term bump (%s, %s) > steady (%s, %s)", hb2, el2, hb1, el1)
	}

	// Backoff must hold across a short calm tick (< lastEl) so it survives a WAN election.
	instBefore := ctrl.instability
	ctrl.observeTerm(3, now.Add(1100*time.Millisecond))
	if ctrl.instability != instBefore {
		t.Fatalf("instability decayed too fast: got %v, want held at %v", ctrl.instability, instBefore)
	}

	// Second post-bootstrap bump within 4s triggers recentSplit.
	ctrl.observeTerm(4, now.Add(2*time.Second))
	if !ctrl.recentSplit(now.Add(2500 * time.Millisecond)) {
		t.Fatal("expected two rapid post-bootstrap term bumps to trigger recentSplit")
	}

	// Repeated bumps cap instability at 2.0.
	for term := uint64(5); term < 20; term++ {
		ctrl.observeTerm(term, now.Add(time.Duration(term)*time.Second))
	}
	if ctrl.instability != 2.0 {
		t.Fatalf("instability cap = %v, want 2.0", ctrl.instability)
	}

	// Once calm past hold window, instability decays smoothly back to zero.
	for i := 0; i < 20; i++ {
		ctrl.observeTerm(19, now.Add(time.Duration(25+i)*time.Second))
	}
	if ctrl.instability != 0.0 {
		t.Fatalf("instability after decay = %v, want 0", ctrl.instability)
	}
}

func TestTimeoutControllerLeaseInvariants(t *testing.T) {
	// LAN case: lease=30ms, tiny RTT -> hb=el=timeoutMin=150ms, lease <= hb <= el.
	lanCfg := controllerConfig{
		lease:             30 * time.Millisecond,
		heartbeatHeadroom: 5.0,
		electionHeadroom:  6.0,
		backoff:           0.25,
		timeoutMin:        150 * time.Millisecond,
		timeoutMax:        4 * time.Second,
	}
	lanCtrl := newTimeoutController(lanCfg, 1, nil)
	hb, el, _, err := lanCtrl.compute(2*time.Millisecond, 0, 2, time.Now(), rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatalf("lan compute: %v", err)
	}
	if hb < lanCfg.lease || el < hb || hb != 150*time.Millisecond {
		t.Fatalf("LAN invariant violated: lease=%s hb=%s el=%s", lanCfg.lease, hb, el)
	}

	// WAN case: lease=300ms, 50ms RTT -> hb floored at lease=300ms, el >= hb.
	wanCfg := controllerConfig{
		lease:             300 * time.Millisecond,
		heartbeatHeadroom: 5.0,
		electionHeadroom:  6.0,
		backoff:           0.25,
		timeoutMin:        150 * time.Millisecond,
		timeoutMax:        4 * time.Second,
	}
	wanCtrl := newTimeoutController(wanCfg, 1, nil)
	hb, el, _, err = wanCtrl.compute(50*time.Millisecond, 0, 2, time.Now(), rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatalf("wan compute: %v", err)
	}
	if hb < wanCfg.lease || el < hb {
		t.Fatalf("WAN invariant violated: lease=%s hb=%s el=%s", wanCfg.lease, hb, el)
	}

	// High RTT case: 140ms RTT -> hb=700ms (leader sends every ~70-140ms), el=840ms.
	hb, el, _, err = wanCtrl.compute(140*time.Millisecond, 0, 2, time.Now().Add(time.Second), rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatalf("high-rtt compute: %v", err)
	}
	if hb != 700*time.Millisecond || el != 840*time.Millisecond {
		t.Fatalf("high-rtt = (%s, %s), want (700ms, 840ms)", hb, el)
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
	// Arm 0 (very_short: 150-230ms) when recent_split=0; arm 4 (very_long: 1450-2100ms) when recent_split=1.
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
		heartbeatHeadroom: 5.0,
		electionHeadroom:  6.0,
		backoff:           0.25,
		timeoutMin:        150 * time.Millisecond,
		timeoutMax:        4 * time.Second,
	}
	ctrl := newTimeoutController(cfg, 1, p)
	rng := rand.New(rand.NewSource(7))
	now := time.Now()

	hb1, el1, usedRL, err := ctrl.compute(50*time.Millisecond, 0, 2, now, rng)
	if err != nil || !usedRL {
		t.Fatalf("compute err=%v usedRL=%v", err, usedRL)
	}
	// Arm 0 is 150-230ms, so lease=300ms floors hb and el at 300ms.
	if hb1 != 300*time.Millisecond || el1 != 300*time.Millisecond {
		t.Fatalf("lease floor violated: hb=%s el=%s, want (300ms, 300ms)", hb1, el1)
	}
	// Same arm on the next tick must not re-sample / thrash.
	hb2, el2, _, err := ctrl.compute(50*time.Millisecond, 0, 2, now.Add(250*time.Millisecond), rng)
	if err != nil {
		t.Fatalf("second compute err=%v", err)
	}
	if hb2 != hb1 || el2 != el1 {
		t.Fatalf("same arm re-sampled: (%s, %s) != (%s, %s)", hb2, el2, hb1, el1)
	}
	// Single post-bootstrap bump (2 -> 3) is NOT yet a split storm.
	hbSingle, _, _, err := ctrl.compute(50*time.Millisecond, 0, 3, now.Add(500*time.Millisecond), rng)
	if err != nil {
		t.Fatalf("single bump err=%v", err)
	}
	if hbSingle != 300*time.Millisecond {
		t.Fatalf("single bump unexpectedly triggered recentSplit: hb=%s", hbSingle)
	}
	// Second rapid post-bootstrap bump (3 -> 4) sets recent_split=1 -> arm 4 (1450-2100ms).
	hb3, el3, _, err := ctrl.compute(50*time.Millisecond, 0, 4, now.Add(900*time.Millisecond), rng)
	if err != nil {
		t.Fatalf("third compute err=%v", err)
	}
	if hb3 < 1450*time.Millisecond || hb3 > 2100*time.Millisecond || el3 != hb3 {
		t.Fatalf("arm 4 timeout out of bounds: hb=%s el=%s", hb3, el3)
	}
	// Next tick stays on arm 4 and reuses hb3/el3 exactly.
	hb4, el4, _, err := ctrl.compute(50*time.Millisecond, 0, 4, now.Add(1150*time.Millisecond), rng)
	if err != nil {
		t.Fatalf("fourth compute err=%v", err)
	}
	if hb4 != hb3 || el4 != el3 {
		t.Fatalf("same arm 4 re-sampled: (%s, %s) != (%s, %s)", hb4, el4, hb3, el3)
	}
}
