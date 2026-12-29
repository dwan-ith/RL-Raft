package main

import (
	"testing"
	"time"
)

func TestRTTTrackerQuantileAndEviction(t *testing.T) {
	tr := newRTTTracker(10)
	if _, ok := tr.quantile(0.95); ok {
		t.Fatal("expected quantile to return false with fewer than 8 samples")
	}
	for i := 1; i <= 7; i++ {
		tr.add(time.Duration(i) * time.Millisecond)
	}
	if _, ok := tr.quantile(0.5); ok {
		t.Fatal("expected quantile to return false with 7 samples")
	}
	tr.add(8 * time.Millisecond)
	if q, ok := tr.quantile(0.0); !ok || q != 1*time.Millisecond {
		t.Fatalf("p0 = (%s, %v), want (1ms, true)", q, ok)
	}
	if q, ok := tr.quantile(1.0); !ok || q != 8*time.Millisecond {
		t.Fatalf("p100 = (%s, %v), want (8ms, true)", q, ok)
	}
	// Out-of-range quantiles clamp safely.
	if q, ok := tr.quantile(-1.0); !ok || q != 1*time.Millisecond {
		t.Fatalf("clamped p<0 = (%s, %v), want (1ms, true)", q, ok)
	}
	if q, ok := tr.quantile(2.0); !ok || q != 8*time.Millisecond {
		t.Fatalf("clamped p>1 = (%s, %v), want (8ms, true)", q, ok)
	}

	// Push 10 high samples so earlier low samples are evicted.
	for i := 0; i < 10; i++ {
		tr.add(100 * time.Millisecond)
	}
	if q, ok := tr.quantile(0.0); !ok || q != 100*time.Millisecond {
		t.Fatalf("after eviction p0 = (%s, %v), want (100ms, true)", q, ok)
	}
}

func TestLossTrackerWindowRecovery(t *testing.T) {
	lt := newLossTracker(4)
	if r := lt.lossRate(); r != 0.0 {
		t.Fatalf("empty lossRate = %v, want 0", r)
	}
	lt.add(false)
	lt.add(false)
	lt.add(true)
	lt.add(true)
	if r := lt.lossRate(); r != 0.5 {
		t.Fatalf("half-failed lossRate = %v, want 0.5", r)
	}
	// Four consecutive successes flush the earlier failures.
	for i := 0; i < 4; i++ {
		lt.add(true)
	}
	if r := lt.lossRate(); r != 0.0 {
		t.Fatalf("recovered lossRate = %v, want 0", r)
	}
}

func TestPingListenerAndProbeRTT(t *testing.T) {
	ln, err := startPingListener("127.0.0.1:0")
	if err != nil {
		t.Fatalf("startPingListener: %v", err)
	}
	defer ln.Close()

	rtt, err := probeRTT(ln.Addr().String(), time.Second)
	if err != nil {
		t.Fatalf("probeRTT: %v", err)
	}
	if rtt <= 0 || rtt > time.Second {
		t.Fatalf("unexpected RTT %s", rtt)
	}
}
