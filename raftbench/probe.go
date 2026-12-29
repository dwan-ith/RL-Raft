package main

import (
	"context"
	"fmt"
	"io"
	"net"
	"sort"
	"sync"
	"time"
)

// pingListener is a tiny TCP responder used to estimate inter-node RTT.
// It deliberately lives outside the Raft protocol so measurement never
// interferes with consensus messages.
func startPingListener(addr string) (net.Listener, error) {
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, fmt.Errorf("ping listener %s: %w", addr, err)
	}
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go answerPing(conn)
		}
	}()
	return ln, nil
}

func answerPing(conn net.Conn) {
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(2 * time.Second))
	var buf [4]byte
	if _, err := io.ReadFull(conn, buf[:]); err != nil {
		return
	}
	if string(buf[:]) == "PING" {
		_, _ = conn.Write([]byte("PONG"))
	}
}

// probeRTT measures one round trip to the peer's ping listener.
func probeRTT(target string, timeout time.Duration) (time.Duration, error) {
	return probeRTTContext(context.Background(), target, timeout)
}

func probeRTTContext(ctx context.Context, target string, timeout time.Duration) (time.Duration, error) {
	start := time.Now()
	d := net.Dialer{Timeout: timeout}
	conn, err := d.DialContext(ctx, "tcp", target)
	if err != nil {
		return 0, err
	}
	defer conn.Close()
	deadline := time.Now().Add(timeout)
	if ctxDeadline, ok := ctx.Deadline(); ok && ctxDeadline.Before(deadline) {
		deadline = ctxDeadline
	}
	_ = conn.SetDeadline(deadline)
	if _, err := conn.Write([]byte("PING")); err != nil {
		return 0, err
	}
	var buf [4]byte
	if _, err := io.ReadFull(conn, buf[:]); err != nil {
		return 0, err
	}
	if string(buf[:]) != "PONG" {
		return 0, fmt.Errorf("bad ping reply %q", string(buf[:]))
	}
	return time.Since(start), nil
}

// rttTracker keeps a bounded sliding window of RTT samples and computes quantiles.
type rttTracker struct {
	mu      sync.Mutex
	samples []time.Duration
	cap     int
}

func newRTTTracker(cap int) *rttTracker {
	if cap < 8 {
		cap = 8
	}
	return &rttTracker{samples: make([]time.Duration, 0, cap), cap: cap}
}

func (t *rttTracker) add(d time.Duration) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.samples = append(t.samples, d)
	if len(t.samples) > t.cap {
		copy(t.samples, t.samples[len(t.samples)-t.cap:])
		t.samples = t.samples[:t.cap]
	}
}

func (t *rttTracker) quantile(p float64) (time.Duration, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.samples) < 8 {
		return 0, false
	}
	if p < 0 {
		p = 0
	} else if p > 1 {
		p = 1
	}
	s := make([]time.Duration, len(t.samples))
	copy(s, t.samples)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	idx := int(p * float64(len(s)-1))
	return s[idx], true
}

// lossTracker keeps a bounded sliding window of probe outcomes so transient
// loss bursts decay once the link recovers.
type lossTracker struct {
	mu       sync.Mutex
	outcomes []bool
	cap      int
}

func newLossTracker(cap int) *lossTracker {
	if cap < 1 {
		cap = 1
	}
	return &lossTracker{outcomes: make([]bool, 0, cap), cap: cap}
}

func (t *lossTracker) add(ok bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.outcomes = append(t.outcomes, ok)
	if len(t.outcomes) > t.cap {
		copy(t.outcomes, t.outcomes[len(t.outcomes)-t.cap:])
		t.outcomes = t.outcomes[:t.cap]
	}
}

func (t *lossTracker) lossRate() float64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.outcomes) == 0 {
		return 0.0
	}
	fails := 0
	for _, ok := range t.outcomes {
		if !ok {
			fails++
		}
	}
	return float64(fails) / float64(len(t.outcomes))
}
