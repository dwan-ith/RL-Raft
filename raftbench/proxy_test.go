package main

import (
	"bytes"
	"io"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func makeProfilePtr(delay, jitter time.Duration, loss float64, partition bool) *atomic.Pointer[linkProfile] {
	var p atomic.Pointer[linkProfile]
	p.Store(&linkProfile{delay: delay, jitter: jitter, loss: loss, partition: partition})
	return &p
}

func startEchoServer(t *testing.T) net.Listener {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("echo listen: %v", err)
	}
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func(conn net.Conn) {
				defer conn.Close()
				_, _ = io.Copy(conn, conn)
			}(c)
		}
	}()
	return ln
}

func TestProxyConcurrentForwardingRaceFree(t *testing.T) {
	echoLn := startEchoServer(t)
	defer echoLn.Close()

	proxyLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("proxy listen: %v", err)
	}
	prof := makeProfilePtr(0, time.Millisecond, 0.0, false)
	go serveProxy(proxyLn, echoLn.Addr().String(), prof, 42)
	defer proxyLn.Close()

	var wg sync.WaitGroup
	payload := []byte("raftbench-proxy-echo-payload")
	for i := 0; i < 24; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			conn, err := net.DialTimeout("tcp", proxyLn.Addr().String(), 2*time.Second)
			if err != nil {
				t.Errorf("dial proxy: %v", err)
				return
			}
			defer conn.Close()
			_ = conn.SetDeadline(time.Now().Add(3 * time.Second))
			if _, err := conn.Write(payload); err != nil {
				t.Errorf("write: %v", err)
				return
			}
			if tc, ok := conn.(*net.TCPConn); ok {
				_ = tc.CloseWrite()
			}
			got, err := io.ReadAll(conn)
			if err != nil {
				t.Errorf("read: %v", err)
				return
			}
			if !bytes.Equal(got, payload) {
				t.Errorf("echo mismatch: got %q, want %q", got, payload)
			}
		}()
	}
	wg.Wait()
}

func TestProxyPartitionDropsConnections(t *testing.T) {
	echoLn := startEchoServer(t)
	defer echoLn.Close()

	proxyLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("proxy listen: %v", err)
	}
	prof := makeProfilePtr(0, 0, 0, true)
	go serveProxy(proxyLn, echoLn.Addr().String(), prof, 7)
	defer proxyLn.Close()

	conn, err := net.DialTimeout("tcp", proxyLn.Addr().String(), time.Second)
	if err != nil {
		return
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(time.Second))
	_, _ = conn.Write([]byte("hello"))
	buf := make([]byte, 16)
	n, rerr := conn.Read(buf)
	if n != 0 || rerr == nil {
		t.Fatalf("expected partitioned proxy to close connection, got n=%d err=%v", n, rerr)
	}
}

func TestProxyLossAndDelayRaceFree(t *testing.T) {
	echoLn := startEchoServer(t)
	defer echoLn.Close()

	proxyLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("proxy listen: %v", err)
	}
	prof := makeProfilePtr(2*time.Millisecond, 2*time.Millisecond, 0.35, false)
	go serveProxy(proxyLn, echoLn.Addr().String(), prof, 99)
	defer proxyLn.Close()

	var wg sync.WaitGroup
	var dropped, succeeded int64
	var mu sync.Mutex
	payload := []byte("lossy-raftbench-payload")
	for i := 0; i < 30; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			conn, err := net.DialTimeout("tcp", proxyLn.Addr().String(), 2*time.Second)
			if err != nil {
				mu.Lock()
				dropped++
				mu.Unlock()
				return
			}
			defer conn.Close()
			_ = conn.SetDeadline(time.Now().Add(2 * time.Second))
			if _, err := conn.Write(payload); err != nil {
				mu.Lock()
				dropped++
				mu.Unlock()
				return
			}
			if tc, ok := conn.(*net.TCPConn); ok {
				_ = tc.CloseWrite()
			}
			got, err := io.ReadAll(conn)
			mu.Lock()
			defer mu.Unlock()
			if err != nil || !bytes.Equal(got, payload) {
				dropped++
			} else {
				succeeded++
			}
		}()
	}
	wg.Wait()
	if dropped == 0 || succeeded == 0 {
		t.Fatalf("expected mix of dropped and succeeded with loss=0.35, got dropped=%d succeeded=%d", dropped, succeeded)
	}
}

func TestProxyLiveProfileSwitchAndParse(t *testing.T) {
	echoLn := startEchoServer(t)
	defer echoLn.Close()

	proxyLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("proxy listen: %v", err)
	}
	prof := makeProfilePtr(0, 0, 0, true)
	go serveProxy(proxyLn, echoLn.Addr().String(), prof, 13)
	defer proxyLn.Close()

	// Partitioned initially.
	c1, err := net.DialTimeout("tcp", proxyLn.Addr().String(), time.Second)
	if err == nil {
		_ = c1.SetDeadline(time.Now().Add(500 * time.Millisecond))
		_, _ = c1.Write([]byte("blocked"))
		var b [8]byte
		if n, rerr := c1.Read(b[:]); n != 0 || rerr == nil {
			t.Fatalf("expected drop while partitioned, got n=%d err=%v", n, rerr)
		}
		_ = c1.Close()
	}

	// Heal live via parseProfileLine + atomic swap.
	next, err := parseProfileLine("delay=1ms jitter=0s loss=0 partition=false", *prof.Load())
	if err != nil {
		t.Fatalf("parseProfileLine: %v", err)
	}
	prof.Store(&next)

	c2, err := net.DialTimeout("tcp", proxyLn.Addr().String(), time.Second)
	if err != nil {
		t.Fatalf("dial after heal: %v", err)
	}
	defer c2.Close()
	_ = c2.SetDeadline(time.Now().Add(time.Second))
	want := []byte("healed")
	if _, err := c2.Write(want); err != nil {
		t.Fatalf("write after heal: %v", err)
	}
	if tc, ok := c2.(*net.TCPConn); ok {
		_ = tc.CloseWrite()
	}
	got, err := io.ReadAll(c2)
	if err != nil || !bytes.Equal(got, want) {
		t.Fatalf("after heal got (%q, %v), want %q", got, err, want)
	}

	// Reject malformed updates.
	if _, err := parseProfileLine("loss=1.5", next); err == nil {
		t.Fatal("expected parseProfileLine to reject loss > 1")
	}
	if _, err := parseProfileLine("bogus=1", next); err == nil {
		t.Fatal("expected parseProfileLine to reject unknown field")
	}
}
