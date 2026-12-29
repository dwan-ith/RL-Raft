package main

import (
	"bytes"
	"io"
	"net"
	"sync"
	"testing"
	"time"
)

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
	go serveProxy(proxyLn, echoLn.Addr().String(), 0, time.Millisecond, 0.0, false, 42)
	defer proxyLn.Close()

	// Exercise many concurrent connections through the proxy to catch RNG races
	// under `go test -race` and verify TCP half-close echoes completely.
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
	go serveProxy(proxyLn, echoLn.Addr().String(), 0, 0, 0, true, 7)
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
	go serveProxy(proxyLn, echoLn.Addr().String(), 2*time.Millisecond, 2*time.Millisecond, 0.35, false, 99)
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
