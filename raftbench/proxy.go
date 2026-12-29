package main

import (
	"bufio"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"net"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// linkProfile is an immutable snapshot of impairment parameters swapped
// atomically so dynamic regime-shift experiments can update links mid-run
// without locks or proxy restarts.
//
// Note: each proxy sits in front of one destination node, so impairment models
// per-destination node delay/jitter/loss rather than independent (src, dst)
// link pairs.
type linkProfile struct {
	delay     time.Duration
	jitter    time.Duration
	loss      float64
	partition bool
}

func parseProfileLine(line string, base linkProfile) (linkProfile, error) {
	next := base
	for _, tok := range strings.Fields(line) {
		kv := strings.SplitN(tok, "=", 2)
		if len(kv) != 2 {
			return base, fmt.Errorf("bad token %q", tok)
		}
		k, v := kv[0], kv[1]
		switch k {
		case "delay":
			d, err := time.ParseDuration(v)
			if err != nil || d < 0 {
				return base, fmt.Errorf("bad delay %q", v)
			}
			next.delay = d
		case "jitter":
			d, err := time.ParseDuration(v)
			if err != nil || d < 0 {
				return base, fmt.Errorf("bad jitter %q", v)
			}
			next.jitter = d
		case "loss":
			f, err := strconv.ParseFloat(v, 64)
			if err != nil || f < 0 || f > 1 {
				return base, fmt.Errorf("bad loss %q", v)
			}
			next.loss = f
		case "partition":
			b, err := strconv.ParseBool(v)
			if err != nil {
				return base, fmt.Errorf("bad partition %q", v)
			}
			next.partition = b
		default:
			return base, fmt.Errorf("unknown field %q", k)
		}
	}
	return next, nil
}

// runProxy is a user-space WAN impairment point placed in front of a Raft
// transport listener. It forwards bytes between the caller and the target,
// applying per-chunk latency, jitter, and a loss model. Because Raft uses
// TCP, "loss" is modeled as a dropped RPC (connection reset) rather than a
// dropped UDP packet.
func runProxy(args []string) {
	fs := flag.NewFlagSet("proxy", flag.ExitOnError)
	listen := fs.String("listen", "127.0.0.1:0", "address to listen on")
	target := fs.String("target", "127.0.0.1:0", "address to forward to")
	delay := fs.Duration("delay", 0, "base one-way delay")
	jitter := fs.Duration("jitter", 0, "random extra delay, uniform in [-jitter, jitter]")
	loss := fs.Float64("loss", 0, "probability of dropping an RPC (connection reset)")
	partition := fs.Bool("partition", false, "drop all connections (network partition)")
	controlStdin := fs.Bool("control-stdin", false, "read live profile updates (delay=... jitter=... loss=... partition=...) from stdin")
	seed := fs.Int64("seed", 1, "random seed")
	_ = fs.Parse(args)

	if *loss < 0 || *loss > 1 {
		fmt.Fprintf(os.Stderr, "proxy: -loss must be in [0, 1], got %v\n", *loss)
		os.Exit(2)
	}
	if *delay < 0 || *jitter < 0 {
		fmt.Fprintf(os.Stderr, "proxy: -delay and -jitter must be non-negative\n")
		os.Exit(2)
	}

	var profile atomic.Pointer[linkProfile]
	initProf := &linkProfile{
		delay:     *delay,
		jitter:    *jitter,
		loss:      *loss,
		partition: *partition,
	}
	profile.Store(initProf)

	if *controlStdin {
		go func() {
			scanner := bufio.NewScanner(os.Stdin)
			for scanner.Scan() {
				line := strings.TrimSpace(scanner.Text())
				if line == "" {
					continue
				}
				cur := *profile.Load()
				next, err := parseProfileLine(line, cur)
				if err != nil {
					fmt.Fprintf(os.Stderr, "proxy control error: %v\n", err)
					continue
				}
				cp := next
				profile.Store(&cp)
			}
		}()
	}

	ln, err := net.Listen("tcp", *listen)
	if err != nil {
		fmt.Fprintf(os.Stderr, "proxy listen %s: %v\n", *listen, err)
		os.Exit(1)
	}
	defer ln.Close()
	fmt.Printf("proxy listening on %s -> %s\n", ln.Addr(), *target)
	_ = os.Stdout.Sync()

	serveProxy(ln, *target, &profile, *seed)
}

func serveProxy(ln net.Listener, target string, profile *atomic.Pointer[linkProfile], seed int64) {
	// Derive per-connection seeds in the single accept goroutine so worker
	// goroutines never share a math/rand.Rand instance.
	seedGen := rand.New(rand.NewSource(seed))
	for {
		src, err := ln.Accept()
		if err != nil {
			if errors.Is(err, net.ErrClosed) {
				return
			}
			fmt.Fprintf(os.Stderr, "accept: %v\n", err)
			continue
		}
		if profile.Load().partition {
			_ = src.Close()
			continue
		}
		connSeed := seedGen.Int63()
		go handleImpaired(src, target, profile, connSeed)
	}
}

func handleImpaired(src net.Conn, target string, profile *atomic.Pointer[linkProfile], connSeed int64) {
	dst, err := net.DialTimeout("tcp", target, 3*time.Second)
	if err != nil {
		_ = src.Close()
		return
	}
	// Disable Nagle so tiny Raft RPCs are not delayed waiting for ACKs.
	if tc, ok := src.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}
	if tc, ok := dst.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}
	done := make(chan struct{}, 2)
	go pumpImpaired(src, dst, profile, rand.New(rand.NewSource(connSeed)), done)
	go pumpImpaired(dst, src, profile, rand.New(rand.NewSource(connSeed^0x5a5a5a5a5a5a5a5a)), done)
	<-done
	<-done
	_ = src.Close()
	_ = dst.Close()
}

// pumpImpaired copies src -> dst, injecting latency on each read chunk and
// occasionally resetting the connection to approximate a failed RPC.
func pumpImpaired(src, dst net.Conn, profile *atomic.Pointer[linkProfile], rng *rand.Rand, done chan struct{}) {
	defer func() { done <- struct{}{} }()
	_ = src.SetReadDeadline(time.Time{})
	_ = dst.SetWriteDeadline(time.Time{})
	buf := make([]byte, 64<<10)
	for {
		n, err := src.Read(buf)
		if n > 0 {
			p := profile.Load()
			if p.partition {
				_ = src.Close()
				_ = dst.Close()
				return
			}
			if p.delay > 0 || p.jitter > 0 {
				wait := p.delay
				if p.jitter > 0 {
					wait += time.Duration(rng.Int63n(int64(p.jitter)*2+1)) - p.jitter
				}
				if wait > 0 {
					time.Sleep(wait)
				}
			}
			if p.loss > 0 && rng.Float64() < p.loss {
				// Drop the RPC: reset both sides so the caller sees failure.
				_ = src.Close()
				_ = dst.Close()
				return
			}
			if _, werr := dst.Write(buf[:n]); werr != nil {
				_ = src.Close()
				_ = dst.Close()
				return
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				if tc, ok := dst.(*net.TCPConn); ok {
					_ = tc.CloseWrite()
					return
				}
			}
			_ = src.Close()
			_ = dst.Close()
			return
		}
	}
}
