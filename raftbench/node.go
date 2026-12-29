package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand"
	"net"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/hashicorp/go-hclog"
	"github.com/hashicorp/raft"
)

// controllerConfig configures the online timeout controller.
//
// Important hashicorp/raft v1.8.0 semantics (verified against source):
//   - HeartbeatTimeout is the FOLLOWER election-trigger timeout (randomized
//     over [HeartbeatTimeout, 2*HeartbeatTimeout)); leaders actually send
//     heartbeats every randomTimeout(HeartbeatTimeout / 10).
//   - ElectionTimeout is the CANDIDATE campaign timeout (randomized over
//     [ElectionTimeout, 2*ElectionTimeout)).
//   - ValidateConfig requires 5ms <= LeaderLeaseTimeout <= HeartbeatTimeout
//     <= ElectionTimeout.
//   - LeaderLeaseTimeout is NOT part of ReloadableConfig and remains fixed at
//     process startup.
type controllerConfig struct {
	lease             time.Duration
	heartbeatHeadroom float64
	electionHeadroom  float64
	backoff           float64
	timeoutMin        time.Duration
	timeoutMax        time.Duration
}

type timeoutController struct {
	cfg          controllerConfig
	lastTerm     uint64
	termBump     time.Time
	prevTermBump time.Time
	instability  float64
	rlPolicy     *rlPolicy
	lastRLArm    int
	lastRLEl     time.Duration
	lastEl       time.Duration
}

func newTimeoutController(cfg controllerConfig, initialTerm uint64, rl *rlPolicy) *timeoutController {
	return &timeoutController{
		cfg:       cfg,
		lastTerm:  initialTerm,
		rlPolicy:  rl,
		lastRLArm: -1,
		lastEl:    cfg.timeoutMin,
	}
}

func (c *timeoutController) observeTerm(term uint64, now time.Time) {
	switch {
	case term > c.lastTerm:
		// Ignore initial bootstrap/first-leader term advances (<= 2) for split
		// detection and backoff so a healthy startup does not look like a storm.
		if term > 2 {
			c.prevTermBump = c.termBump
			c.termBump = now
			c.instability = c.instability*1.5 + 0.5
			if c.instability > 2.0 {
				c.instability = 2.0
			}
		}
	case term < c.lastTerm:
		c.prevTermBump = c.termBump
		c.termBump = now
	default:
		// Hold backoff across at least one election timeout before decaying so
		// backoff stays active throughout a multi-round WAN election.
		hold := c.lastEl
		if hold < c.cfg.timeoutMin {
			hold = c.cfg.timeoutMin
		}
		if c.termBump.IsZero() || now.Sub(c.termBump) >= hold {
			c.instability -= 0.15
			if c.instability < 0 {
				c.instability = 0
			}
		}
	}
	c.lastTerm = term
}

// recentSplit reports whether two post-bootstrap term advances happened within
// a 4s window (indicating repeated campaigning / split votes).
func (c *timeoutController) recentSplit(now time.Time) bool {
	return !c.prevTermBump.IsZero() &&
		!c.termBump.IsZero() &&
		now.Sub(c.prevTermBump) < 4*time.Second &&
		now.Sub(c.termBump) < 4*time.Second
}

// compute calculates updated (heartbeat, election) timeouts matching
// hashicorp/raft's HeartbeatTimeout (follower trigger) and ElectionTimeout
// (candidate campaign timeout) semantics.
func (c *timeoutController) compute(
	rtt time.Duration,
	lossRate float64,
	term uint64,
	now time.Time,
	rng *rand.Rand,
) (heartbeat, election time.Duration, usedRL bool, err error) {
	c.observeTerm(term, now)

	hbFloor := c.cfg.timeoutMin
	if c.cfg.lease > hbFloor {
		hbFloor = c.cfg.lease
	}
	if hbFloor > c.cfg.timeoutMax {
		hbFloor = c.cfg.timeoutMax
	}

	if c.rlPolicy != nil {
		rttMs := float64(rtt.Microseconds()) / 1000.0
		recent := 0.0
		if c.recentSplit(now) {
			recent = 1.0
		}
		feats := []float64{
			1.0,
			clampF(rttMs/350.0, 0.0, 1.5),
			clampF(lossRate, 0.0, 1.0),
			0.0,
			recent,
		}
		arm, aerr := c.rlPolicy.armIndex(feats)
		if aerr != nil {
			return 0, 0, true, aerr
		}
		if arm != c.lastRLArm || c.lastRLEl == 0 {
			elMs := c.rlPolicy.SampleTimeoutArm(arm, rng)
			c.lastRLArm = arm
			c.lastRLEl = time.Duration(elMs * float64(time.Millisecond))
		}
		// Apply the actor's timeout arm directly to HeartbeatTimeout (the
		// follower election-trigger timeout in hashicorp/raft) and keep
		// ElectionTimeout >= HeartbeatTimeout.
		hb := clampDuration(c.lastRLEl, hbFloor, c.cfg.timeoutMax)
		el := hb
		c.lastEl = el
		return hb, el, true, nil
	}

	multiplier := 1.0 + c.instability*c.cfg.backoff
	hb := time.Duration(float64(rtt) * c.cfg.heartbeatHeadroom * multiplier)
	hb = clampDuration(hb, hbFloor, c.cfg.timeoutMax)

	el := time.Duration(float64(rtt) * c.cfg.electionHeadroom * multiplier)
	el = clampDuration(el, hb, c.cfg.timeoutMax)
	c.lastEl = el
	return hb, el, false, nil
}

func shouldReload(curHb, curEl, newHb, newEl time.Duration) bool {
	if newHb <= 0 || newEl <= 0 {
		return false
	}
	return absDuration(curHb-newHb) > newHb/10 || absDuration(curEl-newEl) > newEl/10
}

// runNode is one Raft server as a separate OS process over real TCP. Peers
// dial this node's advertised (proxy) address, which forwards to the real
// transport listener with link impairment. The log store is in-memory; the
// benchmark is about election behavior, not persistence.
func runNode(args []string) {
	fs := flag.NewFlagSet("node", flag.ExitOnError)
	id := fs.String("id", "", "server id, e.g. node-0")
	bind := fs.String("bind", "127.0.0.1:0", "real transport listen address")
	advertise := fs.String("advertise", "", "address peers use (proxy fronting this node)")
	servers := fs.String("servers", "", `comma-separated id=addr list, e.g. "node-0=127.0.0.1:7410,node-1=127.0.0.1:7411"`)
	bootstrap := fs.Bool("bootstrap", false, "bootstrap the cluster from this node")
	duration := fs.Duration("duration", 0, "exit after this long (0 = until signal)")
	verbose := fs.Bool("v", false, "print raft debug logs")
	heartbeat := fs.Duration("heartbeat", 1*time.Second, "follower election-trigger timeout (leaders heartbeat at ~1/10 of this)")
	election := fs.Duration("election", 1*time.Second, "candidate campaign timeout (must be >= heartbeat)")
	lease := fs.Duration("lease", 300*time.Millisecond, "leader lease (fixed at startup; must be <= heartbeat)")
	adaptive := fs.Bool("adaptive", true, "enable the online adaptive timeout controller")
	policyPath := fs.String("policy", "", "optional path to a mappo_timeout_policy JSON artifact (requires -adaptive=true)")
	probeBind := fs.String("probe-bind", "", "this node's ping listener address")
	probes := fs.String("probes", "", `comma-separated id=addr ping list, e.g. "node-0=127.0.0.1:9510,node-1=127.0.0.1:9511"`)
	heartbeatHeadroom := fs.Float64("hb-headroom", 5.0, "follower HeartbeatTimeout = rtt_p95 * hb-headroom (leader sends every ~hb/10)")
	electionHeadroom := fs.Float64("el-headroom", 6.0, "candidate ElectionTimeout = rtt_p95 * el-headroom (>= heartbeat)")
	backoff := fs.Float64("backoff", 0.25, "extra multiplicative inflation per instability unit")
	timeoutMin := fs.Duration("timeout-min", 150*time.Millisecond, "minimum adapted timeout")
	timeoutMax := fs.Duration("timeout-max", 4*time.Second, "maximum adapted timeout")
	_ = fs.Parse(args)

	if *id == "" || *servers == "" {
		fmt.Fprintln(os.Stderr, "node requires -id and -servers")
		os.Exit(2)
	}
	if *heartbeat <= 0 || *election <= 0 || *lease <= 0 {
		fmt.Fprintln(os.Stderr, "node requires positive -heartbeat, -election, and -lease durations")
		os.Exit(2)
	}
	if *timeoutMin < 5*time.Millisecond || *timeoutMax < *timeoutMin {
		fmt.Fprintln(os.Stderr, "node requires 5ms <= -timeout-min <= -timeout-max")
		os.Exit(2)
	}
	if *heartbeatHeadroom <= 0 || *electionHeadroom <= 0 || *backoff < 0 {
		fmt.Fprintln(os.Stderr, "node requires positive -hb-headroom/-el-headroom and non-negative -backoff")
		os.Exit(2)
	}
	if *policyPath != "" && !*adaptive {
		fmt.Fprintln(os.Stderr, "node: -policy requires -adaptive=true")
		os.Exit(2)
	}

	var loadedRL *rlPolicy
	if *policyPath != "" {
		var rlErr error
		loadedRL, rlErr = loadRLPolicy(*policyPath)
		if rlErr != nil {
			log.Fatalf("policy: %v", rlErr)
		}
	}

	fsm := &kvFSM{m: map[string]string{}}

	_, bindPortStr, err := net.SplitHostPort(*bind)
	if err != nil {
		log.Fatalf("bad -bind %q: %v", *bind, err)
	}
	var bindPort int
	if _, err = fmt.Sscan(bindPortStr, &bindPort); err != nil {
		log.Fatalf("bad -bind port %q: %v", bindPortStr, err)
	}

	var advertiseNetAddr net.Addr
	if *advertise != "" {
		host, portStr, herr := net.SplitHostPort(*advertise)
		if herr != nil {
			log.Fatalf("bad -advertise %q: %v", *advertise, herr)
		}
		var advertisePort int
		if _, err = fmt.Sscan(portStr, &advertisePort); err != nil {
			log.Fatalf("bad -advertise port %q: %v", portStr, err)
		}
		ip := net.ParseIP(host)
		if ip == nil {
			log.Fatalf("bad -advertise host %q", host)
		}
		advertiseNetAddr = &net.TCPAddr{IP: ip, Port: advertisePort}
	}

	transport, err := raft.NewTCPTransport(*bind, advertiseNetAddr, 3, 500*time.Millisecond, io.Discard)
	if err != nil {
		log.Fatalf("transport: %v", err)
	}

	store := raft.NewInmemStore()
	snapshots := raft.NewInmemSnapshotStore()

	conf := raft.DefaultConfig()
	conf.LocalID = raft.ServerID(*id)
	conf.HeartbeatTimeout = *heartbeat
	conf.ElectionTimeout = *election
	if *lease <= *heartbeat {
		conf.LeaderLeaseTimeout = *lease
	} else {
		conf.LeaderLeaseTimeout = *heartbeat
		log.Printf("clamping leader lease %s down to heartbeat %s", *lease, *heartbeat)
	}
	if conf.ElectionTimeout < conf.HeartbeatTimeout {
		conf.ElectionTimeout = conf.HeartbeatTimeout
	}
	conf.CommitTimeout = 20 * time.Millisecond
	if *verbose {
		conf.Logger = hclog.New(&hclog.LoggerOptions{Name: *id, Level: hclog.Info, Output: os.Stderr})
	} else {
		conf.Logger = hclog.NewNullLogger()
	}

	rft, err := raft.NewRaft(conf, fsm, store, store, snapshots, transport)
	if err != nil {
		log.Fatalf("new raft: %v", err)
	}
	if *verbose {
		log.Printf("flags: verbose=%v adaptive=%v policy=%q bootstrap=%v bind=%s advertise=%s", *verbose, *adaptive, *policyPath, *bootstrap, *bind, *advertise)
	}

	ctx, cancel := context.WithCancel(context.Background())
	var outMu sync.Mutex
	writeLine := func(prefix string, payload any) {
		b, merr := json.Marshal(payload)
		if merr != nil {
			return
		}
		outMu.Lock()
		fmt.Printf("%s %s\n", prefix, b)
		_ = os.Stdout.Sync()
		outMu.Unlock()
	}

	var pingLn net.Listener
	if *adaptive {
		peers := parseServers(*probes)
		selfProbe := *probeBind
		if selfProbe == "" {
			selfProbe = fmt.Sprintf("127.0.0.1:%d", bindPort+100)
		}
		ln, perr := startPingListener(selfProbe)
		if perr != nil {
			log.Printf("adaptive controller disabled: %v", perr)
		} else {
			pingLn = ln
			tracker := newRTTTracker(64)
			lossTrack := newLossTracker(64)
			ctrl := newTimeoutController(controllerConfig{
				lease:             conf.LeaderLeaseTimeout,
				heartbeatHeadroom: *heartbeatHeadroom,
				electionHeadroom:  *electionHeadroom,
				backoff:           *backoff,
				timeoutMin:        *timeoutMin,
				timeoutMax:        *timeoutMax,
			}, rft.CurrentTerm(), loadedRL)

			go func() {
				ticker := time.NewTicker(150 * time.Millisecond)
				defer ticker.Stop()
				seenOK := map[string]bool{}
				var seenMu sync.Mutex
				for {
					var wg sync.WaitGroup
					for _, p := range peers {
						if p.id == *id {
							continue
						}
						wg.Add(1)
						go func(peer peerAddr) {
							defer wg.Done()
							d, qerr := probeRTTContext(ctx, peer.addr, 1500*time.Millisecond)
							if qerr == nil {
								tracker.add(d)
								seenMu.Lock()
								seenOK[peer.id] = true
								seenMu.Unlock()
								lossTrack.add(true)
								return
							}
							if ctx.Err() != nil {
								return
							}
							seenMu.Lock()
							reached := seenOK[peer.id]
							seenMu.Unlock()
							if reached {
								lossTrack.add(false)
							}
						}(p)
					}
					wg.Wait()
					select {
					case <-ctx.Done():
						return
					case <-ticker.C:
					}
				}
			}()

			go func() {
				rng := rand.New(rand.NewSource(time.Now().UnixNano() + int64(os.Getpid())))
				ticker := time.NewTicker(250 * time.Millisecond)
				defer ticker.Stop()
				type reloadEvent struct {
					Node  string  `json:"node"`
					RTTMs float64 `json:"rtt_p95_ms"`
					Loss  float64 `json:"loss"`
					HbMs  int64   `json:"hb_ms"`
					ElMs  int64   `json:"el_ms"`
					Inst  float64 `json:"instability"`
					RL    bool    `json:"rl"`
				}
				for {
					select {
					case <-ctx.Done():
						return
					case <-ticker.C:
					}
					rtt, ok := tracker.quantile(0.95)
					term := rft.CurrentTerm()
					if !ok {
						ctrl.observeTerm(term, time.Now())
						continue
					}
					lossR := lossTrack.lossRate()
					newHb, newEl, usedRL, cerr := ctrl.compute(rtt, lossR, term, time.Now(), rng)
					if cerr != nil {
						log.Printf("controller: compute failed: %v", cerr)
						continue
					}
					current := rft.ReloadableConfig()
					if !shouldReload(current.HeartbeatTimeout, current.ElectionTimeout, newHb, newEl) {
						continue
					}
					current.HeartbeatTimeout = newHb
					current.ElectionTimeout = newEl
					if rerr := rft.ReloadConfig(current); rerr != nil {
						log.Printf("controller: reload failed: %v", rerr)
						continue
					}
					writeLine("RELOAD", reloadEvent{
						Node:  *id,
						RTTMs: float64(rtt.Microseconds()) / 1000.0,
						Loss:  lossR,
						HbMs:  newHb.Milliseconds(),
						ElMs:  newEl.Milliseconds(),
						Inst:  ctrl.instability,
						RL:    usedRL,
					})
					if usedRL {
						log.Printf("rl: rtt_p95=%s loss=%.2f heartbeat=%s election=%s", rtt, lossR, newHb, newEl)
					} else {
						log.Printf("controller: rtt_p95=%s instability=%.2f heartbeat=%s election=%s", rtt, ctrl.instability, newHb, newEl)
					}
				}
			}()
		}
	}

	if *bootstrap {
		cfg := raft.Configuration{}
		for _, part := range strings.Split(*servers, ",") {
			kv := strings.SplitN(part, "=", 2)
			if len(kv) != 2 {
				log.Fatalf("bad -servers entry %q (want id=addr)", part)
			}
			cfg.Servers = append(cfg.Servers, raft.Server{
				ID:      raft.ServerID(kv[0]),
				Address: raft.ServerAddress(kv[1]),
			})
		}
		if *verbose {
			log.Printf("bootstrapping with %d servers", len(cfg.Servers))
		}
		if err := rft.BootstrapCluster(cfg).Error(); err != nil {
			log.Fatalf("bootstrap: %v", err)
		}
	}

	type stateEvent struct {
		T     int64  `json:"t_ms"`
		Node  string `json:"node"`
		State string `json:"state"`
		Term  uint64 `json:"term"`
	}

	start := time.Now()
	lastState := raft.Follower
	lastTerm := uint64(0)
	emitted := false
	emit := func() {
		s := rft.State()
		t := rft.CurrentTerm()
		if !emitted || s != lastState || t != lastTerm {
			writeLine("EVENT", stateEvent{
				T:     time.Since(start).Milliseconds(),
				Node:  *id,
				State: s.String(),
				Term:  t,
			})
			lastState, lastTerm = s, t
			emitted = true
		}
	}
	emit()

	go func() {
		ticker := time.NewTicker(2 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				emit()
			}
		}
	}()

	sig := make(chan os.Signal, 2)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
	if *verbose {
		log.Printf("node %s up bind=%s advertise=%s", *id, *bind, *advertise)
	}

	if *duration > 0 {
		timer := time.NewTimer(*duration)
		defer timer.Stop()
		select {
		case <-timer.C:
		case <-sig:
		}
	} else {
		<-sig
	}

	cancel()
	if pingLn != nil {
		_ = pingLn.Close()
	}
	_ = rft.Shutdown().Error()
}

type peerAddr struct {
	id   string
	addr string
}

func clampF(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func clampDuration(v, lo, hi time.Duration) time.Duration {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func parseServers(list string) []peerAddr {
	var peers []peerAddr
	for _, part := range strings.Split(list, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		kv := strings.SplitN(part, "=", 2)
		if len(kv) != 2 {
			continue
		}
		peers = append(peers, peerAddr{id: kv[0], addr: kv[1]})
	}
	return peers
}

func absDuration(d time.Duration) time.Duration {
	if d < 0 {
		return -d
	}
	return d
}
