package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type raftEvent struct {
	TMs   int64  `json:"t_ms"`
	Node  string `json:"node"`
	State string `json:"state"`
	Term  uint64 `json:"term"`
}

type reloadMetric struct {
	Node  string  `json:"node"`
	RTTMs float64 `json:"rtt_p95_ms"`
	Loss  float64 `json:"loss"`
	HbMs  int64   `json:"hb_ms"`
	ElMs  int64   `json:"el_ms"`
	Inst  float64 `json:"instability"`
	RL    bool    `json:"rl"`
}

// observedEvent pairs a node event with the orchestrator's receive timestamp
// so cross-process comparisons do not suffer from per-process startup skew.
type observedEvent struct {
	raftEvent
	recvMs int64
}

type failoverMetrics struct {
	candidatesAfterKill int
	splitVotesAfterKill int
}

// computeFailoverMetrics distinguishes real post-kill election campaigns
// from hashicorp/raft's PreVote transitions and counts actual split-vote /
// failed-election terms.
//
// In hashicorp/raft (raft.go:297-357, 1999-2085), preElectSelf() does not
// increment CurrentTerm(), while electSelf() increments CurrentTerm() by 1
// before broadcasting RequestVote. Counting only (node, term) pairs with
// term > killTerm avoids mislabeling PreVote probes as split votes.
func computeFailoverMetrics(events []observedEvent, killMs int64, killTerm uint64, killedNode string) failoverMetrics {
	candNodesByTerm := map[uint64]map[string]bool{}
	leaderInTerm := map[uint64]bool{}
	maxTerm := killTerm

	for _, ev := range events {
		if ev.recvMs < killMs || ev.Node == killedNode || ev.Term <= killTerm {
			continue
		}
		if ev.Term > maxTerm {
			maxTerm = ev.Term
		}
		switch ev.State {
		case "Candidate":
			if candNodesByTerm[ev.Term] == nil {
				candNodesByTerm[ev.Term] = map[string]bool{}
			}
			candNodesByTerm[ev.Term][ev.Node] = true
		case "Leader":
			leaderInTerm[ev.Term] = true
		}
	}

	candidatesAfterKill := 0
	splitVotes := 0
	for term, nodes := range candNodesByTerm {
		candidatesAfterKill += len(nodes)
		if len(nodes) >= 2 || (!leaderInTerm[term] && term < maxTerm) {
			splitVotes++
		}
	}
	return failoverMetrics{
		candidatesAfterKill: candidatesAfterKill,
		splitVotesAfterKill: splitVotes,
	}
}

// countSplitBrainTerms verifies Raft's Election Safety property across all
// observed events: at most one node may become Leader in any given term.
func countSplitBrainTerms(events []observedEvent) int {
	leadersByTerm := map[uint64]map[string]bool{}
	for _, ev := range events {
		if ev.State != "Leader" {
			continue
		}
		if leadersByTerm[ev.Term] == nil {
			leadersByTerm[ev.Term] = map[string]bool{}
		}
		leadersByTerm[ev.Term][ev.Node] = true
	}
	bad := 0
	for _, nodes := range leadersByTerm {
		if len(nodes) > 1 {
			bad++
		}
	}
	return bad
}

type proxyHandle struct {
	mu    sync.Mutex
	cmd   *exec.Cmd
	stdin io.WriteCloser
}

func (p *proxyHandle) setProfile(delay, jitter time.Duration, loss float64, partition bool) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.stdin == nil {
		return fmt.Errorf("proxy stdin closed")
	}
	_, err := fmt.Fprintf(p.stdin, "delay=%s jitter=%s loss=%.4f partition=%t\n", delay, jitter, loss, partition)
	return err
}

func (p *proxyHandle) closeStdin() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.stdin != nil {
		_ = p.stdin.Close()
		p.stdin = nil
	}
}

func startProxyProc(binary string, args []string) (*proxyHandle, error) {
	cmd := exec.Command(binary, args...)
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		return nil, err
	}

	ready := make(chan bool, 1)
	go func() {
		scanner := bufio.NewScanner(stdout)
		signaled := false
		for scanner.Scan() {
			line := scanner.Text()
			if !signaled && strings.HasPrefix(line, "proxy listening on ") {
				ready <- true
				signaled = true
			}
		}
		if !signaled {
			ready <- false
		}
	}()

	select {
	case ok := <-ready:
		if !ok {
			_ = stdin.Close()
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
			return nil, fmt.Errorf("proxy exited before listening")
		}
	case <-time.After(3 * time.Second):
		_ = stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("proxy did not become ready within 3s")
	}
	return &proxyHandle{cmd: cmd, stdin: stdin}, nil
}

// runExperiment orchestrates a real multi-process Raft cluster behind
// user-space WAN-impairment proxies and reports election/failover metrics.
func runExperiment(args []string) {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	nodes := fs.Int("nodes", 5, "cluster size")
	preset := fs.String("preset", "wan", "lan|wan|degraded|partition|shift")
	duration := fs.Duration("duration", 15*time.Second, "observation window")
	killLeaderAt := fs.Duration("kill-leader-at", 0, "SIGKILL the leader at this time (0 disables)")
	seed := fs.Int64("seed", 7, "random seed")
	realBase := fs.Int("real-base", 8310, "first real transport port")
	proxyBase := fs.Int("proxy-base", 7410, "first proxy port")
	probeRealBase := fs.Int("probe-real-base", 9510, "first real ping port")
	probeProxyBase := fs.Int("probe-proxy-base", 7460, "first ping proxy port")
	out := fs.String("out", "", "write JSON summary here")
	verbose := fs.Bool("v", false, "print node/proxy logs")
	heartbeat := fs.Duration("heartbeat", 300*time.Millisecond, "startup follower election-trigger timeout")
	election := fs.Duration("election", 300*time.Millisecond, "startup candidate campaign timeout (>= heartbeat)")
	lease := fs.Duration("lease", 300*time.Millisecond, "leader lease (fixed at startup; must be <= heartbeat)")
	adaptive := fs.Bool("adaptive", true, "enable the online adaptive timeout controller")
	policyPath := fs.String("policy", "", "optional path to a mappo_timeout_policy JSON artifact (requires -adaptive=true)")
	_ = fs.Parse(args)

	if *nodes < 1 {
		logFatalf("-nodes must be >= 1, got %d", *nodes)
	}
	if *heartbeat <= 0 || *election <= 0 || *lease <= 0 {
		logFatalf("-heartbeat, -election, and -lease must be positive")
	}
	if *preset == "partition" && *nodes < 3 {
		logFatalf("-preset partition requires at least 3 nodes for a majority side, got %d", *nodes)
	}
	if *policyPath != "" && !*adaptive {
		logFatalf("-policy requires -adaptive=true")
	}

	binary, err := os.Executable()
	if err != nil {
		logFatalf("resolving self: %v", err)
	}

	rng := rand.New(rand.NewSource(*seed))
	delays := make([]time.Duration, *nodes)
	jitters := make([]time.Duration, *nodes)
	losses := make([]float64, *nodes)
	partitions := make([]bool, *nodes)
	shiftWanDelays := make([]time.Duration, *nodes)
	switch *preset {
	case "lan", "shift":
		for i := range delays {
			delays[i] = 1 * time.Millisecond
			jitters[i] = time.Millisecond / 2
			shiftWanDelays[i] = time.Duration(40+rng.Intn(40)) * time.Millisecond
		}
	case "wan":
		for i := range delays {
			delays[i] = time.Duration(40+rng.Intn(40)) * time.Millisecond
			jitters[i] = 15 * time.Millisecond
			losses[i] = 0.01
		}
	case "degraded":
		for i := range delays {
			delays[i] = time.Duration(80+rng.Intn(70)) * time.Millisecond
			jitters[i] = 40 * time.Millisecond
			losses[i] = 0.03
		}
	case "partition":
		for i := range delays {
			delays[i] = time.Duration(40+rng.Intn(40)) * time.Millisecond
			jitters[i] = 15 * time.Millisecond
			losses[i] = 0.01
		}
		// Isolate the highest-id node (minority side).
		partitions[*nodes-1] = true
	default:
		logFatalf("unknown preset %q", *preset)
	}

	// Shared server list (advertised proxy addresses).
	serverParts := make([]string, *nodes)
	probeParts := make([]string, *nodes)
	for i := 0; i < *nodes; i++ {
		serverParts[i] = fmt.Sprintf("node-%d=127.0.0.1:%d", i, *proxyBase+i)
		probeParts[i] = fmt.Sprintf("node-%d=127.0.0.1:%d", i, *probeProxyBase+i)
	}
	serverList := strings.Join(serverParts, ",")
	probeList := strings.Join(probeParts, ",")

	procs := []*exec.Cmd{}
	raftProxies := []*proxyHandle{}
	pingProxies := []*proxyHandle{}
	shiftStop := make(chan struct{})
	var shiftWG sync.WaitGroup
	cleaned := false
	cleanup := func() {
		if cleaned {
			return
		}
		cleaned = true
		close(shiftStop)
		shiftWG.Wait()
		for _, ph := range raftProxies {
			ph.closeStdin()
		}
		for _, ph := range pingProxies {
			ph.closeStdin()
		}
		for _, cmd := range procs {
			if cmd.Process != nil {
				_ = cmd.Process.Signal(syscall.SIGTERM)
			}
		}
		for _, cmd := range procs {
			_ = cmd.Wait()
		}
	}
	defer cleanup()

	failRun := func(format string, args ...any) {
		cleanup()
		fmt.Fprintf(os.Stderr, "raftbench: "+format+"\n", args...)
		os.Exit(1)
	}

	// Start Raft transport proxies and wait until each is listening.
	for i := 0; i < *nodes; i++ {
		listen := fmt.Sprintf("127.0.0.1:%d", *proxyBase+i)
		target := fmt.Sprintf("127.0.0.1:%d", *realBase+i)
		pArgs := []string{
			"proxy",
			"-listen", listen,
			"-target", target,
			"-delay", delays[i].String(),
			"-jitter", jitters[i].String(),
			"-loss", fmt.Sprintf("%.4f", losses[i]),
			"-seed", fmt.Sprintf("%d", *seed+int64(i)+1),
			"-control-stdin",
		}
		if partitions[i] {
			pArgs = append(pArgs, "-partition")
		}
		ph, perr := startProxyProc(binary, pArgs)
		if perr != nil {
			failRun("start proxy %d: %v", i, perr)
		}
		raftProxies = append(raftProxies, ph)
		procs = append(procs, ph.cmd)
	}

	// Start ping proxies with the same impairment as the Raft path.
	for i := 0; i < *nodes; i++ {
		listen := fmt.Sprintf("127.0.0.1:%d", *probeProxyBase+i)
		target := fmt.Sprintf("127.0.0.1:%d", *probeRealBase+i)
		pArgs := []string{
			"proxy",
			"-listen", listen,
			"-target", target,
			"-delay", delays[i].String(),
			"-jitter", jitters[i].String(),
			"-loss", fmt.Sprintf("%.4f", losses[i]),
			"-seed", fmt.Sprintf("%d", *seed+1000+int64(i)+1),
			"-control-stdin",
		}
		if partitions[i] {
			pArgs = append(pArgs, "-partition")
		}
		ph, perr := startProxyProc(binary, pArgs)
		if perr != nil {
			failRun("start ping proxy %d: %v", i, perr)
		}
		pingProxies = append(pingProxies, ph)
		procs = append(procs, ph.cmd)
	}

	// Start nodes as separate OS processes.
	start := time.Now()
	events := []observedEvent{}
	reloads := []reloadMetric{}
	var mu sync.Mutex
	type nodeProc struct {
		cmd *exec.Cmd
		id  string
	}
	nodeProcs := []nodeProc{}
	for i := 0; i < *nodes; i++ {
		id := fmt.Sprintf("node-%d", i)
		nArgs := []string{
			"node",
			"-id", id,
			"-bind", fmt.Sprintf("127.0.0.1:%d", *realBase+i),
			"-advertise", fmt.Sprintf("127.0.0.1:%d", *proxyBase+i),
			"-servers", serverList,
			"-probes", probeList,
			"-probe-bind", fmt.Sprintf("127.0.0.1:%d", *probeRealBase+i),
			"-adaptive=" + strconv.FormatBool(*adaptive),
			"-heartbeat", heartbeat.String(),
			"-election", election.String(),
			"-lease", lease.String(),
		}
		if *policyPath != "" {
			nArgs = append(nArgs, "-policy", *policyPath)
		}
		if i == 0 {
			nArgs = append(nArgs, "-bootstrap")
		}
		if *verbose {
			nArgs = append(nArgs, "-v")
		}
		cmd := exec.Command(binary, nArgs...)
		if *verbose {
			cmd.Stderr = os.Stderr
		}
		stdout, serr := cmd.StdoutPipe()
		if serr != nil {
			failRun("pipe %s: %v", id, serr)
		}
		if serr := cmd.Start(); serr != nil {
			failRun("start %s: %v", id, serr)
		}
		procs = append(procs, cmd)
		nodeProcs = append(nodeProcs, nodeProc{cmd: cmd, id: id})
		go func(r io.Reader) {
			scanner := bufio.NewScanner(r)
			for scanner.Scan() {
				line := scanner.Text()
				switch {
				case strings.HasPrefix(line, "EVENT "):
					var ev raftEvent
					if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "EVENT ")), &ev); err != nil {
						continue
					}
					obs := observedEvent{raftEvent: ev, recvMs: time.Since(start).Milliseconds()}
					mu.Lock()
					events = append(events, obs)
					mu.Unlock()
					if *verbose {
						fmt.Fprintf(os.Stderr, "[event] %s\n", line)
					}
				case strings.HasPrefix(line, "RELOAD "):
					var rm reloadMetric
					if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "RELOAD ")), &rm); err != nil {
						continue
					}
					mu.Lock()
					reloads = append(reloads, rm)
					mu.Unlock()
				}
			}
		}(stdout)
	}

	// Wait for initial leader (deadline 10s).
	leaderIdx := -1
	electionMs := int64(-1)
	var leaderElectedAt time.Time
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		for _, ev := range events {
			if ev.State == "Leader" && leaderIdx < 0 {
				for j, np := range nodeProcs {
					if np.id == ev.Node {
						leaderIdx = j
						electionMs = ev.recvMs
						leaderElectedAt = time.Now()
						break
					}
				}
			}
		}
		mu.Unlock()
		if leaderIdx >= 0 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if leaderIdx < 0 {
		failRun("no leader elected within 10s\npreset=%s", *preset)
	}
	fmt.Printf("[%8.3fs] election complete: leader=%s (%dms)\n", time.Since(start).Seconds(), nodeProcs[leaderIdx].id, electionMs)

	// Optional live regime shift: LAN -> WAN -> LAN without restarting nodes.
	setAllProfiles := func(label string, ds []time.Duration, jitter time.Duration, loss float64) {
		fmt.Printf("[%8.3fs] shift -> %s\n", time.Since(start).Seconds(), label)
		for i := 0; i < *nodes; i++ {
			if err := raftProxies[i].setProfile(ds[i], jitter, loss, false); err != nil {
				fmt.Fprintf(os.Stderr, "raft proxy %d profile update failed: %v\n", i, err)
			}
			if err := pingProxies[i].setProfile(ds[i], jitter, loss, false); err != nil {
				fmt.Fprintf(os.Stderr, "ping proxy %d profile update failed: %v\n", i, err)
			}
		}
	}
	if *preset == "shift" {
		time.Sleep(2 * time.Second)
		setAllProfiles("wan (40-80ms delay, 15ms jitter, 1% loss)", shiftWanDelays, 15*time.Millisecond, 0.01)
		wanHold := 4 * time.Second
		if *killLeaderAt > 0 {
			// Hold WAN until killLeaderAt has passed, then heal back to LAN.
			shiftWG.Add(1)
			go func() {
				defer shiftWG.Done()
				timer := time.NewTimer(wanHold)
				defer timer.Stop()
				select {
				case <-shiftStop:
					return
				case <-timer.C:
				}
				lanDs := make([]time.Duration, *nodes)
				for i := range lanDs {
					lanDs[i] = 1 * time.Millisecond
				}
				setAllProfiles("lan (1ms delay, 0.5ms jitter, 0% loss)", lanDs, time.Millisecond/2, 0.0)
			}()
		} else {
			time.Sleep(wanHold)
			lanDs := make([]time.Duration, *nodes)
			for i := range lanDs {
				lanDs[i] = 1 * time.Millisecond
			}
			setAllProfiles("lan (1ms delay, 0.5ms jitter, 0% loss)", lanDs, time.Millisecond/2, 0.0)
		}
	}

	// Maybe kill the current leader to measure failover.
	failoverMs := int64(-1)
	candidatesAfterKill := 0
	splitVotesAfterKill := 0
	killMs := int64(-1)
	killTerm := uint64(0)
	killedID := ""
	if *killLeaderAt > 0 {
		// Ensure the initial leader has time to replicate the bootstrap
		// LogConfiguration entry before SIGKILL; otherwise followers with an
		// empty peer list (servers=[]) can never hold a replacement election.
		targetKillTime := start.Add(*killLeaderAt)
		minPostElect := leaderElectedAt.Add(time.Second)
		if minPostElect.After(targetKillTime) {
			targetKillTime = minPostElect
		}
		if d := time.Until(targetKillTime); d > 0 {
			time.Sleep(d)
		}
		// Pick the most recent Leader observed before killMs in case leadership
		// changed between initial election and killLeaderAt.
		killMs = time.Since(start).Milliseconds()
		targetIdx := leaderIdx
		mu.Lock()
		for _, ev := range events {
			if ev.recvMs <= killMs && ev.State == "Leader" {
				for j, np := range nodeProcs {
					if np.id == ev.Node {
						targetIdx = j
						if ev.Term > killTerm {
							killTerm = ev.Term
						}
						break
					}
				}
			}
		}
		killTarget := nodeProcs[targetIdx]
		killedID = killTarget.id
		for _, ev := range events {
			if ev.Node == killedID && ev.Term > killTerm {
				killTerm = ev.Term
			}
		}
		mu.Unlock()
		fmt.Printf("[%8.3fs] SIGKILL leader %s (term=%d)\n", time.Since(start).Seconds(), killedID, killTerm)
		_ = killTarget.cmd.Process.Kill()
		deadline = time.Now().Add(10 * time.Second)
		for time.Now().Before(deadline) {
			mu.Lock()
			for _, ev := range events {
				if ev.recvMs >= killMs && ev.State == "Leader" && ev.Node != killedID {
					failoverMs = ev.recvMs - killMs
					break
				}
			}
			mu.Unlock()
			if failoverMs >= 0 {
				break
			}
			time.Sleep(2 * time.Millisecond)
		}
		if failoverMs >= 0 {
			fmt.Printf("[%8.3fs] failover complete in %dms\n", time.Since(start).Seconds(), failoverMs)
		} else {
			fmt.Printf("[%8.3fs] FAIL: no new leader within 10s after SIGKILL leader %s\n", time.Since(start).Seconds(), killedID)
		}
	}

	// Observe steady state.
	time.Sleep(*duration)

	mu.Lock()
	maxTerm := uint64(0)
	totalCandidates := 0
	finalTerms := map[string]uint64{}
	for _, ev := range events {
		if ev.Term > maxTerm {
			maxTerm = ev.Term
		}
		if ev.State == "Candidate" {
			totalCandidates++
		}
		finalTerms[ev.Node] = ev.Term
	}
	if killMs >= 0 {
		fm := computeFailoverMetrics(events, killMs, killTerm, killedID)
		candidatesAfterKill = fm.candidatesAfterKill
		splitVotesAfterKill = fm.splitVotesAfterKill
	}
	splitBrainTerms := countSplitBrainTerms(events)
	reloadCount := len(reloads)
	minHbMs, maxHbMs := int64(0), int64(0)
	finalHbByNode := map[string]int64{}
	for i, rm := range reloads {
		if i == 0 || rm.HbMs < minHbMs {
			minHbMs = rm.HbMs
		}
		if rm.HbMs > maxHbMs {
			maxHbMs = rm.HbMs
		}
		finalHbByNode[rm.Node] = rm.HbMs
	}
	mu.Unlock()

	success := leaderIdx >= 0 && splitBrainTerms == 0
	if *killLeaderAt > 0 {
		success = success && failoverMs >= 0
	}
	summary := map[string]any{
		"preset":                 *preset,
		"nodes":                  *nodes,
		"seed":                   *seed,
		"adaptive":               *adaptive,
		"policy":                 *policyPath,
		"heartbeat_ms":           heartbeat.Milliseconds(),
		"election_start_ms":      election.Milliseconds(),
		"lease_ms":               lease.Milliseconds(),
		"election_ms":            electionMs,
		"failover_ms":            failoverMs,
		"total_candidates":       totalCandidates,
		"candidates_after_kill":  candidatesAfterKill,
		"split_votes_after_kill": splitVotesAfterKill,
		"split_brain_terms":      splitBrainTerms,
		"reloads":                reloadCount,
		"min_hb_ms":              minHbMs,
		"max_hb_ms":              maxHbMs,
		"final_hb_ms":            finalHbByNode,
		"max_term":               maxTerm,
		"final_terms":            finalTerms,
		"success":                success,
	}
	b, _ := json.MarshalIndent(summary, "", "  ")
	fmt.Printf("SUMMARY %s\n", b)
	if *out != "" {
		if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
			failRun("mkdir %s: %v", filepath.Dir(*out), err)
		}
		if err := os.WriteFile(*out, b, 0o644); err != nil {
			failRun("write %s: %v", *out, err)
		}
	}
}

func logFatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "raftbench: "+format+"\n", args...)
	os.Exit(1)
}
