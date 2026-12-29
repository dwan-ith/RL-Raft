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
// In hashicorp/raft, a node entering PreVote reports State() == Candidate
// while its CurrentTerm() is still equal to the old leader's term (killTerm).
// Only nodes that pass PreVote and start a real election advance to
// term > killTerm. Counting only (node, term) pairs with term > killTerm avoids
// mislabeling PreVote probes as split votes.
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

func startProxyProc(binary string, args []string) (*exec.Cmd, error) {
	cmd := exec.Command(binary, args...)
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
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
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
			return nil, fmt.Errorf("proxy exited before listening")
		}
	case <-time.After(3 * time.Second):
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("proxy did not become ready within 3s")
	}
	return cmd, nil
}

// runExperiment orchestrates a real multi-process Raft cluster behind
// user-space WAN-impairment proxies and reports election/failover metrics.
func runExperiment(args []string) {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	nodes := fs.Int("nodes", 5, "cluster size")
	preset := fs.String("preset", "wan", "lan|wan|degraded|partition")
	duration := fs.Duration("duration", 15*time.Second, "observation window")
	killLeaderAt := fs.Duration("kill-leader-at", 0, "SIGKILL the leader at this time (0 disables)")
	seed := fs.Int64("seed", 7, "random seed")
	realBase := fs.Int("real-base", 8310, "first real transport port")
	proxyBase := fs.Int("proxy-base", 7410, "first proxy port")
	probeRealBase := fs.Int("probe-real-base", 9510, "first real ping port")
	probeProxyBase := fs.Int("probe-proxy-base", 7460, "first ping proxy port")
	out := fs.String("out", "", "write JSON summary here")
	verbose := fs.Bool("v", false, "print node/proxy logs")
	heartbeat := fs.Duration("heartbeat", 300*time.Millisecond, "raft heartbeat timeout for all nodes")
	election := fs.Duration("election", 900*time.Millisecond, "raft election timeout for all nodes")
	lease := fs.Duration("lease", 300*time.Millisecond, "leader lease for all nodes")
	adaptive := fs.Bool("adaptive", true, "enable the online adaptive timeout controller")
	policyPath := fs.String("policy", "", "optional path to a MAPPO actor JSON artifact (requires -adaptive=true)")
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
	switch *preset {
	case "lan":
		for i := range delays {
			delays[i] = 1 * time.Millisecond
			jitters[i] = time.Millisecond / 2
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
	cleaned := false
	cleanup := func() {
		if cleaned {
			return
		}
		cleaned = true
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
		}
		if partitions[i] {
			pArgs = append(pArgs, "-partition")
		}
		cmd, perr := startProxyProc(binary, pArgs)
		if perr != nil {
			failRun("start proxy %d: %v", i, perr)
		}
		procs = append(procs, cmd)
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
		}
		if partitions[i] {
			pArgs = append(pArgs, "-partition")
		}
		cmd, perr := startProxyProc(binary, pArgs)
		if perr != nil {
			failRun("start ping proxy %d: %v", i, perr)
		}
		procs = append(procs, cmd)
	}

	// Start nodes as separate OS processes.
	start := time.Now()
	events := []observedEvent{}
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
				if !strings.HasPrefix(line, "EVENT ") {
					continue
				}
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
			}
		}(stdout)
	}

	// Wait for a leader (deadline 10s).
	leaderIdx := -1
	electionMs := int64(-1)
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		for _, ev := range events {
			if ev.State == "Leader" && leaderIdx < 0 {
				for j, np := range nodeProcs {
					if np.id == ev.Node {
						leaderIdx = j
						electionMs = ev.recvMs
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

	// Maybe kill the leader to measure failover.
	failoverMs := int64(-1)
	candidatesAfterKill := 0
	splitVotesAfterKill := 0
	killMs := int64(-1)
	killTerm := uint64(0)
	killedID := ""
	if *killLeaderAt > 0 {
		waitUntil := start.Add(*killLeaderAt)
		if d := time.Until(waitUntil); d > 0 {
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
	mu.Unlock()

	success := leaderIdx >= 0
	if *killLeaderAt > 0 {
		success = success && failoverMs >= 0
	}
	summary := map[string]any{
		"preset":                 *preset,
		"nodes":                  *nodes,
		"seed":                   *seed,
		"adaptive":               *adaptive,
		"policy":                 *policyPath,
		"election_ms":            electionMs,
		"failover_ms":            failoverMs,
		"total_candidates":       totalCandidates,
		"candidates_after_kill":  candidatesAfterKill,
		"split_votes_after_kill": splitVotesAfterKill,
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
