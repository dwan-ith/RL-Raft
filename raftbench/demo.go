// Command raftbench runs a real Raft cluster (hashicorp/raft over real TCP)
// and reports leader election and failover behavior.
//
// Milestone 1: single-process cluster on 127.0.0.1 to validate the transport,
// FSM, and observation path. Separate processes and network impairment proxies
// come next.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/hashicorp/go-hclog"
	"github.com/hashicorp/raft"
)

// kvFSM is a minimal deterministic state machine for the benchmark.
type kvFSM struct {
	mu sync.Mutex
	m  map[string]string
}

func (f *kvFSM) Apply(l *raft.Log) interface{} {
	f.mu.Lock()
	defer f.mu.Unlock()
	parts := strings.SplitN(string(l.Data), "=", 2)
	if len(parts) != 2 {
		return fmt.Errorf("bad command %q", string(l.Data))
	}
	f.m[parts[0]] = parts[1]
	return parts[0]
}

func (f *kvFSM) Snapshot() (raft.FSMSnapshot, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	copy := make(map[string]string, len(f.m))
	for k, v := range f.m {
		copy[k] = v
	}
	b, err := json.Marshal(copy)
	if err != nil {
		return nil, err
	}
	return &kvSnapshot{data: b}, nil
}

func (f *kvFSM) Restore(rc io.ReadCloser) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	b, err := io.ReadAll(rc)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, &f.m); err != nil {
		return fmt.Errorf("restore kv snapshot: %w", err)
	}
	if f.m == nil {
		f.m = map[string]string{}
	}
	return nil
}

type kvSnapshot struct{ data []byte }

func (s *kvSnapshot) Persist(sink raft.SnapshotSink) error {
	_, err := sink.Write(s.data)
	if err != nil {
		_ = sink.Cancel()
		return err
	}
	return sink.Close()
}

func (s *kvSnapshot) Release() {}

type node struct {
	id   string
	addr string
	rft  *raft.Raft
	fsm  *kvFSM
}

func runDemo(args []string) {
	fs := flag.NewFlagSet("demo", flag.ExitOnError)
	nodes := fs.Int("nodes", 5, "cluster size")
	basePort := fs.Int("base-port", 7100, "first TCP port")
	runDuration := fs.Duration("duration", 12*time.Second, "how long to run after leader election")
	cmds := fs.Int("commands", 25, "number of client commands to apply")
	verbose := fs.Bool("v", false, "print raft internals")
	_ = fs.Parse(args)

	addrs := make([]string, *nodes)
	for i := range addrs {
		addrs[i] = fmt.Sprintf("127.0.0.1:%d", *basePort+i)
	}

	ids := make([]raft.ServerID, *nodes)
	for i := range ids {
		ids[i] = raft.ServerID(fmt.Sprintf("node-%d", i))
	}

	transports := make([]*raft.NetworkTransport, *nodes)
	nodesOut := make([]*node, *nodes)
	for i := 0; i < *nodes; i++ {
		conf := raft.DefaultConfig()
		conf.LocalID = ids[i]
		// etcd-like defaults scaled down for a laptop.
		conf.HeartbeatTimeout = 100 * time.Millisecond
		conf.ElectionTimeout = 300 * time.Millisecond
		conf.LeaderLeaseTimeout = 50 * time.Millisecond
		conf.CommitTimeout = 20 * time.Millisecond
		if *verbose {
			conf.Logger = hclog.New(&hclog.LoggerOptions{Name: string(ids[i]), Level: hclog.Info, Output: os.Stderr})
		} else {
			conf.Logger = hclog.NewNullLogger()
		}

		transport, err := raft.NewTCPTransport(addrs[i], nil, 3, 500*time.Millisecond, io.Discard)
		if err != nil {
			log.Fatalf("transport %s: %v", ids[i], err)
		}
		fsm := &kvFSM{m: map[string]string{}}
		store := raft.NewInmemStore()
		snapshots := raft.NewInmemSnapshotStore()
		rft, err := raft.NewRaft(conf, fsm, store, store, snapshots, transport)
		if err != nil {
			log.Fatalf("new raft %s: %v", ids[i], err)
		}
		transports[i] = transport
		nodesOut[i] = &node{id: string(ids[i]), addr: addrs[i], rft: rft, fsm: fsm}
	}

	// Bootstrap from the first node.
	configuration := raft.Configuration{}
	for i := 0; i < *nodes; i++ {
		configuration.Servers = append(configuration.Servers, raft.Server{
			ID:      ids[i],
			Address: raft.ServerAddress(addrs[i]),
		})
	}
	if err := nodesOut[0].rft.BootstrapCluster(configuration).Error(); err != nil {
		log.Fatalf("bootstrap: %v", err)
	}

	start := time.Now()
	logf := func(format string, args ...any) {
		fmt.Printf("[%8.3fs] %s\n", time.Since(start).Seconds(), fmt.Sprintf(format, args...))
	}

	// Watch state transitions for a short window.
	lastState := map[string]raft.RaftState{}
	lastTerm := map[string]uint64{}
	deadline := time.Now().Add(*runDuration + 5*time.Second)
	leaderKnown := false
	for time.Now().Before(deadline) {
		for _, n := range nodesOut {
			state := n.rft.State()
			term := n.rft.CurrentTerm()
			if lastState[n.id] != state || lastTerm[n.id] != term {
				logf("node=%s addr=%s state=%s term=%d", n.id, n.addr, state, term)
				lastState[n.id] = state
				lastTerm[n.id] = term
			}
			if state == raft.Leader {
				leaderKnown = true
			}
		}
		if leaderKnown && time.Since(start) > 2*time.Second {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}

	// Find the leader.
	leader := -1
	for i, n := range nodesOut {
		if n.rft.State() == raft.Leader {
			leader = i
			break
		}
	}
	if leader < 0 {
		logf("NO LEADER ELECTED within %s", *runDuration)
		for _, n := range nodesOut {
			_ = n.rft.Shutdown()
		}
		os.Exit(1)
	}
	logf("leader=%s addr=%s term=%d", nodesOut[leader].id, nodesOut[leader].addr, nodesOut[leader].rft.CurrentTerm())

	// Apply commands and measure apply latency.
	applyDurations := make([]time.Duration, 0, *cmds)
	for j := 0; j < *cmds; j++ {
		before := time.Now()
		f := nodesOut[leader].rft.Apply([]byte(fmt.Sprintf("key-%d=value-%d", j, j)), 2*time.Second)
		if err := f.Error(); err != nil {
			logf("apply %d failed: %v", j, err)
			continue
		}
		applyDurations = append(applyDurations, time.Since(before))
	}
	if len(applyDurations) == 0 {
		logf("applied=0 (all %d commands failed)", *cmds)
	} else {
		var total time.Duration
		var max time.Duration
		for _, d := range applyDurations {
			total += d
			if d > max {
				max = d
			}
		}
		logf("applied=%d mean_apply=%s max_apply=%s", len(applyDurations), total/time.Duration(len(applyDurations)), max)
	}

	// Wait until followers have applied the same number of entries.
	committed := nodesOut[leader].rft.CommitIndex()
	deadline = time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		allCaughtUp := true
		for i, n := range nodesOut {
			if i == leader {
				continue
			}
			if n.rft.AppliedIndex() != committed {
				allCaughtUp = false
			}
		}
		if allCaughtUp {
			logf("all followers applied index=%d", committed)
			break
		}
		time.Sleep(2 * time.Millisecond)
	}

	// Keep running briefly to surface spurious elections under steady state.
	logf("observing steady state for %s", *runDuration)
	time.Sleep(*runDuration)
	leaderState := nodesOut[leader].fsm.snapshotMap()
	diverged := false
	for i, n := range nodesOut {
		logf("final node-%d state=%s term=%d commit=%d applied=%d", i, n.rft.State(), n.rft.CurrentTerm(), n.rft.CommitIndex(), n.rft.AppliedIndex())
		if i != leader {
			got := n.fsm.snapshotMap()
			if !mapsEqual(leaderState, got) {
				logf("STATE DIVERGENCE on node-%d: got %d keys, want %d keys", i, len(got), len(leaderState))
				diverged = true
			}
		}
	}
	if diverged {
		for _, n := range nodesOut {
			_ = n.rft.Shutdown()
		}
		os.Exit(1)
	}
	logf("state machine verified identical across all %d nodes (%d keys)", *nodes, len(leaderState))

	for _, n := range nodesOut {
		_ = n.rft.Shutdown()
	}
}

func (f *kvFSM) snapshotMap() map[string]string {
	f.mu.Lock()
	defer f.mu.Unlock()
	cp := make(map[string]string, len(f.m))
	for k, v := range f.m {
		cp[k] = v
	}
	return cp
}

func mapsEqual(a, b map[string]string) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if bv, ok := b[k]; !ok || bv != v {
			return false
		}
	}
	return true
}
