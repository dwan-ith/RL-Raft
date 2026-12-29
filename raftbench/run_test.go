package main

import "testing"

func TestComputeFailoverMetrics(t *testing.T) {
	// Clean failover with PreVote probes on the old leader's term (term=2).
	// Only node-4 advances to term=3, so candidates=1 and splitVotes=0.
	clean := []observedEvent{
		{raftEvent: raftEvent{Node: "node-0", State: "Leader", Term: 2}, recvMs: 160},
		{raftEvent: raftEvent{Node: "node-1", State: "Candidate", Term: 2}, recvMs: 1058},
		{raftEvent: raftEvent{Node: "node-3", State: "Candidate", Term: 2}, recvMs: 1063},
		{raftEvent: raftEvent{Node: "node-4", State: "Candidate", Term: 2}, recvMs: 1072},
		{raftEvent: raftEvent{Node: "node-4", State: "Candidate", Term: 3}, recvMs: 1080},
		{raftEvent: raftEvent{Node: "node-4", State: "Leader", Term: 3}, recvMs: 1084},
		{raftEvent: raftEvent{Node: "node-2", State: "Candidate", Term: 2}, recvMs: 1098},
	}
	m := computeFailoverMetrics(clean, 1000, 2, "node-0")
	if m.candidatesAfterKill != 1 || m.splitVotesAfterKill != 0 {
		t.Fatalf("clean failover = %+v, want candidates=1 splitVotes=0", m)
	}

	// Split vote in term 3 (two distinct candidates, no leader), resolved in term 4.
	split := []observedEvent{
		{raftEvent: raftEvent{Node: "node-1", State: "Candidate", Term: 3}, recvMs: 1200},
		{raftEvent: raftEvent{Node: "node-2", State: "Candidate", Term: 3}, recvMs: 1210},
		{raftEvent: raftEvent{Node: "node-3", State: "Candidate", Term: 4}, recvMs: 1500},
		{raftEvent: raftEvent{Node: "node-3", State: "Leader", Term: 4}, recvMs: 1560},
		// Event from killed node must be ignored.
		{raftEvent: raftEvent{Node: "node-0", State: "Candidate", Term: 5}, recvMs: 1600},
	}
	m = computeFailoverMetrics(split, 1000, 2, "node-0")
	if m.candidatesAfterKill != 3 || m.splitVotesAfterKill != 1 {
		t.Fatalf("split failover = %+v, want candidates=3 splitVotes=1", m)
	}

	// Single candidate in term 3 that fails and advances to term 4 counts as 1 failed term.
	stalled := []observedEvent{
		{raftEvent: raftEvent{Node: "node-1", State: "Candidate", Term: 3}, recvMs: 1200},
		{raftEvent: raftEvent{Node: "node-1", State: "Candidate", Term: 4}, recvMs: 1600},
		{raftEvent: raftEvent{Node: "node-1", State: "Leader", Term: 4}, recvMs: 1650},
	}
	m = computeFailoverMetrics(stalled, 1000, 2, "node-0")
	if m.candidatesAfterKill != 2 || m.splitVotesAfterKill != 1 {
		t.Fatalf("stalled failover = %+v, want candidates=2 splitVotes=1", m)
	}
}

func TestCountSplitBrainTerms(t *testing.T) {
	safe := []observedEvent{
		{raftEvent: raftEvent{Node: "node-0", State: "Leader", Term: 2}, recvMs: 100},
		{raftEvent: raftEvent{Node: "node-1", State: "Leader", Term: 3}, recvMs: 500},
		// Repeated Leader event for the same node in the same term is harmless.
		{raftEvent: raftEvent{Node: "node-1", State: "Leader", Term: 3}, recvMs: 600},
	}
	if got := countSplitBrainTerms(safe); got != 0 {
		t.Fatalf("safe split_brain_terms = %d, want 0", got)
	}

	unsafe := []observedEvent{
		{raftEvent: raftEvent{Node: "node-0", State: "Leader", Term: 2}, recvMs: 100},
		{raftEvent: raftEvent{Node: "node-1", State: "Leader", Term: 2}, recvMs: 150},
		{raftEvent: raftEvent{Node: "node-2", State: "Leader", Term: 3}, recvMs: 500},
	}
	if got := countSplitBrainTerms(unsafe); got != 1 {
		t.Fatalf("unsafe split_brain_terms = %d, want 1", got)
	}
}
