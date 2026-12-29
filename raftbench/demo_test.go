package main

import (
	"bytes"
	"io"
	"testing"

	"github.com/hashicorp/raft"
)

type memSink struct {
	bytes.Buffer
	canceled bool
	closed   bool
}

func (s *memSink) ID() string    { return "mem-snap" }
func (s *memSink) Cancel() error { s.canceled = true; return nil }
func (s *memSink) Close() error  { s.closed = true; return nil }

func TestKVFSMApplySnapshotRestore(t *testing.T) {
	fsm := &kvFSM{m: map[string]string{}}
	if res := fsm.Apply(&raft.Log{Data: []byte("alpha=1")}); res != "alpha" {
		t.Fatalf("Apply alpha = %v, want alpha", res)
	}
	if res := fsm.Apply(&raft.Log{Data: []byte("beta=two=2")}); res != "beta" {
		t.Fatalf("Apply beta = %v, want beta", res)
	}
	if err, ok := fsm.Apply(&raft.Log{Data: []byte("noequals")}).(error); !ok || err == nil {
		t.Fatalf("expected error on bad command, got %v", err)
	}

	snap, err := fsm.Snapshot()
	if err != nil {
		t.Fatalf("Snapshot: %v", err)
	}
	sink := &memSink{}
	if err := snap.Persist(sink); err != nil {
		t.Fatalf("Persist: %v", err)
	}
	snap.Release()
	if !sink.closed {
		t.Fatal("expected sink to be closed after Persist")
	}

	restored := &kvFSM{m: map[string]string{}}
	if err := restored.Restore(io.NopCloser(bytes.NewReader(sink.Bytes()))); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	if !mapsEqual(fsm.snapshotMap(), restored.snapshotMap()) {
		t.Fatalf("restored map %v != original %v", restored.snapshotMap(), fsm.snapshotMap())
	}

	if err := restored.Restore(io.NopCloser(bytes.NewReader([]byte("{invalid")))); err == nil {
		t.Fatal("expected Restore to fail on corrupt JSON")
	}
}
