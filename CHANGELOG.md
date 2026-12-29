# Changelog

## 1.0.0 — real Raft harness

- Archived the v0.1 Python simulator, web UI, and LLM-prior MAPPO trainer to
  git tag `archive/python-mappo`, removing 52 committed `runs/` artifacts from
  `main`.
- Rebuilt on `hashicorp/raft` v1.8.0 over TCP with one OS process per node,
  per-destination impairment proxies (with atomic live `-control-stdin` profile
  swapping), and concurrent RTT/loss probing.
- Corrected controller semantics to match `hashicorp/raft` v1.8.0 source:
  `HeartbeatTimeout` is the follower election-trigger timeout (leaders send
  heartbeats every `HeartbeatTimeout / 10`), `ElectionTimeout` is the candidate
  timeout (`5ms <= lease <= hb <= el`), and `LeaderLeaseTimeout` is fixed at
  startup. Updated defaults to `hb-headroom=5.0`, `el-headroom=6.0`, held
  `instability` decay across an election window, and ignored bootstrap
  (`term <= 2`) term advances.
- Added `--preset shift` (live `LAN -> WAN -> LAN` regime switch without node
  restarts), `split_brain_terms` election-safety verification, structured
  `RELOAD` metrics (`min_hb_ms`/`max_hb_ms`/`final_hb_ms`), post-bootstrap
  1 s `SIGKILL` replication guard, PreVote-filtered `split_votes_after_kill`,
  receive-time `recvMs` timestamps, current-leader kill tracking, and key-for-key
  FSM convergence verification in `demo`.
- Fixed startup crash when `-policy` is unset, dead `instability`-backoff term
  ordering, proxy RNG data race, RL reload thrashing inside the same arm,
  startup probe false-loss bias, and `rl.go` dimension/bootstrap-split handling.
  Verified `rl.go` logits match Python on a 128-wide artifact to `< 1e-9`.
- Added 16 unit and `-race` tests, reproducible `scripts/sweep.sh`, fresh
  10-seed benchmark results (including fair `static 300/300`,
  `static 1000/1000`, `shift`, and legacy MAPPO negative result), and upgraded
  GitHub Actions CI to `actions/checkout@v7` and `actions/setup-go@v7` with
  `go test -race -count=1` and both LAN and shift smoke tests.

## 0.1.0 — initial research prototype (tag: `archive/python-mappo`)

- Discrete-event simulator, Python process demo, tabular Q-learning, LLM-prior
  MAPPO, and dashboard UI.
