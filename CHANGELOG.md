# Changelog

## 1.0.0 — real Raft harness

- Archived the v0.1 Python simulator, web UI, and LLM-prior MAPPO trainer to
  git tag `archive/python-mappo`, removing committed `runs/` artifacts from
  `main`.
- Rebuilt the project as a real Raft system on `hashicorp/raft` over real TCP,
  with one OS process per node.
- Added a user-space TCP impairment proxy (delay/jitter/loss/partition) for
  WAN testing without `tc`/netns, with per-connection RNGs and TCP half-close.
- Added an online adaptive election-timeout controller (RTT-p95 probe-driven,
  reloadable at runtime via `ReloadConfig`, with instability backoff and lease
  bounds) plus optional zero-dependency `-policy` loading for exported
  `mappo_timeout_policy` JSON artifacts (no LLM API calls).
- Fixed startup crash when `-policy` is unset, dead `instability`-backoff term
  ordering, proxy RNG data race, cross-process event timestamp skew, PreVote
  split-vote miscounting, and `gofmt`/CI Go version alignment.
- Added unit and `-race` tests covering the timeout controller, RTT/loss
  trackers, concurrent proxy forwarding, RL policy validation, and failover
  metric calculation; wired `go test -race ./...` into GitHub Actions CI.

## 0.1.0 — initial research prototype (tag: `archive/python-mappo`)

- Discrete-event simulator, Python process demo, tabular Q-learning, LLM-prior
  MAPPO, and dashboard UI.
