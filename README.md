# RL-Raft (`raftbench`)

`raftbench` is a real-Raft consensus harness built on
[`hashicorp/raft`](https://github.com/hashicorp/raft) v1.8.0 over TCP, running
separate OS processes per node behind user-space WAN impairment proxies. It
evaluates how online RTT-driven timeout adaptation behaves against naive and
tuned static timeouts across LAN, WAN, high-loss, partitioned, and dynamically
shifting networks — without weakening Raft safety.

> **Why no LLM-prior / Python simulator on `main`?**
> Earlier `v0.1` explored LLM-prior MAPPO in a custom Python simulator
> (preserved on the `archive/python-mappo` tag). Putting external LLM API calls
> on a consensus election path breaks fault tolerance and latency constraints,
> and a simulator hides real TCP, PreVote, and leader-lease failure modes.
> `v1.0` uses real `hashicorp/raft` with a deterministic RTT-p95 controller.
> `rl.go` remains solely as an optional, zero-dependency `-policy` loader to
> benchmark exported `mappo_timeout_policy` JSON artifacts offline (see the
> empirical comparison below).

## What `hashicorp/raft` Actually Tunes

`hashicorp/raft` v1.8.0 names its timer knobs differently from some Raft
tutorials (verified directly against `config.go`, `raft.go`, and
`replication.go`):

- **`HeartbeatTimeout`** is the **follower election-trigger timeout**,
  randomized uniformly over `[HeartbeatTimeout, 2 × HeartbeatTimeout)`.
  Leaders actually transmit heartbeats every
  `randomTimeout(HeartbeatTimeout / 10)` (i.e. `[0.1×, 0.2×)` of `HeartbeatTimeout`).
- **`ElectionTimeout`** is the **candidate campaign timeout**, randomized over
  `[ElectionTimeout, 2 × ElectionTimeout)`.
- **`ValidateConfig` invariant:**
  `5 ms ≤ LeaderLeaseTimeout ≤ HeartbeatTimeout ≤ ElectionTimeout`.
- **`LeaderLeaseTimeout` is fixed at startup** — it is *not* exposed in
  `ReloadableConfig`. If a node starts with a 30 ms lease for LAN and the link
  later shifts to 150 ms RTT WAN, no adaptive change to `HeartbeatTimeout` or
  `ElectionTimeout` can keep a leader from stepping down.
- **`ReloadConfig` asymmetry:** `hashicorp/raft` only signals
  `followerNotifyCh` immediately when `HeartbeatTimeout` *decreases*; when it
  *increases*, followers finish their current timer before picking up the new
  value.
- **PreVote:** `preElectSelf()` enters `State() == Candidate` without
  incrementing `CurrentTerm()`; only `electSelf()` increments `CurrentTerm()`
  by 1. Post-kill split-vote metrics filter strictly to `term > leader_term_at_kill`
  so PreVote probes are not mislabeled as split votes.

## Controller Design

Each node runs a lightweight TCP echo responder on `-probe-bind` and pings all
peers concurrently (1.5 s timeout, every 150 ms) through the *same* impairment
proxies that carry Raft traffic. RTT samples fill a 64-entry sliding window;
losses fill a 64-entry sliding window once a peer has answered at least once
(preventing startup `EOF`s and permanently unreachable minority nodes from
biasing loss).

Every 250 ms the controller computes:

```text
hb_floor  = max(timeout-min, lease)
multiplier = 1 + instability * backoff

HeartbeatTimeout = clamp(rtt_p95 * hb-headroom * multiplier, hb_floor, timeout-max)
ElectionTimeout  = clamp(rtt_p95 * el-headroom * multiplier, HeartbeatTimeout, timeout-max)
```

Defaults (`hb-headroom=5.0`, `el-headroom=6.0`, `backoff=0.25`,
`timeout-min=150ms`, `timeout-max=4s`):

- At **LAN** (~4 ms RTT, `lease=30ms`): `HeartbeatTimeout = 150 ms` (leader
  sends every 15–30 ms), `ElectionTimeout = 150 ms`.
- At **WAN** (~140 ms RTT, `lease=300ms`): `HeartbeatTimeout = 700 ms` (leader
  sends every 70–140 ms, avoiding overlapping heartbeat storms),
  `ElectionTimeout = 840 ms`.
- At **degraded** (~300 ms RTT, `lease=300ms`): `HeartbeatTimeout = 1500 ms`,
  `ElectionTimeout = 1800 ms`.
- **`instability`** ignores initial bootstrap (`term <= 2`), increments on
  subsequent term advances (capped at `2.0`), holds across at least one
  election window (`lastEl`), then decays by `0.15` per calm tick.
- Updates smaller than 10% skip `ReloadConfig`.
- Optional **`-policy`** mode loads a `mappo_timeout_policy` JSON artifact,
  maps the greedy arm timeout directly to `HeartbeatTimeout` (and
  `ElectionTimeout = HeartbeatTimeout`), caches the sampled timeout per arm to
  prevent reload thrashing, and only sets `recent_split=1` after two
  post-bootstrap term advances within 4 s.

## Measured Results (10 Seeds per Scenario, Post-Fix)

WSL2 (Ubuntu 24.04), Go `1.27.3`, `hashicorp/raft` v1.8.0, 5 nodes (7 for the
7-node row), leader `SIGKILL`ed after at least 1 s post-election so bootstrap
`LogConfiguration` replicates before crash. Reproduce with:

```bash
./scripts/sweep.sh 10 /tmp/rlraft-sweep
```

| Scenario | Success | Safety (split-brain) | Election (ms) | Failover (ms)* | Split-vote terms | Max term | HB range (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| LAN (adaptive, `lease=30ms`) | 10/10 | 0 | 275 ± 46 | 305 ± 56 | 0.20 | 3.1 | 150–150 |
| WAN (static 100/300 ms, `lease=100ms`) | 8/10 | 0 | 425 ± 63 | 568 ± 339 | 2.70 | 7.8 | static |
| WAN (static 300/300 ms, `lease=300ms`) | 10/10 | 0 | 678 ± 87 | 1068 ± 313 | 0.70 | 3.4 | static |
| WAN (static 1000/1000 ms, `lease=300ms`) | 10/10 | 0 | 1837 ± 325 | 2341 ± 656 | 0.30 | 3.1 | static |
| WAN (adaptive, `lease=300ms`) | 10/10 | 0 | 681 ± 88 | 1997 ± 576 | 0.40 | 3.2 | 560–1141 |
| Degraded 3% loss (adaptive) | 10/10 | 0 | 930 ± 106 | 4681 ± 1796 | 0.70 | 3.6 | 979–2032 |
| Partition (adaptive) | 10/10 | 0 | 753 ± 122 | 2370 ± 1223 | 0.30 | 3.3 | 442–1281 |
| Shift LAN→WAN→LAN (adaptive) | 10/10 | 0 | 489 ± 104 | 1940 ± 351 | 0.50 | 3.2 | 300–1112 |
| WAN 7-node (adaptive) | 10/10 | 0 | 753 ± 86 | 1860 ± 439 | 0.60 | 3.2 | 498–1102 |
| WAN (legacy MAPPO `-policy`)† | 10/10 | 0 | 686 ± 110 | 3888 ± 717 | 0.10 | 3.0 | 326–2094 |

\* Mean ± SD across runs that elected a replacement leader within 10 s (excludes
the 2 failed `static 100/300 ms` runs).
† Evaluated locally using the archived 50-node simulator-trained
`llm_mappo_ep5000_n50.json` artifact (Go forward pass verified against Python
to `< 1e-9`).

### Honest Takeaways

- **Safety held everywhere:** `split_brain_terms == 0` across all 100 runs.
- **Naive tight defaults collapse:** `static 100/300 ms` failed to recover in
  2/10 WAN runs and averaged 2.70 split-vote terms (max term 7.8).
- **Hand-tuned static still wins stationary failover speed:** `static 300/300 ms`
  beat `adaptive` on stationary WAN failover (`1068 ms` vs `1997 ms`) because
  `adaptive` uses a conservative `5 × rtt_p95` headroom (`560–1141 ms`), trading
  failover speed for fewer split-vote terms (`0.40` vs `0.70`) and zero manual
  per-environment guessing.
- **Conservative defaults are slower:** `static 1000/1000 ms` recovered 10/10
  once the leader had 1 s to replicate bootstrap config, at `1837 ms` election /
  `2341 ms` failover (still slower than `adaptive` on WAN, and 6–8× slower than
  `adaptive` on LAN).
- **Dynamic regime shifts work without restarts:** in `shift` (`LAN → WAN → LAN`),
  `adaptive` scaled `HeartbeatTimeout` up to `1112 ms` under WAN, survived a
  mid-WAN `SIGKILL` (`10/10`), and scaled **10/10** surviving clusters back down
  to `300 ms` when the link healed.
- **Offline simulator-trained RL did not beat a simple control rule:** the
  legacy MAPPO actor produced the fewest split votes (`0.10`) but was nearly
  **2× slower** to fail over than RTT-p95 adaptive (`3888 ms` vs `1997 ms`) and
  **3.6× slower** than `static 300/300 ms`, because it jumps to the `very_long`
  arm (`1450–2100 ms`) whenever loss rises after a crash.

## Requirements

- Linux, or WSL2/Ubuntu on Windows
- Go ≥ 1.27 (matches `raftbench/go.mod`; CI uses `go-version-file: raftbench/go.mod`)
- No Docker, no root, no `tc`, no netns

## Quick Start

```bash
cd raftbench
go build -o raftbench .

# In-process 5-node cluster (applies 20 KV commands & verifies identical FSM state)
./raftbench demo --nodes 5 --duration 2s --commands 20

# Multi-process WAN experiment with SIGKILL failover
./raftbench run --nodes 5 --preset wan --duration 3s \
  --kill-leader-at 2s --adaptive=true \
  --heartbeat 300ms --election 300ms --lease 300ms \
  --seed 42 --out /tmp/wan.json

# Dynamic LAN -> WAN -> LAN shift with live proxy reconfiguration
./raftbench run --nodes 5 --preset shift --duration 5s \
  --kill-leader-at 4s --adaptive=true \
  --heartbeat 300ms --election 300ms --lease 300ms --seed 1
```

Presets: `lan` (1 ms, 0% loss), `wan` (40–80 ms, 15 ms jitter, 1% loss),
`degraded` (80–150 ms, 40 ms jitter, 3% loss), `partition` (`wan` + isolated
highest-ID minority node), `shift` (`lan` → `wan` → `lan` live via proxy
`-control-stdin`).

## CLI Summary

Global: `raftbench <demo|node|proxy|run> --help`

- **`demo`**: `-nodes`, `-base-port`, `-duration`, `-commands`, `-v`
- **`run`**: `-nodes`, `-preset`, `-duration`, `-kill-leader-at`, `-seed`,
  `-real-base`, `-proxy-base`, `-probe-real-base`, `-probe-proxy-base`, `-out`,
  `-v`, `-heartbeat` (default `300ms`), `-election` (default `300ms`),
  `-lease` (default `300ms`), `-adaptive` (default `true`), `-policy`
- **`node`**: `-id`, `-bind`, `-advertise`, `-servers`, `-bootstrap`,
  `-duration`, `-v`, `-heartbeat` (default `1s`), `-election` (default `1s`),
  `-lease` (default `300ms`), `-adaptive`, `-policy`, `-probe-bind`, `-probes`,
  `-hb-headroom` (default `5.0`), `-el-headroom` (default `6.0`),
  `-backoff` (default `0.25`), `-timeout-min` (default `150ms`),
  `-timeout-max` (default `4s`)
- **`proxy`**: `-listen`, `-target`, `-delay`, `-jitter`, `-loss`,
  `-partition`, `-control-stdin`, `-seed`

Note: `run` prints `SUMMARY { ... }` JSON (including `split_brain_terms`,
`candidates_after_kill`, `split_votes_after_kill`, `reloads`, `min_hb_ms`,
`max_hb_ms`, `final_hb_ms`, and `success`) and exits `0` when the summary is
written; callers should assert `"success": true` (as CI does).

## Known Limitations

- **Per-destination proxy model:** one proxy sits in front of each node's
  listener rather than per `(src, dst)` link pair, so impairment is applied per
  destination node and per TCP read chunk (not kernel `tc netem` packet loss).
  If one node were given much higher delay than all peers, its outbound probes
  would reflect peer delays rather than its own inbound delay.
- **Fixed `LeaderLeaseTimeout`:** upstream `hashicorp/raft` does not allow
  reloading `LeaderLeaseTimeout` at runtime, so `-lease` must still exceed the
  worst-case RTT expected during a run.
- **In-memory Raft log store:** this benchmarks election, lease, and failover
  behavior, not disk `fsync` durability.
- **Separate `State()` / `CurrentTerm()` reads:** `node` polls both every 2 ms
  rather than subscribing via `RegisterObserver`, so transient state/term lag is
  possible on fast transitions.

## Repository Layout

```text
raftbench/          Go module (hashicorp/raft v1.8.0 harness)
  main.go           CLI dispatch: demo | node | proxy | run
  demo.go           in-process cluster + FSM convergence check
  run.go            orchestrator: proxies, shift control, safety/failover metrics
  node.go           Raft process, concurrent RTT/loss probes, adaptive controller
  probe.go          TCP echo responder + sliding-window RTT/loss trackers
  proxy.go          TCP impairment proxy with atomic live profile swap
  rl.go             optional zero-dep mappo_timeout_policy loader (-policy)
  *_test.go         unit and -race tests
scripts/sweep.sh    reproducible multi-seed benchmark sweep
.github/workflows/  CI: fmt, vet, test -race, build, LAN & shift smoke runs
CHANGELOG.md        release history
LICENSE             MIT
```

## Developing

```bash
cd raftbench
gofmt -l .
go vet ./...
go mod verify
go test -race -count=1 ./...
go build -o raftbench .
```

## License

MIT. See [LICENSE](LICENSE).
