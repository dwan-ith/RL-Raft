# RL-Raft

RL-Raft is a Raft consensus system with an **online adaptive
election-timeout controller**. It uses
[`hashicorp/raft`](https://github.com/hashicorp/raft) — a Raft
implementation — over TCP, with separate OS processes per node, and tunes
how nodes time out and elect leaders under real network delay and packet loss.
It does not touch Raft safety: majority votes, one vote per term, and log
freshness are unchanged library code.


## Methodology

Default Raft timeouts are written with a datacenter in mind: a 100 ms
heartbeat and a 150–300 ms election timeout work fine when round-trip time is
microseconds. Point the same defaults at a WAN (80–150 ms RTT, 1–3% packet
loss) and the leader cannot get heartbeat acknowledgements back in time; it
steps down, an election starts, the new leader steps down for the same reason,
and the cluster flaps indefinitely. Small delays turn into election storms.

The other half of the problem is that the correct timeout depends on the
network you're actually on, which changes between environments and between
links inside one environment. A fixed "let's just set heartbeat to 1 second" is
too slow for a LAN (failover takes seconds) and still wrong for a lossy path
(RTT alone doesn't account for a retransmission taking 2 s).

RL-Raft therefore measures the network **at runtime** and adjusts the two
knobs hashicorp/raft exposes for it — `HeartbeatTimeout` and
`ElectionTimeout` — without restarting any node, with a safety bias toward
doing nothing when the numbers say nothing is needed.

> **Why no LLM-prior / Python simulator on `main`?**
> Earlier `v0.1` explored LLM-prior MAPPO in a custom Python simulator (preserved
> on the `archive/python-mappo` tag). Calling external LLM APIs on a Raft
> election path breaks fault tolerance and latency constraints, and a simulator
> hides real TCP/lease failure modes. `v1.0` pivots to real `hashicorp/raft`
> with a deterministic RTT-p95 adaptive controller; `rl.go` remains solely as an
> optional, zero-dependency `-policy` loader for evaluating exported
> `mappo_timeout_policy` JSON artifacts offline with no LLM calls.

## What it does

- **Real Raft**: real TCP transport, real separate OS processes, real
  state-machine replication — no simulator, no in-memory event queue.
- **Adaptive timeouts**: a per-node controller measures RTT to every peer on a
  dedicated echo service, then retunes `HeartbeatTimeout` and
  `ElectionTimeout` at runtime via hashicorp/raft's
  [`ReloadConfig`](https://pkg.go.dev/github.com/hashicorp/raft#Raft.ReloadConfig).
  No restarts, no lost RTT context, no config push from a control plane.
- **Network impairment**: a user-space TCP proxy (`raftbench proxy`)
  interposes on every path and injects configurable one-way delay, jitter, and
  loss, or drops everything for a partition. No root, `tc`, or netns required.
- **Crash testing**: kill the leader mid-run and measure time-to-leader,
  split votes, and term progression.
- **Observable**: every experiment writes a one-line-per-node JSON event
  stream (from `node`) and a JSON summary (from `run`).

## Requirements

- Linux, or WSL2/Ubuntu on Windows (the harness is developed on WSL2)
- Go ≥ 1.27 (matches `raftbench/go.mod`; CI reads `go-version-file: raftbench/go.mod`)
- No Docker, no root, no `tc`, no netns

WSL2 note: the proxy and the nodes are ordinary processes; they bind
127.0.0.1 ports and talk to each other through the proxies. If you have
`tc`/CAP_NET_ADMIN and prefer real kernel impairment, swap the proxy for
`tc qdisc ... netem` — everything else still works, since nodes just dial
whatever `-advertise` tells them to.

## Quick start

Build:

```bash
cd raftbench
go build -o raftbench .
```

Sanity check an in-process cluster (same process, loopback; fast, no proxies):

```bash
./raftbench demo --nodes 5 --duration 8s --commands 20
```

Run a full experiment as **separate OS processes**: 5-node WAN with the
adaptive controller on, kill the leader after 4 s, print a JSON summary:

```bash
./raftbench run --nodes 5 --preset wan --duration 5s \
  --kill-leader-at 4s --adaptive=true \
  --out ../runs/raftbench/wan/seed42.json --seed 42
```

Print just the summary of an in-flight experiment without `-out`; the tail of
stdout will contain `SUMMARY { ... }`.

Presets (see `run.go` for exact numbers):

| Preset | Node profile | Use it to |
| :--- | :--- | :--- |
| `lan` | ~1 ms delay, 0.5 ms jitter, 0% loss | verify fast elections and failover |
| `wan` | 40–80 ms delay + 15 ms jitter + 1% loss | demonstrate adaptive vs. tight static timeouts |
| `degraded` | 80–150 ms delay + 40 ms jitter + 3% loss | harsher WAN |
| `partition` | `wan` + one isolated minority node | verify majority-only elections, minority starves |

## What an experiment actually does

The `run` subcommand, step by step:

1. Generates a per-node impairment profile from `-seed`: a delay, jitter, and
   loss for each proxy (and an identical profile for the ping proxies).
2. Starts one proxy per node on `proxy-base+i` (default 7410), forwarding to
   the node's real transport port (`real-base+i`, default 8310). The proxy
   adds its configured delay per chunk, occasionally drops a chunk (which the
   candidate sees as a failed RPC, i.e. a connection reset / timeout), or
   drops everything for a partitioned node.
3. Starts one *identical* ping proxy per node on `probe-proxy-base+i`
   (default 7460) forwarding to the node's ping listener, so RTT measurements
   travel through exactly the same impairment as Raft traffic. Measuring on
   the un-impaired path would trivially lie to the controller.
4. Starts each node as a separate OS process, with ports
   `real-base..real-base+N-1` for Raft and `probe-real-base..` for ping.
   Node-0 bootstraps the cluster; the rest just wait as followers.
5. Polls every 5 ms until a node reaches `Leader`; that is `election_ms`.
6. If `-kill-leader-at` is set, sleeps until then, sends SIGKILL to the
   leader, and polls until a new node reaches `Leader`; that delta is
   `failover_ms`.
7. Continues observing for `-duration` and then prints `SUMMARY { ... }` with
   per-node final state, max term, candidate counts, and split votes.

`node` subcommand, standalone:

```bash
./raftbench node -id node-0 -bind 127.0.0.1:8310 -advertise 127.0.0.1:7410 \
  -servers "node-0=127.0.0.1:7410,node-1=127.0.0.1:7411,node-2=127.0.0.1:7412" \
  -probe-bind 127.0.0.1:9510 \
  -probes "node-0=127.0.0.1:7460,node-1=127.0.0.1:7461,node-2=127.0.0.1:7462" \
  -adaptive=true -bootstrap
```

The node binary logs JSON lines prefixed with `EVENT ` whenever its `State()`
or term changes — that is what the orchestrator's scanner consumes:

```json
EVENT {"t_ms":0,"node":"node-0","state":"Follower","term":1}
EVENT {"t_ms":241,"node":"node-0","state":"Candidate","term":2}
```

## CLI reference

Global: `raftbench <subcommand> --help` — no subcommand prints usage and exits
with code 2.

### `demo` — in-process sanity cluster

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `-nodes` | 5 | cluster size |
| `-base-port` | 7100 | first TCP port |
| `-duration` | 12s | observation window after leader election |
| `-commands` | 25 | client commands to apply through the leader |
| `-v` | false | print Raft internals |

### `run` — orchestrated multi-process experiment

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `-nodes` | 5 | cluster size |
| `-preset` | `wan` | `lan\|wan\|degraded\|partition` |
| `-duration` | 15s | observation window |
| `-kill-leader-at` | 0 (off) | SIGKILL the leader this long after start |
| `-seed` | 7 | random seed for per-node impairment profiles |
| `-real-base` | 8310 | first real transport port |
| `-proxy-base` | 7410 | first proxy port |
| `-probe-real-base` | 9510 | first real ping port |
| `-probe-proxy-base` | 7460 | first ping proxy port |
| `-out` | "" | write JSON summary here (stdout always has it too) |
| `-v` | false | print node/proxy logs to stderr |
| `-heartbeat` | 300ms | startup heartbeat timeout (overridden at runtime if `-adaptive`) |
| `-election` | 900ms | startup election timeout (overridden at runtime if `-adaptive`) |
| `-lease` | 300ms | leader lease; must be ≤ heartbeat at startup |
| `-adaptive` | true | enable the online controller |
| `-policy` | "" | optional path to a `mappo_timeout_policy` JSON actor artifact (requires `-adaptive=true`) |

### `node` — one standalone node

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `-id` | (required) | server ID, e.g. `node-0` |
| `-bind` | (required) | real transport listen address |
| `-advertise` | "" | address peers use; normally the proxy in front of this node |
| `-servers` | (required) | `id=addr` list, identical on every node |
| `-bootstrap` | false | bootstrap the cluster from this node (node-0 only) |
| `-duration` | 0 (until signal) | exit after this long |
| `-v` | false | print Raft internals |
| `-heartbeat` | 1s | heartbeat timeout (overrides library default) |
| `-election` | 3s | election timeout (overrides library default) |
| `-lease` | 300ms | leader lease (must be ≤ heartbeat at startup) |
| `-adaptive` | true | enable the controller |
| `-policy` | "" | optional path to a `mappo_timeout_policy` JSON actor artifact (requires `-adaptive=true`) |
| `-probe-bind` | derived (`bind+100`) | this node's ping listener |
| `-probes` | "" | `id=addr` ping list; required for adaptation |
| `-hb-headroom` | 2.5 | `heartbeat = rtt_p95 × hb-headroom` |
| `-el-headroom` | 6.0 | `election = rtt_p95 × el-headroom` |
| `-backoff` | 0.25 | timeout multiplier inflation per instability unit |
| `-timeout-min` | 150ms | floor for any adapted timeout |
| `-timeout-max` | 4s | ceiling for any adapted timeout |

### `proxy` — one impairment proxy

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `-listen` | (required) | listen address |
| `-target` | (required) | upstream address to forward to |
| `-delay` | 0 | base one-way delay per chunk |
| `-jitter` | 0 | uniform extra delay, ±jitter |
| `-loss` | 0 | probability of dropping an RPC (reset) |
| `-partition` | false | drop every connection (hard partition) |
| `-seed` | 1 | proxy RNG seed (the orchestrator uses `seed+i`) |

## How the controller works

Every node starts a tiny TCP echo service on its probe port (default
`probe-bind`). Each node pings every peer through the *same* proxy that
carries its Raft traffic, every 150 ms. The samples land in a 64-slot
sliding window; per window the node takes the **p95** RTT. p95 (not p50 or
mean) deliberately reacts to lossy stretches without being dominated by one
sporadic retransmission.

The controller then recomputes both timeouts and applies them in place:

```
election  = clamp(rtt_p95 * el-headroom * (1 + instability * backoff),
                  max(timeout-min, 3 * lease), timeout-max)
heartbeat = clamp(rtt_p95 * hb-headroom * (1 + instability * backoff),
                  max(lease, 50ms), min(timeout-max, el / 3))
```

The defaults (`hb-headroom` 2.5, `el-headroom` 6.0, `backoff` 0.25,
`timeout-min` 150 ms, `timeout-max` 4 s) mean, for example, that a 150 ms
RTT gives roughly a 400 ms heartbeat and a 900 ms election timeout while the
cluster is calm, inflating toward ~2 s / ~3.5 s when terms are advancing
rapidly, and shrinking back down once everything settles.

`instability` is a simple exponential-ish term-change counter: +0.5 and ×1.5
per term bump (capped at 2.0), decayed by 50% plus 0.2 per tick otherwise.
It exists to back the controller off hardest exactly when campaigns are
recurring — the storm case it is designed to prevent.

Changes smaller than 10% are skipped to avoid pointless `ReloadConfig` churn,
and everything flows through the library's reload path so the leader never
restarts and nodes keep the RTT context they already learned — no two-phase
commit of configurations between users and the Raft core.

## Leader lease

hashicorp/raft enforces that the leader keeps contacting a quorum within
`LeaderLeaseTimeout`, or it steps down spontaneously. This is the feature
that prevents split-brain from a network-ished partition, but it means a
leader can only lead if it can actually reach followers faster than the
lease. Two hard rules the library enforces, and that this harness obeys:

1. `LeaderLeaseTimeout ≤ HeartbeatTimeout` — else the node refuses to start.
2. If the leader loses contact for a full lease, it steps down.

Consequences:

- The lease must exceed your actual RTT, not your hoped-for datacenter RTT.
  The default is 300 ms, which covers a ~150 ms RTT WAN; for LAN experiments
  use `-lease 30ms`.
- Do not shrink the lease below the real RTT: the leader will elect itself
  and immediately step down (you will see `failed to contact quorum of
  nodes, stepping down` in the logs, and elections will never settle).
- The adaptive controller only rewrites `HeartbeatTimeout` and
  `ElectionTimeout` (the two fields `ReloadableConfig` permits) — the lease
  is fixed at process start, so set it once, conservatively; the controller
  then retunes heartbeat around it.

## Measured behavior on this machine

WSL2 (Ubuntu 24.04), Go 1.27, 5 nodes, leader SIGKILLed ~2 s in, `-duration`
4 s, 10 seeds per setting. These are ordinary runs on an ordinary laptop —
no dedicated network, no privileges — not a lab result:

| Preset | Success | Election (ms) | Failover (ms) | Candidates | Max term |
| :--- | :--- | :--- | :--- | :--- | :--- |
| LAN | 5/5 | 521 ± 75 | 643 ± 79 | 6 ± 0 | 3 ± 0 |
| WAN | 10/10 | 725 ± 89 | 851 ± 111 | 7.5 ± 0.5 | 3 ± 0 |
| Degraded (3% loss) | 10/10 | 940 ± 130 | 1941 ± 646 | 8.4 ± 1.4 | 3.2 ± 0.4 |
| Partition | 10/10 | 738 ± 109 | 1358 ± 592 | 7.2 ± 2.1 | 3.4 ± 0.7 |
| WAN 7 nodes | 3/3 | 695 ± 91 | 1502 ± 745 | 13.7 ± 3.2 | 3.7 ± 0.6 |
| Static WAN 100/300 ms | 8/10 | 409 ± 50* | 713 ± 194* | 31.3 ± 22.9 | 9.4 ± 4.7 |

\* Computed across the 8/10 runs that elected a replacement leader after kill
(two static runs never recovered within the 10 s timeout).

Note: `total_candidates` counts raw `State() == Candidate` transitions across
all nodes (including `hashicorp/raft` PreVote probes on the prior leader's
term), while `candidates_after_kill` and `split_votes_after_kill` in current
builds filter strictly to real elections on `term > leader_term_at_kill`.
The multi-seed table above was captured before the `instability`-backoff and
PreVote-metric fixes; CI runs the LAN smoke test on the current binary, and the
multi-seed table should be re-swept across ≥10 seeds for updated numbers.

Read this honestly:

- The adaptive controller is stable across every preset tested — it never
  produced an unelectable state in 30+ 5-node runs.
- Static 100/300 ms on this WAN both collapses outright (2/10 never recover)
  and storms (term 9 on average) when it does work.
- A WAN-tuned **static** configuration (e.g. heartbeat 300 ms / election
  900 ms) is roughly comparable to the adaptive controller on this workload;
  the value of adaptation here is not magic, it is that it gets you to a sane
  WAN configuration automatically and keeps it there when conditions change,
  instead of requiring an operator to guess per environment.
- WAN failovers and campaign counts are dominated by raft's own randomized
  timeout jitter, which is unseeded — identical `-seed` values still differ
  run-to-run. Treat single numbers with suspicion; use batches of seeds.
- Degraded and partition runs occasionally show a long-tailed failover driven
  by split votes, not by timeout misconfiguration.

## Repository layout

```text
raftbench/        Go module: the real Raft harness
  main.go         CLI dispatch: demo | node | proxy | run
  demo.go         in-process cluster, command application, snapshot/restore
  run.go          orchestrated experiment: proxies, nodes, metrics, JSON out
  node.go         one Raft node: flags, ping listener, adaptive controller
  probe.go        TCP echo service + sliding-window RTT/loss trackers
  proxy.go        user-space TCP impairment proxy (per-connection RNG)
  rl.go           optional zero-dep MAPPO actor JSON loader (-policy)
  *_test.go       unit & race tests for controller, probe, proxy, RL, metrics
.github/workflows/ CI: fmt, vet, test -race, build, smoke run
CHANGELOG.md      release history
LICENSE           MIT
```

## Developing

```bash
cd raftbench
go build -o raftbench .   # build
go vet ./...              # static analysis
gofmt -w .                # format
go test -race ./...       # unit & race-detector tests
```

CI (`.github/workflows/ci.yml`) matches `go-version-file: raftbench/go.mod`,
checks `gofmt`, runs `go vet` and `go test -race`, builds `raftbench`, and runs
a 45-second LAN kill-the-leader smoke case, failing unless the run ends in
`"success": true`.

Adding a preset is a matter of appending to the switch in `run.go` (delay,
jitter, loss, optional partition assignment); nothing else needs to change.

## Troubleshooting

- **`no leader elected within 10s` with `-preset wan -heartbeat 100ms`**:
  that is the control group — static 100/300 ms on ~150 ms RTT WAN cannot
  hold leadership. Re-run with the defaults (`-adaptive=true`) or
  `-heartbeat 300ms -election 900ms`.
- **`address already in use` on start**: ports 7410–7419 / 8310–8319 /
  9510 are taken by an earlier run. Kill leftovers or move the bases with
  `-real-base`, `-proxy-base`, `-probe-real-base`, `-probe-proxy-base`.
- **Leader elects then immediately steps down** (`failed to contact quorum
  of nodes, stepping down`): `-lease` is too small for the RTT; raise it
  (and heartbeat must stay ≥ lease).
- **Few/no events from nodes**: run with `-v` on `node` or `run`; `node` only
  logs state changes while the cluster is actually progressing.
- **`unknown subcommand`**: use one of `demo`, `node`, `proxy`, `run`.

## Limitations and scope

- Impairment is user-space, byte-stream oriented: it models WAN delay, jitter,
  and loss as dropped chunks (seen by peers as failed RPCs/timeouts), not
  kernel-level packet loss or ECN/ICMP behavior. For kernel-accurate
  impairment on real Linux, use `tc netem` and point nodes at each other
  directly.
- Log store is in-memory by default; this is an election/failover benchmark,
  not a durability or throughput benchmark. Persistence is *possible* with
  `raftboltdb` but is deliberately out of scope here.
- Pre-vote: hashicorp/raft's pre-vote must pass before a node campaigns,
  which is why isolated nodes cannot disrupt a healthy majority — verify with
  `-preset partition` and watch `node-4` never become `Candidate`.
- This is a benchmark harness and a control-plane demo. It is not a
  substitute for running etcd/Consul in production.

## Roadmap

- 9-node clusters and ≥10 seeds per preset as standard sweep targets
- A client workload driving real commands (throughput + commit latency under
  failover), and node rejoin + log resync behavior
- `tc netem` backend for kernel-level impairment, selected by flag
- Re-export of the proxy as a reusable listener for chaos testing foreign
  services (i.e. not just this harness's nodes)

## License

MIT. See [LICENSE](LICENSE).
