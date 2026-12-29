#!/usr/bin/env bash
set -euo pipefail

# Reproducible multi-seed sweep for raftbench.
# Usage: ./scripts/sweep.sh [num_seeds] [out_dir] [optional_policy_json]

SEEDS_COUNT="${1:-10}"
OUT_DIR="${2:-/tmp/rlraft-sweep}"
POLICY_JSON="${3:-}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT_DIR}/raftbench/raftbench"

if [ ! -x "$BIN" ]; then
  (cd "${ROOT_DIR}/raftbench" && go build -o raftbench .)
fi

mkdir -p "$OUT_DIR"
SEEDS=(42 99 123 200 77 88 911 1001 1337 2027)
SEEDS=("${SEEDS[@]:0:$SEEDS_COUNT}")

run_case() {
  local label="$1"
  local preset="$2"
  local nodes="$3"
  local adaptive="$4"
  local hb="$5"
  local el="$6"
  local lease="$7"
  local dur="$8"
  local kill="$9"
  local extra="${10:-}"
  local base_offset="${11:-0}"

  for seed in "${SEEDS[@]}"; do
    local out="${OUT_DIR}/${label}_s${seed}.json"
    local rb=$((8310 + base_offset))
    local pb=$((7410 + base_offset))
    local prb=$((9510 + base_offset))
    local ppb=$((7460 + base_offset))
    # shellcheck disable=SC2086
    timeout 45 "$BIN" run \
      --nodes "$nodes" --preset "$preset" \
      --adaptive="$adaptive" \
      --heartbeat "$hb" --election "$el" --lease "$lease" \
      --duration "$dur" --kill-leader-at "$kill" \
      --seed "$seed" \
      --real-base "$rb" --proxy-base "$pb" \
      --probe-real-base "$prb" --probe-proxy-base "$ppb" \
      --out "$out" $extra >/dev/null 2>&1 || true
  done
}

echo "Running ${SEEDS_COUNT}-seed sweep -> ${OUT_DIR}"
run_case "lan_adaptive"        "lan"       5 true  150ms  150ms  30ms  2s 2s "" 0
run_case "wan_static_100"      "wan"       5 false 100ms  300ms  100ms 3s 2s "" 0
run_case "wan_static_300"      "wan"       5 false 300ms  300ms  300ms 3s 2s "" 0
run_case "wan_static_1000"     "wan"       5 false 1000ms 1000ms 300ms 3s 2s "" 0
run_case "wan_adaptive"        "wan"       5 true  300ms  300ms  300ms 3s 2s "" 0
run_case "degraded_adaptive"   "degraded"  5 true  300ms  300ms  300ms 3s 2s "" 0
run_case "partition_adaptive"  "partition" 5 true  300ms  300ms  300ms 3s 2s "" 0
run_case "shift_adaptive"      "shift"     5 true  300ms  300ms  300ms 5s 4s "" 0
run_case "wan7_adaptive"       "wan"       7 true  300ms  300ms  300ms 3s 2s "" 0

if [ -n "$POLICY_JSON" ]; then
  run_case "wan_rl_policy"     "wan"       5 true  300ms  300ms  300ms 3s 2s "--policy ${POLICY_JSON}" 0
fi

python3 - "$OUT_DIR" <<'PY'
import glob, json, os, statistics, sys

out_dir = sys.argv[1]
labels = [
    ("lan_adaptive",       "LAN (adaptive, lease=30ms)"),
    ("wan_static_100",     "WAN (static 100/300ms, lease=100ms)"),
    ("wan_static_300",     "WAN (static 300/300ms, lease=300ms)"),
    ("wan_static_1000",    "WAN (static 1000/1000ms, lease=300ms)"),
    ("wan_adaptive",       "WAN (adaptive, lease=300ms)"),
    ("degraded_adaptive",  "Degraded 3% loss (adaptive)"),
    ("partition_adaptive", "Partition (adaptive)"),
    ("shift_adaptive",     "Shift LAN->WAN->LAN (adaptive)"),
    ("wan7_adaptive",      "WAN 7-node (adaptive)"),
    ("wan_rl_policy",      "WAN (legacy MAPPO -policy)"),
]

def fmt(vals):
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.0f}"
    return f"{statistics.mean(vals):.0f} ± {statistics.stdev(vals):.0f}"

print("| Scenario | Success | Safety (split-brain) | Election (ms) | Failover (ms)* | Split-vote terms | Max term | HB range (ms) |")
print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
for key, title in labels:
    files = sorted(glob.glob(os.path.join(out_dir, f"{key}_s*.json")))
    if not files:
        continue
    rows = [json.load(open(f)) for f in files]
    ok = [r for r in rows if r.get("success")]
    sb = sum(r.get("split_brain_terms", 0) for r in rows)
    elec = [r["election_ms"] for r in rows if r.get("election_ms", -1) >= 0]
    fo = [r["failover_ms"] for r in ok if r.get("failover_ms", -1) >= 0]
    sv = [r.get("split_votes_after_kill", 0) for r in rows]
    mt = [r.get("max_term", 0) for r in rows]
    min_hbs = [r["min_hb_ms"] for r in rows if r.get("reloads", 0) > 0]
    max_hbs = [r["max_hb_ms"] for r in rows if r.get("reloads", 0) > 0]
    hbr = f"{min(min_hbs)}–{max(max_hbs)}" if min_hbs else "static"
    print(f"| {title} | {len(ok)}/{len(rows)} | {sb} | {fmt(elec)} | {fmt(fo)} | {statistics.mean(sv):.2f} | {statistics.mean(mt):.1f} | {hbr} |")
PY
