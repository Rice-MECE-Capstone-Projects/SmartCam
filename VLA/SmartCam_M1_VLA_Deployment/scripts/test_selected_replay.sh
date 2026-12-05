#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
project="$(dirname "$kit")"
episode="${1:?Supply an archived Gazebo episode directory}"
output="${2:?Supply a new local evidence directory}"
shift 2
mkdir "$output"
session_dir=$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/m1-indoor-test.XXXXXX")
model="$("$kit/scripts/verify_checkpoint.sh" --path-only "$@")"
"$kit/scripts/launch_physical_shadow.sh" --serve-replay "$session_dir/shadow.sock" "$@" > "$output/server.log" 2>&1 &
server=$!
cleanup() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    unlink "$session_dir/shadow.sock" 2>/dev/null || true
    rmdir "$session_dir" 2>/dev/null || true
}
trap cleanup EXIT
for _ in $(seq 1 200); do
    if [[ -S "$session_dir/shadow.sock" ]]; then break; fi
    kill -0 "$server"
    sleep .1
done
test -S "$session_dir/shadow.sock"
/usr/bin/python3 -B "$kit/scripts/replay_verified_gazebo.py" --episode "$episode" \
  --socket "$session_dir/shadow.sock" --output "$output/replay" --seconds 60
cleanup
trap - EXIT
"$project/scripts/model-env" "$kit/scripts/verify_policy_parity.py" --checkpoint "$model" \
  --episode "$episode" --output "$output/parity.json" > "$output/parity.log" 2>&1
session_dir=$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/m1-indoor-live-check.XXXXXX")
"$kit/scripts/launch_physical_shadow.sh" --serve "$session_dir/shadow.sock" "$@" > "$output/live_server.log" 2>&1 &
server=$!
trap cleanup EXIT
for _ in $(seq 1 200); do
    if [[ -S "$session_dir/shadow.sock" ]]; then break; fi
    kill -0 "$server"
    sleep .1
done
test -S "$session_dir/shadow.sock"
/usr/bin/python3 -B - "$session_dir/shadow.sock" "$output/live_entry_rejection.json" <<'PY'
import json
from pathlib import Path
import socket
import sys


def send(body):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(3)
        client.connect(sys.argv[1])
        client.sendall(json.dumps(body).encode() + b"\n")
        with client.makefile("rb") as stream:
            return json.loads(stream.readline())


health = send({"operation": "health"})
assert health["input_scope"] == "physical_live"
assert health["allow_closed_loop"] is False and health["freshness_ns"] == 500_000_000
results = [send({"operation": "observe", "observation": {"input_scope": mode}})
           for mode in ("gazebo_replay", "physical_live")]
assert [row["reason"] for row in results] == ["input_scope_mismatch", "unverified_physical_clock_or_state"]
assert all(row["applied_action"] == [0.0, 0.0] and not row["executed"] for row in results)
Path(sys.argv[2]).write_text(json.dumps({"scope": "local live service, no physical observations",
                                        "status": "PASS", "rejections": results}, indent=2) + "\n")
PY
