#!/usr/bin/env bash
# Connect/reconnect only. No controller restart, publisher or motion authorization.
set -euo pipefail
umask 077
kit="$(cd "$(dirname "$0")/.." && pwd)"
source "$kit/scripts/m1_transport.sh"
profile="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"
[[ -f "$profile" ]] || profile="$kit/configs/authorized_robot.json"
read_robot_profile "$profile"
verify_robot_key
if ! is_authorized_hotspot; then
    # The proven profile name can differ from the SSID. Prefer its pinned BSSID.
    activate_robot_wifi
    read_robot_profile "$profile"
fi
verify_robot_route
runtime="${XDG_RUNTIME_DIR:?}/smartcam-m1"
mkdir -p -m 700 "$runtime"
if [[ -z "${SSH_ASKPASS:-}" ]]; then
    existing="$(readlink -f "$runtime/ssh-askpass" 2>/dev/null || true)"
    if [[ "$existing" == "$runtime/"* && -x "$existing" && -O "$existing" ]]; then
        export SSH_ASKPASS="$existing" SSH_ASKPASS_REQUIRE=force
    elif [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
        export SSH_ASKPASS="$kit/scripts/m1_ssh_askpass.sh" SSH_ASKPASS_REQUIRE=force
    fi
fi
exec 9>"$runtime/connect.lock"
flock -n 9 || { echo 'A connection attempt is already running.' >&2; exit 1; }
control="$(readlink -f "$runtime/verified-control" || true)"
if [[ -z "$control" ]] || ! verify_robot_master "$control"; then
    # Never unlink an unknown socket; stage a new private master then swap the link.
    session="$(mktemp -d "$runtime/reconnect.XXXXXX")"
    control="$session/ssh"
    ssh -F /dev/null -B "$wifi" -fNM -S "$control" -o "HostKeyAlias=$key_alias" \
        -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 -o UpdateHostKeys=no \
        -o "UserKnownHostsFile=$HOME/.ssh/known_hosts" -o GlobalKnownHostsFile=/dev/null \
        -o NumberOfPasswordPrompts=1 -o ConnectTimeout=8 -o ControlPersist=8h \
        -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "pi@$robot"
    if ! verify_robot_master "$control"; then
        ssh -F /dev/null -S "$control" -O exit "pi@$robot" || true
        exit 1
    fi
    ln -s "$control" "$runtime/.verified-control.$$"
    mv -Tf "$runtime/.verified-control.$$" "$runtime/verified-control"
fi
out="$kit/../results/m1_operator_runs/connect-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir "$out"
timeout 15 ssh -F /dev/null -S "$control" -o BatchMode=yes -o ProxyCommand=false \
    "pi@$robot" bash -s < "$kit/scripts/audit_robot_host.sh" | tee "$out/host.txt"
timeout 15 ssh -F /dev/null -S "$control" -o BatchMode=yes -o ProxyCommand=false \
    "pi@$robot" docker exec -i MentorPi python3 - \
    < "$kit/scripts/snapshot_factory_dds.py" > "$out/factory-dds.json"
printf 'CONNECTED_DISARMED address=%s control=%s\nRead-only host evidence: %s\n' "$robot" "$control" "$out"
printf 'Next: Prepare Model and Sensors. A connection is not a sensor or motion acceptance.\n'
