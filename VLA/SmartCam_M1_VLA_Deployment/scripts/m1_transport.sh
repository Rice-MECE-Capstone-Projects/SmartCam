#!/usr/bin/env bash
# Shared checks for the workstation launcher and the stationary observer.
read_robot_profile() {
    if [[ ! -f "$1" ]]; then
        printf 'Robot identity profile missing at %s. Create a local profile from configs/robot.example.json.\n' "$1" >&2
        return 1
    fi
    local fields
    mapfile -t fields < <(/usr/bin/python3 -B - "$1" <<'PY'
from ipaddress import IPv4Address
import json, math, re, sys

with open(sys.argv[1]) as file:
    profile = json.load(file)
patterns = dict(ssid=r"HW-[0-9A-F]{8}", wifi_interface=r"[a-z0-9]+", campus_interface=r"[a-z0-9]+",
                host_key_alias=r"[a-zA-Z0-9.-]+", host_key_ed25519=r"SHA256:[A-Za-z0-9+/]{43}",
                hostname=r"[A-Za-z0-9.-]+", ap_mac=r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}",
                board_serial_suffix=r"[0-9a-f]{8}")
for name, pattern in patterns.items():
    value = profile[name]
    if value is None and (name in ("ap_mac", "board_serial_suffix") or
                          (name == "hostname" and profile["ap_mac"] and profile["board_serial_suffix"])):
        print("-")
    elif isinstance(value, str) and re.fullmatch(pattern, value):
        print(value)
    else:
        sys.exit(f"Invalid robot profile field {name}")
address = IPv4Address(profile["address"])
if not address.is_private or address.is_loopback or address.is_unspecified or address.is_multicast:
    sys.exit("Expected a private IPv4 address on the robot hotspot")
angle = float(profile["lidar_forward_deg"])
if not math.isfinite(angle) or abs(angle) > 360:
    sys.exit("Invalid LiDAR forward bearing")
print(address)
print(angle)
PY
    )
    ((${#fields[@]} == 10)) || { echo 'Invalid authorized robot profile' >&2; return 1; }
    ssid=${fields[0]} wifi=${fields[1]} campus=${fields[2]} key_alias=${fields[3]}
    fingerprint=${fields[4]} robot_host=${fields[5]} ap_mac=${fields[6]} serial_suffix=${fields[7]}
    robot=${fields[8]} forward_default=${fields[9]}
    # The verified AP has used both NetworkManager shared mode and its factory subnet.
    # Discover only the gateway on this registered wireless AP, never on campus Ethernet.
    if is_authorized_hotspot; then
        local discovered
        discovered="$(/usr/bin/python3 -B - "$wifi" <<'PY'
import ipaddress, json, re, subprocess, sys
routes = json.loads(subprocess.check_output(["ip", "-j", "-4", "route", "show", "dev", sys.argv[1]]))
gateways = {r["gateway"] for r in routes if r.get("gateway")}
if not gateways:
    values = subprocess.check_output(["nmcli", "-g", "IP4.GATEWAY", "device", "show", sys.argv[1]], text=True)
    gateways = {v.strip() for v in values.splitlines() if v.strip() and v.strip() != "--"}
if not gateways:
    # never-default deliberately removes IP4.GATEWAY and the default route.
    # DHCP's original routers option still identifies the robot's current IP.
    options = subprocess.check_output(["nmcli", "-g", "DHCP4.OPTION", "device", "show", sys.argv[1]], text=True)
    for value in re.findall(r"(?:^|[|\n])\s*routers\s*=\s*([^|\n]+)", options):
        gateways.update(value.split())
if len(gateways) == 1:
    address = ipaddress.ip_address(gateways.pop())
    if address.is_private and not address.is_loopback:
        print(address)
PY
        )" || return 1
        [[ -z "$discovered" ]] || robot="$discovered"
    fi
}

activate_robot_wifi() {
    local connection
    connection="$(/usr/bin/python3 -B - "$ssid" "$ap_mac" <<'PY'
import os,subprocess,sys
ssid,mac=sys.argv[1:]
env=dict(os.environ,LC_ALL='C')
rows=subprocess.check_output(['nmcli','-t','-e','no','-f','UUID,TYPE','connection','show'],text=True,env=env)
matching=[];pinned=[]
for line in rows.splitlines():
    uuid,kind=line.split(':',1)
    if kind!='802-11-wireless':continue
    fields=subprocess.check_output(['nmcli','-t','-e','no','-g','802-11-wireless.ssid,802-11-wireless.bssid',
        'connection','show','uuid',uuid],text=True,env=env).splitlines()
    if fields and fields[0]==ssid:
        matching.append(uuid)
        if len(fields)>1 and fields[1].lower()==mac.lower():pinned.append(uuid)
choices=pinned or matching
if len(choices)!=1:sys.exit('A unique saved robot Wi-Fi profile matching the registered AP is required')
print(choices[0])
PY
    )" || return 1
    [[ "$(LC_ALL=C nmcli -g ipv4.never-default connection show uuid "$connection")" == yes &&
       "$(LC_ALL=C nmcli -g ipv6.never-default connection show uuid "$connection")" == yes ]] || {
        echo 'The saved robot Wi-Fi profile must prohibit both IPv4 and IPv6 default routes.' >&2; return 1;
    }
    local -a ap=()
    [[ "$ap_mac" == - ]] || ap=(ap "$ap_mac")
    nmcli --wait 40 connection up uuid "$connection" ifname "$wifi" "${ap[@]}"
}

is_authorized_hotspot() {
    LC_ALL=C nmcli -t -e no -f IN-USE,SSID,BSSID device wifi list ifname "$wifi" --rescan no |
        awk -F: -v ssid="$ssid" -v mac="$ap_mac" '
            $1 == "*" && $2 == ssid {
                bssid = tolower($3 ":" $4 ":" $5 ":" $6 ":" $7 ":" $8)
                if (mac == "-" || mac == bssid) seen=1
            }
            END { exit !seen }
        '
}

verify_robot_route() {
    is_authorized_hotspot || {
        echo "The authorized hotspot $ssid and its registered BSSID are required on $wifi." >&2; return 1;
    }
    /usr/bin/python3 -B - "$robot" "$wifi" "$campus" <<'PY'
import json, subprocess, sys

robot, wifi, campus = sys.argv[1:]
def route(address):
    return json.loads(subprocess.check_output(["ip", "-j", "-4", "route", "get", address]))[0]

m1 = route(robot)
if m1.get("dev") != wifi or m1.get("gateway") or not m1.get("prefsrc"):
    sys.exit("The configured robot address requires a direct wireless route")
if route("1.1.1.1").get("dev") != campus:
    sys.exit("The internet route must remain on campus Ethernet")
print(json.dumps(m1))
PY
}

verify_robot_key() {
    local known
    known="$(ssh-keygen -F "$key_alias" -f "$HOME/.ssh/known_hosts" | ssh-keygen -lf - |
        awk '/\(ED25519\)$/ {print $2}')" || return 1
    [[ "$known" == "$fingerprint" ]] || {
        echo 'The local ED25519 pin differs from the authorized robot profile.' >&2; return 1;
    }
}

verify_robot_master() {
    local socket=$1 identity
    local -a facts
    [[ -S "$socket" && -O "$socket" ]] || { echo 'A current owned SSH ControlMaster is required.' >&2; return 1; }
    verify_robot_key || return 1
    ssh -F /dev/null -S "$socket" -O check "pi@$robot" >&2 || return 1
    identity="$(timeout 8 ssh -F /dev/null -S "$socket" -o ControlMaster=no -o BatchMode=yes \
        -o ProxyCommand=false -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 \
        -o UpdateHostKeys=no "pi@$robot" \
        'hostname; docker inspect --format "{{.State.Status}} {{.HostConfig.NetworkMode}}" MentorPi; ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub | cut -d" " -f2; cat /sys/class/net/wlan0/address; awk '\''$1=="Serial" {print substr($3,length($3)-7)}'\'' /proc/cpuinfo')" || return 1
    mapfile -t facts <<< "$identity"
    if ((${#facts[@]} != 5)) || [[ ("$robot_host" != - && "${facts[0]}" != "$robot_host") || "${facts[1]}" != 'running host' ||
        "${facts[2]}" != "$fingerprint" || ("$ap_mac" != - && "${facts[3]}" != "$ap_mac") ||
        ("$serial_suffix" != - && "${facts[4]}" != "$serial_suffix") ]]; then
        printf 'Robot identity or MentorPi container mismatch. Observed AP MAC: %s. Board serial suffix: %s.\n' \
            "${facts[3]:-unavailable}" "${facts[4]:-unavailable}" >&2
        return 1
    fi
    printf 'identity_matches_authorized_profile=true\ncontainer=%s\nED25519=%s\nap_mac=%s\nboard_serial_suffix=%s\n' \
        "${facts[@]:1}"
}
