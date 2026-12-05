#!/usr/bin/env bash
set -euo pipefail
umask 077
kit="$(cd "$(dirname "$0")/.." && pwd)"
project="$(dirname "$kit")"
results="$project/results/m1_operator_runs"
episode="$project/results/indoor_object_navigation_20261202/student_round2/living_room_65007_sofa"
launcher="SmartCam M1"
mkdir -p "$results"

notify() {
    if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
        zenity --info --title="$launcher" --text="$1" --width=470
    else
        printf '%s\n' "$1"
    fi
}

run_path() {
    printf '%s/%s-%s-%s\n' "$results" "$1" "$(date +%Y%m%d-%H%M%S)" "$$"
}

managed() {
    local unit=$1
    shift
    local -a display=()
    for name in DISPLAY XAUTHORITY WAYLAND_DISPLAY XDG_RUNTIME_DIR DBUS_SESSION_BUS_ADDRESS; do
        if [[ -v "$name" ]]; then display+=("--setenv=$name=${!name}"); fi
    done
    if [[ "$unit" == smartcam-m1-operator-record || "$unit" == smartcam-m1-operator-production ]]; then
        display+=(--property=KillMode=mixed --property=TimeoutStopSec=30s)
    fi
    systemd-run --user --unit="$unit" --collect --wait --pipe --property=TimeoutStopSec=25s \
        "${display[@]}" -- "$@"
}

record_sensors() {
    "$kit/scripts/connect_m1.sh"
    source "$kit/scripts/m1_transport.sh"
    profile="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"
    [[ -f "$profile" ]] || profile="$kit/configs/authorized_robot.json"
    read_robot_profile "$profile"
    verify_robot_route >/dev/null
    verify_robot_key
    local runtime="${XDG_RUNTIME_DIR:?}/smartcam-m1" control target
    mkdir -p -m 700 "$runtime"
    target="${1:-}"
    if [[ -z "$target" ]]; then
    target="$(zenity --list --radiolist --title="$launcher — Read-only recording" \
        --text='Select an English task. The recorder displays live sensor and VLA diagnostics with zero applied velocity.' \
        --column=Select --column=Target TRUE door FALSE chair --height=280 --width=520)"
    fi
    case "$target" in door|chair|table|sofa|'trash bin') ;; *) return 1 ;; esac
    if [[ -L "$runtime/verified-control" ]]; then
        control="$(readlink -f "$runtime/verified-control" || true)"
    else
        control=
    fi
    if [[ -z "$control" ]] || ! verify_robot_master "$control" >/dev/null 2>&1; then
        session="$(mktemp -d "$runtime/record-master.XXXXXX")"
        trap close_master EXIT
        control="$session/ssh"
        ssh -F /dev/null -B "$wifi" -fNM -S "$control" -o "HostKeyAlias=$key_alias" \
            -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 -o UpdateHostKeys=no \
            -o "UserKnownHostsFile=$HOME/.ssh/known_hosts" -o GlobalKnownHostsFile=/dev/null \
            -o NumberOfPasswordPrompts=1 -o ConnectTimeout=8 -o ControlPersist=10m "pi@$robot"
    fi
    local output
    output="$(run_path recording)"
    managed smartcam-m1-operator-record "$kit/scripts/start_readonly_recording.sh" \
        --ssh-control "$control" --target "$target" --output "$output"
    notify "Recording saved in Results. $output"
}

preflight() {
    local output
    output="$(run_path preflight)"
    mkdir "$output"
    (
        cd "$kit"
        scripts/verify_tomorrow_ready.sh "$output/ready"
    ) 2>&1 | tee "$output/preflight.log"
    printf '\nPreflight evidence: %s\n' "$output"
}

prepare_supervised_recording() {
    local experiment=$1 site=$2 output control recording
    output="$(run_path "$experiment-phone-sync")"
    local -a sync_args=(--site "$site" --directory "$output")
    local -a mode=()
    control="$(readlink -f "${XDG_RUNTIME_DIR:?}/smartcam-m1/verified-control")"
    if [[ -f "${control%/*}/config/smartcam-m1/robot.json" ]]; then
        local -x XDG_CONFIG_HOME="${control%/*}/config"
    fi
    if [[ "$experiment" == chair ]]; then
        mode+=(--supervised)
        sync_args+=(--interactive)
    fi
    "$kit/scripts/onsite_phone_sync.py" preflight "$experiment" "${sync_args[@]}" || return $?
    recording="$output/workstation"
    systemd-run --user --unit=smartcam-m1-operator-record --collect \
        --property=KillMode=mixed --property=TimeoutStopSec=30s \
        --property="StandardOutput=append:$output/recording.log" \
        --property="StandardError=append:$output/recording.log" \
        --setenv="XDG_CONFIG_HOME=${XDG_CONFIG_HOME:-$HOME/.config}" \
        --setenv="DISPLAY=${DISPLAY:-}" --setenv="XAUTHORITY=${XAUTHORITY:-}" -- \
        "$kit/scripts/start_readonly_recording.sh" --ssh-control "$control" \
        --seconds 600 --target chair --udp-only "${mode[@]}" --output "$recording"
    local deadline=$((SECONDS+70))
    until [[ -s "$recording/video_sync.jsonl" ]]; do
        if ((SECONDS >= deadline)) || ! systemctl --user is-active --quiet smartcam-m1-operator-record; then
            notify "工作站预录制未就绪。实车保持 DISARMED。请查看 $output/recording.log"
            return 1
        fi
        sleep 1
    done
    "$kit/scripts/onsite_phone_sync.py" ready "$experiment" "${sync_args[@]}" --recording "$recording" || return $?
    if [[ "$experiment" == chair ]]; then
        "$kit/scripts/onsite_phone_sync.py" authorize "$experiment" "${sync_args[@]}"
    fi
}

close_master() {
    if [[ -S "$session/ssh" ]]; then
        ssh -F /dev/null -S "$session/ssh" -O exit "pi@$robot" 2>/dev/null || true
    fi
    for ((attempt=0; attempt<10; attempt++)); do
        [[ -S "$session/ssh" ]] || break
        sleep .1
    done
    rmdir "$session" 2>/dev/null || true
}

shadow() {
    source "$kit/scripts/m1_transport.sh"
    profile="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"
    [[ -f "$profile" ]] || profile="$kit/configs/authorized_robot.json"
    read_robot_profile "$profile"
    verify_robot_key
    systemctl is-active --quiet rustdesk
    if [[ "$(ip -4 route get 1.1.1.1 | awk '{for (i=1; i<NF; i++) if ($i=="dev") print $(i+1); exit}')" != "$campus" ]]; then
        notify "Live Shadow requires campus Ethernet on $campus as the internet route."
        return 1
    fi
    if ! is_authorized_hotspot && ! LC_ALL=C nmcli -t -e no -f SSID device wifi list ifname "$wifi" --rescan no |
            grep -Fx "$ssid" >/dev/null; then
        notify "Live Shadow is waiting for the authorized hotspot $ssid. Power on the verified lab device."
        return 1
    fi
    zenity --question --title="$launcher — Stationary Shadow" --width=510 \
        --text="Confirm that the lab-approved M1 on $ssid is stationary and its motor power is independently inhibited. The experiment runs with zero physical output."
    local target output
    target="$(zenity --list --radiolist --title="$launcher — Language task" --column=Select --column=Target \
        TRUE chair FALSE table FALSE sofa FALSE 'trash bin' --height=280 --width=380)"
    case "$target" in chair|table|sofa|'trash bin') ;; *) return 1 ;; esac
    if ! is_authorized_hotspot; then
        activate_robot_wifi
    fi
    verify_robot_route >/dev/null
    session="$(mktemp -d "${XDG_RUNTIME_DIR:?}/smartcam-m1-desktop.XXXXXX")"
    trap close_master EXIT
    trap 'exit 130' HUP INT
    trap 'exit 143' TERM
    ssh -F /dev/null -B "$wifi" -fNM -S "$session/ssh" -o "HostKeyAlias=$key_alias" \
        -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 -o UpdateHostKeys=no \
        -o "UserKnownHostsFile=$HOME/.ssh/known_hosts" -o GlobalKnownHostsFile=/dev/null \
        -o NumberOfPasswordPrompts=1 -o ConnectTimeout=8 -o ControlPersist=10m \
        -o ServerAliveInterval=10 -o ServerAliveCountMax=2 "pi@$robot"
    verify_robot_master "$session/ssh"
    output="$(run_path live-shadow)"
    if managed smartcam-m1-operator-shadow "$kit/scripts/start_shadow.sh" --confirm-inhibited \
        --profile "$profile" --ssh-control "$session/ssh" --target "$target" --output "$output"; then
        notify "Stationary Shadow completed. Results: $output"
    else
        notify "Stationary Shadow stopped before acceptance. Review $output/launcher.log in Results."
        return 1
    fi
}

menu() {
    local choice
    choice="$(zenity --list --title="$launcher — Experiment Launcher · DISARMED" --width=650 --height=410 \
        --text='Choose a software experiment or open the procedures for supervised onsite testing.' \
        --column=Action 'Connect M1' 'Door Navigation' 'Chair Navigation' 'Deploy / Verify' 'Sensor Diagnostics' 'Motion Parameters' 'Live Monitoring' 'Prepare Production Experiment' 'Run Authorized Production Experiment' 'Restore Factory DDS (inhibited)' 'Prepare Model and Sensors' 'Prepare Experiment' 'Start Recording' 'Run Experiment (offline)' 'Stop Experiment' 'Start read-only live recording' 'Stationary Live Shadow' 'Recorded VLA monitor' 'Isolated Gazebo PID trial' \
        'Read-only motion ownership audit' 'Prepare synchronized onsite experiment' 'Preflight' 'Experiment procedures' 'Results')" || return 0
    case "$choice" in
        'Deploy / Verify')
            action="$(zenity --list --title='M1 Deployment' --column=Action 'Dry-run (no SSH)' 'Deploy source (no service start)' 'Verify installation' 'Start disarmed sensors' 'Rollback (motors inhibited)')" || return 0
            case "$action" in
                'Dry-run (no SSH)') "$kit/scripts/deploy_m1.sh" --dry-run ;;
                'Verify installation') "$kit/scripts/verify_m1_deployment.sh" --apply ;;
                'Start disarmed sensors')
                    zenity --question --title='Onsite motor inhibition' --text='Confirm independent motor inhibition before starting the disarmed onboard sensor/control service.' || return 0
                    /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" start-disarmed --apply --motors-inhibited ;;
                'Deploy source (no service start)') "$kit/scripts/deploy_m1.sh" --apply ;;
                *)
                    zenity --question --title='Onsite motor inhibition' --text='Confirm that M1 motor power is independently inhibited for code installation/rollback. No service will be automatically enabled or armed.' || return 0
                    "$kit/scripts/rollback_m1.sh" --apply --motors-inhibited ;;
            esac ;;
        'Sensor Diagnostics')
            mode="$(zenity --list --column=Source 'Recorded data (no SSH)' 'Live M1 read-only' 'Check M1 clock (read-only)' 'Synchronize M1 clock (motors inhibited)')" || return 0
            if [[ "$mode" == 'Live M1 read-only' ]]; then "$kit/scripts/diagnose_m1_sensors.sh" --apply
            elif [[ "$mode" == 'Check M1 clock (read-only)' ]]; then /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" clock-check --apply
            elif [[ "$mode" == 'Synchronize M1 clock (motors inhibited)' ]]; then
                zenity --question --title='Onsite stopped clock adjustment' --text='Confirm independent motor inhibition and the owned onboard service stopped. The workstation clock must be NTP synchronized. Original recorded timestamps remain unchanged.' || return 0
                /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" clock-sync --apply --motors-inhibited
            else
                directory="$(zenity --file-selection --directory --title='Choose recording directory' --filename="$results/")" || return 0
                /usr/bin/python3 -B "$kit/scripts/diagnose_sensor_gaps.py" "$directory" --output "$(run_path sensor-gaps)"
            fi ;;
        'Motion Parameters')
            config="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/runtime.yaml"
            mkdir -p "${config%/*}"
            [[ -f "$config" ]] || cp "$kit/m1_onboard/config/runtime.yaml" "$config"
            assignment="$(zenity --entry --title='Stopped-state motion parameters' --text='Enter FIELD=YAML_VALUE. Examples: pid.kp=[1.7,1.7,2.7] or experiment.duration_s=20. Limits cannot exceed the existing envelope.')" || return 0
            "$kit/scripts/configure_motion.sh" --config "$config" --set "$assignment" ;;
        'Prepare Production Experiment')
            config="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/runtime.yaml"
            mkdir -p "${config%/*}" "${XDG_RUNTIME_DIR:?}/smartcam-m1"
            [[ -f "$config" ]] || cp "$kit/m1_onboard/config/runtime.yaml" "$config"
            task="$(cat "$XDG_RUNTIME_DIR/smartcam-m1/selected-task" 2>/dev/null || echo door)"
            output="$(run_path prepared-$task)"
            "$kit/scripts/prepare_experiment.sh" --config "$config" --task "$task" --output "$output"
            printf '%s\n' "$output" > "$XDG_RUNTIME_DIR/smartcam-m1/prepared-production"
            notify "Prepared DISARMED: $output. Parameters/model hashes and an unapproved onsite acceptance template are saved." ;;
        'Live Monitoring')
            zenity --question --title='Stationary production monitoring' --text='Confirm independent motor inhibition. The launcher will stop its own onboard unit, apply this parameter snapshot, and start DISARMED sensors. No motion authorization is created.' || return 0
            systemctl --user stop smartcam-m1-operator-production.service 2>/dev/null || true
            prepared="$(cat "${XDG_RUNTIME_DIR:?}/smartcam-m1/prepared-production")"
            /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" stop --apply
            /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" configure --apply --motors-inhibited --config "$prepared/parameters.yaml"
            /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" start-disarmed --apply --motors-inhibited
            managed smartcam-m1-operator-production "$kit/scripts/run_production.sh" --config "$prepared/parameters.yaml" --output "$(run_path production-shadow)" --mode shadow ;;
        'Run Authorized Production Experiment')
            prepared="$(cat "${XDG_RUNTIME_DIR:?}/smartcam-m1/prepared-production")"
            accepted="$(zenity --file-selection --title='Select completed onsite acceptance JSON' --filename="$prepared/")" || return 0
            zenity --question --title='Per-run onsite authorization' --text='Confirm actual onsite acceptance, independent stop operator, phone recording and approval for exactly this task/configuration. Continuous range requires its own PASS record. This cannot be used for unattended motion.' || return 0
            systemctl --user stop smartcam-m1-operator-production.service 2>/dev/null || true
            /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" authorize --apply --motors-inhibited --prepared "$prepared" --acceptance "$accepted"
            managed smartcam-m1-operator-production "$kit/scripts/run_production.sh" --config "$prepared/parameters.yaml" --plan "$prepared/plan.json" --output "$prepared/run" --mode physical ;;
        'Connect M1') "$kit/scripts/connect_m1.sh" ;;
        'Door Navigation'|'Chair Navigation')
            systemctl --user stop smartcam-m1-operator-production.service smartcam-m1-operator-record.service 2>/dev/null || true
            mkdir -p "${XDG_RUNTIME_DIR:?}/smartcam-m1"
            if [[ "$choice" == 'Door Navigation' ]]; then task=door; else task=chair; fi
            printf '%s\n' "$task" > "$XDG_RUNTIME_DIR/smartcam-m1/selected-task"
            notify "Selected $task. Physical motion remains DISARMED." ;;
        'Restore Factory DDS (inhibited)')
            zenity --question --title='Onsite DDS recovery' --width=550 --text='Confirm independent motor power inhibition and isolation of every application motion source. This restarts only the two original controller processes with UDP-only DDS and current-boot parameters. It does not authorize movement.' || return 0
            "$kit/scripts/recover_m1_dds.sh" --confirm-motors-inhibited ;;
        'Prepare Model and Sensors')
            "$kit/scripts/connect_m1.sh"
            task="$(cat "${XDG_RUNTIME_DIR:?}/smartcam-m1/selected-task" 2>/dev/null || echo door)"
            /usr/bin/python3 -B "$kit/deployment/task_registry.py" "$task"
            notify 'Checkpoint hashes verified. Start Recording warms CUDA and qualifies sensor timestamps. Onsite watchdog/stop acceptance remains required.' ;;
        'Prepare Experiment')
            mkdir -p "${XDG_RUNTIME_DIR:?}/smartcam-m1"
            duration="$(zenity --scale --title='Offline experiment duration' --text='Seconds (physical continuous mode remains disabled)' --min-value=2 --max-value=20 --value=20 --step=1)" || return 0
            printf '%s\n' "$duration" > "$XDG_RUNTIME_DIR/smartcam-m1/duration"
            notify "Prepared $duration seconds. Start Recording for live read-only evidence or Run Experiment for offline continuous validation." ;;
        'Start Recording')
            task="$(cat "${XDG_RUNTIME_DIR:?}/smartcam-m1/selected-task" 2>/dev/null || echo door)"
            record_sensors "$task" ;;
        'Run Experiment (offline)')
            task="$(cat "${XDG_RUNTIME_DIR:?}/smartcam-m1/selected-task" 2>/dev/null || echo door)"
            duration="$(cat "$XDG_RUNTIME_DIR/smartcam-m1/duration" 2>/dev/null || echo 20)"
            output="$(run_path offline-$task)"
            managed smartcam-m1-operator-replay "$kit/scripts/run_offline_experiment.sh" "$task" "$output" "$duration"
            notify "OFFLINE results exported: $output" ;;
        'Stop Experiment') stop_experiment ;;
        'Start read-only live recording') record_sensors ;;
        'Stationary Live Shadow') shadow ;;
        'Recorded VLA monitor') managed smartcam-m1-operator-replay /usr/bin/python3 -B \
            "$kit/scripts/watch_telemetry.py" --mode 'Recorded Replay' --episode "$episode" --seconds 75 ;;
        'Isolated Gazebo PID trial') managed smartcam-m1-operator-gazebo \
            "$kit/scripts/run_low_level_gazebo.sh" "$(run_path gazebo-pid)" --quick ;;
        'Read-only motion ownership audit')
            local output
            output="$(run_path ownership)"
            mkdir "$output"
            if "$kit/scripts/audit_motion_ownership.sh" > "$output/motion-ownership.json" 2> "$output/transport.log"; then
                notify "ROS graph saved. Motion authority remains DISARMED. $output"
            else
                notify "Could not complete the ROS graph audit. Review $output/transport.log in Results."
                return 1
            fi ;;
        'Prepare synchronized onsite experiment')
            local experiment site
            experiment="$(zenity --list --radiolist --title="$launcher" --column=Select --column=Experiment \
                --column=Code TRUE '基础 PID 实体运动' pid FALSE 'Chair Navigation' chair --print-column=3)" || return 0
            if [[ "$experiment" == chair ]]; then
                site="$results"
            else
                site="$(zenity --file-selection --directory --title='选择现场验收记录目录' --filename="$results/")" || return 0
            fi
            prepare_supervised_recording "$experiment" "$site" ;;
        'Preflight') preflight ;;
        'Experiment procedures') xdg-open "$kit/M1_FINAL_EXPERIMENT_RUNBOOK.md" ;;
        'Results') xdg-open "$results" ;;
    esac
}

stop_experiment() {
    local unit
    for unit in production record shadow replay gazebo; do
        if systemctl --user is-active --quiet "smartcam-m1-operator-$unit.service"; then
            systemctl --user stop "smartcam-m1-operator-$unit.service"
        fi
    done
    notify 'SmartCam desktop experiments stopped. Use the independent hardware E-stop for physical safety.'
}

case "${1:-}" in
    preflight) preflight ;;
    shadow) shadow ;;
    launcher) menu ;;
    connect) "$kit/scripts/connect_m1.sh" ;;
    stop) stop_experiment ;;
    results) xdg-open "$results" ;;
    prepare-supervised)
        [[ $# -eq 3 && ("$2" == pid || "$2" == chair) ]] || { printf 'Usage: %s prepare-supervised {pid|chair} SITE\n' "$0" >&2; exit 2; }
        prepare_supervised_recording "$2" "$3" ;;
    *) printf 'Usage: %s {preflight|shadow|launcher|stop|results|prepare-supervised}\n' "$0" >&2; exit 2 ;;
esac
