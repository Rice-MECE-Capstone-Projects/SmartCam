#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
desktop="$(xdg-user-dir DESKTOP)"
applications="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
[[ -d "$desktop" ]] || { echo "Ubuntu desktop directory unavailable: $desktop" >&2; exit 1; }
mkdir -p "$applications"

install_entry() {
    local action=$1 title=$2 icon=$3 terminal=$4 path staged
    path="$desktop/smartcam-m1-$action.desktop"
    if [[ -e "$path" ]] && ! grep -q '^X-SmartCam-M1-Managed=true$' "$path"; then
        echo "A desktop entry with this name already exists: $path" >&2
        return 1
    fi
    staged="$(mktemp "$desktop/.smartcam-entry.XXXXXX.desktop")"
    cat > "$staged" <<EOF
[Desktop Entry]
Type=Application
Name=SmartCam M1 — $title
Exec="$kit/scripts/m1_desktop.sh" $action
Path=$kit
Icon=$icon
Terminal=$terminal
Categories=Science;
StartupNotify=false
X-SmartCam-M1-Managed=true
EOF
    if ! desktop-file-validate "$staged"; then rm -- "$staged"; return 1; fi
    chmod 755 "$staged"
    mv -T -- "$staged" "$path"
    install -m 644 "$path" "$applications/${path##*/}"
    gio set "$path" metadata::trusted true
    printf '%s\n' "$path"
}

install_entry preflight 'Preflight' utilities-terminal true
install_entry shadow 'Live Shadow' camera-web true
install_entry launcher 'Experiment Launcher' system-run true
install_entry stop 'Stop Experiment' process-stop false
install_entry results 'Results' folder false
