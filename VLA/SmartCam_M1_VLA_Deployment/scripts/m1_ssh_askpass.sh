#!/usr/bin/env bash
set -euo pipefail
# OpenSSH consumes stdout directly. Never log or persist the entered secret.
exec zenity --password --title='Verified M1 SSH authentication' --text="${1:-SSH authentication required}"
