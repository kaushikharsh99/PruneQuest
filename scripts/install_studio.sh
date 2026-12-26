#!/usr/bin/env bash
# Compatibility wrapper forwarding to scripts/install.sh.
set -euo pipefail

if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "$(dirname "${BASH_SOURCE[0]}")/install.sh" ]; then
    exec bash "$(dirname "${BASH_SOURCE[0]}")/install.sh" "$@"
fi
exec bash <(curl -fsSL https://raw.githubusercontent.com/kaushikharsh99/PruneQuest/main/scripts/install.sh) "$@"
