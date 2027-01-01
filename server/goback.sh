#!/usr/bin/env bash
# Aletheia: change places with the version that ran before the last update (your data is not touched).
# Running it again returns to the newer one.   sudo aletheia-goback
set -euo pipefail
ROOT=${ALETHEIA_ROOT:-/opt/aletheia}; APP=$ROOT/app
[ -f "$APP.old/aletheia_server.py" ] || { echo "PROBLEM: no earlier version is kept yet; nothing was changed"; exit 1; }
rm -rf "$APP.swap"
mv "$APP" "$APP.swap"; mv "$APP.old" "$APP"; mv "$APP.swap" "$APP.old"
[ -n "${ALETHEIA_NO_RESTART:-}" ] || systemctl restart aletheia.service
echo "done: the other version is running. Run this again to change back."
