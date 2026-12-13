#!/usr/bin/env bash
# Aletheia private server: update to the newest code from GitHub (keeps data, logins and key).
#   sudo aletheia-update
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "please run: sudo aletheia-update"; exit 1; }
ROOT=/opt/aletheia; APP=$ROOT/app; VENV=$ROOT/venv
REPO_TGZ="${ALETHEIA_REPO_TGZ:-https://codeload.github.com/Cosmicking001/Aletheia/tar.gz/refs/heads/main}"
TMP=$(mktemp -d)
echo "downloading the newest Aletheia..."
curl -fsSL "$REPO_TGZ" | tar xz -C "$TMP" --strip-components=1
[ -f "$TMP/server/aletheia_server.py" ] || { echo "PROBLEM: the download has no server/aletheia_server.py"; exit 1; }
rm -rf $APP.new && mkdir -p $APP.new && cp -r "$TMP"/server/. $APP.new/ && rm -rf "$TMP"
$VENV/bin/pip install -q -r $APP.new/requirements.txt
if ! sudo -u aletheia env ALETHEIA_HOME=$ROOT/data MPLBACKEND=Agg HOME=$ROOT PYTHONPATH=$APP.new \
     $VENV/bin/python -c "import aletheia_server"; then
  echo "PROBLEM: the new version does not import; the old one keeps running"; rm -rf $APP.new; exit 1
fi
rm -rf $APP.old && mv $APP $APP.old && mv $APP.new $APP
chown -R aletheia:aletheia $APP
cp $APP/update.sh /usr/local/bin/aletheia-update && chmod 755 /usr/local/bin/aletheia-update
systemctl restart aletheia.service
echo "updated; the page restarts in a few seconds (the previous version is kept in $APP.old)"
