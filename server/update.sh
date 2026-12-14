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
if ! command -v astap_cli >/dev/null; then apt-get install -y -q astap-cli || true; fi
if ! ls /opt/astap/d50_* >/dev/null 2>&1 && ! ls /opt/astap/d80_* >/dev/null 2>&1; then
  echo "downloading the ASTAP star database (about 900 MB, once)..."
  # Session 32: kept in a fixed place so a stopped download carries on from where it stopped next time;
  # a download that stalls (under 5 kB/s for a minute) is restarted from where it got to, up to 30 times.
  DB=/opt/aletheia/downloads; mkdir -p $DB
  URL="https://sourceforge.net/projects/astap-program/files/star_databases/d50_star_database.deb/download"
  for i in $(seq 1 30); do
    if curl -fL -C - --speed-limit 5000 --speed-time 60 -o "$DB/d50.deb" "$URL"; then
      if dpkg -i "$DB/d50.deb"; then rm -f "$DB/d50.deb"; fi
      break
    fi
    echo "(download paused or slow; carrying on from where it stopped, attempt $i of 30)"
    sleep 5
  done
fi
systemctl restart aletheia.service
echo "updated; the page restarts in a few seconds (the previous version is kept in $APP.old)"
