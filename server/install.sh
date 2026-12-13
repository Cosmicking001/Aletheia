#!/usr/bin/env bash
# Aletheia private server: one-command installer (Session 31).
# For Ubuntu 22.04 / 24.04 (Oracle Always Free, Ampere A1 or AMD). Run on the server:
#   curl -fsSL https://raw.githubusercontent.com/Cosmicking001/Aletheia/main/server/install.sh | sudo bash
# It asks for two logins (and, if you like, your astrometry.net key), then sets up:
#   - the full Aletheia as a web page (Voila), running as the user "aletheia"
#   - https with a free certificate and a password page (Caddy) at https://<your-ip>.sslip.io
#   - the Oracle firewall openings for the web page (ports 80 and 443)
#   - the slow jobs (planetarynebulae.net copy, sky library, health check) now and every Sunday night
# Running it again is safe: it updates the code and keeps your data and logins (unless you choose new ones).
set -euo pipefail

REPO_TGZ="${ALETHEIA_REPO_TGZ:-https://codeload.github.com/Cosmicking001/Aletheia/tar.gz/refs/heads/main}"
ROOT=/opt/aletheia
APP=$ROOT/app
DATA=$ROOT/data
VENV=$ROOT/venv
PORT=8866
SKIP_SYSTEM="${ALETHEIA_SKIP_SYSTEM:-0}"   # 1 = do not touch apt, firewall or services (used for testing)
# Local mode: your own Windows PC (WSL Ubuntu) or any computer at home. No Caddy, no logins, no firewall:
# the page is only on this computer (http://localhost:8866); Tailscale can share it privately with one partner.
LOCAL="${ALETHEIA_LOCAL:-0}"
if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; then LOCAL=1; fi

say()  { printf '\n\033[1;33m== %s\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mPROBLEM: %s\033[0m\n' "$*"; exit 1; }
ask()  { local v; read -r -p "$1" v </dev/tty; printf '%s' "$v"; }
asks() { local v; read -r -s -p "$1" v </dev/tty; echo >/dev/tty; printf '%s' "$v"; }

[ "$(id -u)" = 0 ] || fail "please run it with sudo (the command starts with: curl ... | sudo bash)"

say "1/8 System packages (a few minutes the first time)"
if [ "$SKIP_SYSTEM" != 1 ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get install -y -q python3 python3-venv python3-dev build-essential curl ca-certificates gnupg
  if [ "$LOCAL" != 1 ]; then
    apt-get install -y -q debian-keyring debian-archive-keyring apt-transport-https \
       iptables-persistent netfilter-persistent
  fi
  if [ "$LOCAL" != 1 ] && ! command -v caddy >/dev/null; then
    if curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg \
       && curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list; then
      apt-get update -q || true
    else
      rm -f /etc/apt/sources.list.d/caddy-stable.list    # Ubuntu's own (older) Caddy works too
    fi
    apt-get install -y -q caddy
  fi
fi
if [ "$LOCAL" = 1 ]; then
  echo "local mode (this computer only): no web server, logins or firewall changes needed"
else
  command -v caddy >/dev/null || fail "Caddy (the https and password part) did not install"
fi

say "2/8 The aletheia user and folders"
id aletheia >/dev/null 2>&1 || useradd --system --home-dir $ROOT --shell /usr/sbin/nologin aletheia
mkdir -p $APP $DATA/{config,data,uploads,results,library,index}

say "3/8 Aletheia code (from GitHub)"
TMP=$(mktemp -d)
if [ -n "${ALETHEIA_LOCAL_SRC:-}" ]; then
  cp -r "$ALETHEIA_LOCAL_SRC"/. "$TMP/server/"
else
  curl -fsSL "$REPO_TGZ" | tar xz -C "$TMP" --strip-components=1 || fail "could not download the code from GitHub"
fi
[ -f "$TMP/server/aletheia_server.py" ] || fail "the download has no server/aletheia_server.py"
rm -rf $APP.new && mkdir -p $APP.new && cp -r "$TMP"/server/. $APP.new/
rm -rf $APP.old && { [ -d $APP ] && mv $APP $APP.old || true; } && mv $APP.new $APP
rm -rf "$TMP"
cp $APP/update.sh /usr/local/bin/aletheia-update && chmod 755 /usr/local/bin/aletheia-update

say "4/8 Python packages (5 to 15 minutes the first time: the plate-solving engine is built here)"
[ -x $VENV/bin/python ] || python3 -m venv $VENV
$VENV/bin/pip install -q --upgrade pip wheel
$VENV/bin/pip install -q -r $APP/requirements.txt
$VENV/bin/pip install -q astrometry || echo "(the local plate-solving engine could not be built: Aletheia will use nova.astrometry.net instead)"

say "4b/8 ASTAP, the offline plate solver (needs no position; about 900 MB once)"
if [ "$SKIP_SYSTEM" != 1 ]; then
  apt-get install -y -q astap-cli || echo "(ASTAP could not be installed from Ubuntu: Aletheia works without it)"
  if ! ls /opt/astap/d50_* >/dev/null 2>&1 && ! ls /opt/astap/d80_* >/dev/null 2>&1; then
    DB=$(mktemp -d)
    if curl -fL --retry 3 -o "$DB/d50.deb" "https://sourceforge.net/projects/astap-program/files/star_databases/d50_star_database.deb/download"; then
      dpkg -i "$DB/d50.deb" || echo "(the ASTAP star database did not install: Aletheia works without it)"
    else
      echo "(the ASTAP star database could not be downloaded: Aletheia works without it; run sudo aletheia-update later)"
    fi
    rm -f "$DB/d50.deb"
  fi
fi

say "5/8 Logins and your astrometry.net key"
CREDS=$ROOT/logins.caddy
if [ "$LOCAL" = 1 ]; then
  echo "local mode: no logins (only this computer, and devices you share it with through Tailscale)"
elif [ -n "${ALETHEIA_LOGINS:-}" ]; then      # non-interactive: name:password,name:password (testing)
  : > "$CREDS.new"
  IFS=',' read -ra PAIRS <<< "$ALETHEIA_LOGINS"
  for pr in "${PAIRS[@]}"; do
    printf '\t\t%s %s\n' "${pr%%:*}" "$(caddy hash-password --plaintext "${pr#*:}")" >> "$CREDS.new"
  done
  mv "$CREDS.new" "$CREDS"
elif [ -s "$CREDS" ] && [ "$(ask 'Keep the existing logins? [Y/n] ')" != "n" ]; then
  echo "keeping the existing logins"
else
  : > "$CREDS.new"
  for who in "first" "second"; do
    U=$(ask "Login name for the $who person (letters and numbers): ")
    [[ "$U" =~ ^[A-Za-z0-9_.-]+$ ]] || fail "login names may only use letters, numbers, dot, dash and underscore"
    while true; do
      P1=$(asks "Password for $U (at least 10 characters, not shown): ")
      P2=$(asks "Type it again: ")
      [ "$P1" = "$P2" ] && [ ${#P1} -ge 10 ] && break
      echo "they differ or are shorter than 10 characters: try again"
    done
    H=$(caddy hash-password --plaintext "$P1")
    printf '\t\t%s %s\n' "$U" "$H" >> "$CREDS.new"
  done
  mv "$CREDS.new" "$CREDS"
fi
ENV=$DATA/config/aletheia.env
if [ -n "${ALETHEIA_LOGINS:-}" ]; then
  [ -n "${ALETHEIA_KEY:-}" ] && printf 'ASTROMETRY_NET_API_KEY=%s\n' "$ALETHEIA_KEY" > "$ENV"
elif [ ! -s "$ENV" ] || [ "$(ask 'Replace the saved astrometry.net key? [y/N] ')" = "y" ]; then
  K=$(asks "Your astrometry.net API key (nova.astrometry.net > Dashboard > API; Enter to skip): ")
  if [ -n "$K" ]; then printf 'ASTROMETRY_NET_API_KEY=%s\n' "$K" > "$ENV"; fi
fi
[ -f "$ENV" ] && chmod 600 "$ENV"
chown -R aletheia:aletheia $ROOT
if [ -f "$CREDS" ]; then
  chown root:caddy "$CREDS" 2>/dev/null || chown root:root "$CREDS"
  chmod 640 "$CREDS"
fi

say "6/8 Checking that the Aletheia screen builds"
sudo -u aletheia env ALETHEIA_HOME=$DATA MPLBACKEND=Agg HOME=$ROOT PYTHONPATH=$APP \
  $VENV/bin/python -c "import aletheia_server" || fail "the code does not import (see the lines above)"

if [ "$SKIP_SYSTEM" = 1 ]; then say "test mode: stopping before services"; exit 0; fi

say "7/8 Web page, https and password"
cat > /etc/systemd/system/aletheia.service <<EOF
[Unit]
Description=Aletheia (Voila page)
After=network-online.target

[Service]
User=aletheia
WorkingDirectory=$APP
Environment=ALETHEIA_HOME=$DATA MPLBACKEND=Agg HOME=$ROOT PYTHONPATH=$APP PYTHONUNBUFFERED=1
ExecStart=$VENV/bin/voila $APP/app.ipynb --no-browser --port=$PORT --Voila.ip=127.0.0.1 --Voila.base_url=/
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
cat > /etc/systemd/system/aletheia-maintain.service <<EOF
[Unit]
Description=Aletheia slow jobs (list copy, sky library, health check)
After=network-online.target

[Service]
Type=oneshot
User=aletheia
WorkingDirectory=$APP
Environment=ALETHEIA_HOME=$DATA MPLBACKEND=Agg HOME=$ROOT PYTHONPATH=$APP PYTHONUNBUFFERED=1
ExecStart=$VENV/bin/python -m aletheia_server maintain
TimeoutStartSec=3h
EOF
cat > /etc/systemd/system/aletheia-maintain.timer <<EOF
[Unit]
Description=Aletheia slow jobs every Sunday night

[Timer]
OnCalendar=Sun 21:30 UTC
Persistent=true

[Install]
WantedBy=timers.target
EOF

if [ "$LOCAL" = 1 ]; then
  if [ "$(ps -p 1 -o comm= 2>/dev/null)" != "systemd" ]; then
    printf '[boot]\nsystemd=true\n' >> /etc/wsl.conf
    fail "Ubuntu was started without its service manager (systemd). It is now switched on. In Windows PowerShell type:  wsl --shutdown   then open Ubuntu again and run the same install command once more (it is quick the second time)."
  fi
  systemctl daemon-reload
  systemctl enable --now aletheia.service
  systemctl enable --now aletheia-maintain.timer
  systemctl start --no-block aletheia-maintain.service
  for i in $(seq 1 60); do curl -fsS -o /dev/null http://127.0.0.1:$PORT/ && break; sleep 2; done
  curl -fsS -o /dev/null http://127.0.0.1:$PORT/ || fail "the page did not start: run  sudo journalctl -u aletheia -n 50  and send Claude the lines"
  cat <<EOF

=====================================================================
  ALETHEIA IS INSTALLED ON THIS COMPUTER

  Open in your browser:  http://localhost:$PORT

  Keep this Ubuntu window open while you use Aletheia (Windows stops
  Ubuntu when its last window closes).

  Running now in the background, about 30 to 60 minutes: the
  planetarynebulae.net copy, the sky library and the health check.

  Later updates:  sudo aletheia-update
=====================================================================
EOF
  exit 0
fi
IP=$(curl -fsS --max-time 10 https://api.ipify.org || curl -fsS --max-time 10 https://ifconfig.me || true)
[[ "$IP" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "could not find this server's public IP address"
HOST="${ALETHEIA_HOST:-${IP//./-}.sslip.io}"
cat > /etc/caddy/Caddyfile <<EOF
# Aletheia: https with a free certificate, a password for every page, then the Voila page
$HOST {
	encode gzip
	basicauth {
		import $CREDS
	}
	reverse_proxy 127.0.0.1:$PORT
}
EOF
caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null || fail "the Caddy settings are not valid"

say "8/8 Oracle firewall (ports 80 and 443) and starting everything"
for p in 80 443; do
  iptables -C INPUT -p tcp --dport $p -m state --state NEW -j ACCEPT 2>/dev/null || \
    iptables -I INPUT 1 -p tcp --dport $p -m state --state NEW -j ACCEPT
done
netfilter-persistent save >/dev/null 2>&1 || true
systemctl daemon-reload
systemctl enable --now aletheia.service
systemctl enable --now aletheia-maintain.timer
systemctl restart caddy
systemctl start --no-block aletheia-maintain.service

for i in $(seq 1 60); do curl -fsS -o /dev/null http://127.0.0.1:$PORT/ && break; sleep 2; done
curl -fsS -o /dev/null http://127.0.0.1:$PORT/ || fail "the page did not start: run  sudo journalctl -u aletheia -n 50  and send Claude the lines"

cat <<EOF

=====================================================================
  ALETHEIA IS INSTALLED

  Open:  https://$HOST
  (the first visit can take a minute while the free certificate is made)

  Log in with one of the two names and passwords you just chose.

  Running now in the background, about 30 to 60 minutes: the
  planetarynebulae.net copy, the sky library and the health check.
  Aletheia works meanwhile; those checks simply get faster afterwards.

  If the page does not open: in the Oracle console, open your
  instance > Subnet > Default Security List > Add Ingress Rules:
  source 0.0.0.0/0, TCP, destination ports 80,443.

  Later updates (when Claude sends a new version):
      sudo aletheia-update
=====================================================================
EOF
