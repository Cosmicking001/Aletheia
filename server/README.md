# Aletheia private server edition

The full Aletheia as a password-protected web page on your own server (tested for Ubuntu 24.04 on an
Oracle Cloud Always Free machine). One command installs everything:

    curl -fsSL https://raw.githubusercontent.com/Cosmicking001/Aletheia/main/server/install.sh | sudo bash

It asks for two logins and (optionally) your astrometry.net key, then prints the address of your page
(https://<your-ip-with-dashes>.sslip.io). Updates: `sudo aletheia-update`.

What runs where:
- Voila serves `app.ipynb` (the Aletheia screen) on 127.0.0.1:8866 as the user `aletheia`.
- Caddy gives https (free certificate) and asks for a login before any page is shown.
- `python -m aletheia_server maintain` runs after installing and every Sunday night: the
  planetarynebulae.net copy, the sky library and the health check.
- Your data stays in /opt/aletheia/data (config, data, uploads, results, library, index).
  Nothing private is kept in this repository.
