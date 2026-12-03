# Always-on backend options (phone / PC / Render)

Your backend is currently a Python/Gradio app on Render. Render's free plan
sleeps after inactivity, which is why the first open is slow. This guide explains
the realistic options and gives copy-paste commands for each.

> **Why this matters more now:** the live Render service returns
> `400 FAILED_PRECONDITION: User location is not supported for the API use`.
> The diagnostic shows the server egresses from **Singapore, SG** (Render's
> Singapore region). Singapore is on Google's published list, yet Google rejects
> this data-center address, so the app can only return labelled notes extracts
> until the backend calls Gemini from somewhere else. A phone in India calls
> Gemini from the phone's own network, so the phone option below fixes both the
> cold start and the location rejection. The tunnel only handles incoming
> traffic; it does not change the phone's Gemini egress location.

## Important reality check

**USB debugging over Wi‑Fi does not make your phone a public server.** ADB is a
developer tool for controlling a phone from a computer. It can forward a port to
your computer, but a public website such as Netlify cannot connect to that port.

Three things are different:

| Method | Who can open it | Always on? | Good for |
|---|---|---|---|
| ADB reverse over Wi‑Fi | Only your phone, at `http://localhost:7860` | Only while your PC runs the server | Fast testing on your own phone |
| Backend on the phone (Termux) + tunnel | Anyone with the tunnel URL | Only while the phone is awake/charging and Termux is kept alive | Your requested “phone always running” setup |
| Backend on a PC/mini-PC + tunnel | Anyone with the tunnel URL | Only while that computer is on | Most reliable self-hosted option |
| Render paid plan | Anyone | Yes, Render manages it | Simplest true always-on public backend |

If you want **other people** to open the Netlify page and get a fast backend,
you need either a paid/hosted server or a public tunnel from a device that stays
powered on.

---

## Option 1 — Phone opens a local PC backend over ADB Wi‑Fi (fast, private)

Use this when the app runs on your computer and you just want your phone to open
it without waiting for Render.

### One-time setup

1. Connect the phone to the PC with a USB cable.
2. On the phone: **Settings → Developer options → USB debugging = ON**.
3. Run on the PC:

   ```powershell
   adb devices
   adb tcpip 5555
   ```

4. Unplug the cable. Find the phone's Wi‑Fi IP (**Settings → About phone →
   Wi‑Fi IP address**), for example `192.168.1.25`.
5. Connect over Wi‑Fi:

   ```powershell
   adb connect 192.168.1.25:5555
   adb devices
   ```

### Start the local backend on the PC

```powershell
$env:GEMINI_API_KEY = "your-real-key"
$env:PORT = "7860"
python app.py
```

### Forward the port to the phone

In a second PowerShell window:

```powershell
adb reverse tcp:7860 tcp:7860
```

Now open **`http://localhost:7860`** in the phone's browser. It will get the PC's
backend through ADB. There is no Render cold start.

To use this as the Netlify frontend's backend, you would need a public tunnel;
see Option 3.

---

## Option 2 — Run the backend on the phone itself (Termux)

This is possible, but Android will aggressively kill background processes. It is
not as reliable as a server. Keep the phone charging, disable battery
optimisation for Termux, and use a wake lock.

### Install Termux

Install Termux from F-Droid (the Play Store version is outdated). Then, inside
Termux:

```bash
pkg update -y
pkg upgrade -y
pkg install -y python git clang make libffi openssl
termux-wake-lock
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### Get the app and dependencies

```bash
cd ~
git clone https://github.com/Hardik-Pareek/Data-Mining-Chatbot.git
cd Data-Mining-Chatbot
pip install -r requirements.txt
```

If a package needs a compiler, `clang` and `make` above cover most cases. Some
wheels may not exist for ARM64; in that case a PC or paid Render plan is the
practical choice.

### Start the server on the phone

```bash
export GEMINI_API_KEY="your-real-key"
export PORT=7860
python app.py
```

Open `http://127.0.0.1:7860` in the phone browser to test it.

### Keep it running

- Run `termux-wake-lock` so Android does not sleep the CPU.
- Android Settings → Battery → Battery optimisation → **Don't optimise Termux**.
- Termux notification → **Wake lock** and **Foreground service** if available.
- For automatic start after a reboot, install **Termux:Boot**, then:

  ```bash
  mkdir -p ~/.termux/boot
  echo "export GEMINI_API_KEY='your-real-key'" > ~/.chatbot-env
  chmod 600 ~/.chatbot-env
  cp scripts/termux-boot-start.sh ~/.termux/boot/chatbot.sh
  chmod +x ~/.termux/boot/chatbot.sh
  echo 'export REPO_DIR="$HOME/Data-Mining-Chatbot"' >> ~/.bashrc
  ```

  The boot script waits for the network, takes a wake lock, starts the backend,
  and optionally starts `cloudflared` if it is installed. Logs are written to
  `~/chatbot-backend.log`, `~/chatbot-tunnel.log`, and `~/chatbot-boot.log`.
  Set `START_TUNNEL=false` in `~/.chatbot-env` if you only need local access.


### Make it public

A phone on Wi‑Fi is not reachable from the internet. Use a tunnel (Option 3)
and put the tunnel URL in `netlify/index.html`.

---

## Option 3 — Expose any local backend publicly with Cloudflare Tunnel

This works for a backend on a PC or on a phone in Termux. You get a stable URL
such as `https://chat.yourdomain.com` (or a random `trycloudflare.com` URL for
testing). Netlify can embed that URL.

### On a PC (Windows PowerShell)

1. Download `cloudflared.exe` from Cloudflare.
2. Start the chatbot backend on port `7860`.
3. In another terminal:

   ```powershell
   .\cloudflared.exe tunnel --url http://localhost:7860
   ```

4. Copy the printed `https://...trycloudflare.com` URL.
5. In `netlify/index.html`, replace `CHATBOT_URL` with that URL and redeploy
   Netlify.

The free random URL changes when the tunnel restarts. For a permanent URL, log
in to Cloudflare Zero Trust and create a named tunnel.

### On the phone (Termux)

```bash
pkg install -y cloudflared
cloudflared tunnel --url http://localhost:7860
```

Then update `netlify/index.html` with the printed URL.

---

## Option 4 — Keep Render, but make it always on

This is the simplest reliable public setup:

- Upgrade the Render service from **Free** to a paid plan. Render keeps paid
  web services running; no cold start.
- Do not use artificial uptime pings on the free plan; that bypasses the free
  tier policy.

Then leave `CHATBOT_URL` as:

```js
const CHATBOT_URL = "https://data-mining-chatbot-2puz.onrender.com";
```

---

## Recommended path

For your stated goal (“phone always running, no load time when someone else
opens it”):

1. Use **Option 2** only if the phone will stay plugged in, unlocked enough for
   Termux to run, and on stable Wi‑Fi.
2. Add **Option 3** so other people can reach it through a public URL.
3. Change `CHATBOT_URL` in `netlify/index.html` to that tunnel URL.
4. If the phone cannot stay reliable, use **Option 4** or a small always-on PC
   with Option 3.

The repository contains helper scripts:

- `scripts/start-phone-backend.sh` — starts the app inside Termux with a wake lock.
- `scripts/adb-reverse.ps1` — sets up ADB Wi‑Fi and forwards port 7860 to the phone.
- `scripts/termux-boot-start.sh` — hook for Termux:Boot to start the server and tunnel automatically.
