# Deploying CycloViz to https://cycloviz.com (Railway Pro + Cloudflare)

CycloViz ships ready for **Railway Pro** via the root [railway.json](../railway.json) and [Dockerfile](../Dockerfile): always-warm process (no cold starts), `/healthz`-gated zero-downtime deploys, RFC 6455 20-second WebSocket keepalive pings across Cloudflare, pinned PyTorch/OpenMP threading (`CYCLO_THREADS=4`, `OMP_NUM_THREADS=4` to prevent barrier contention on multi-socket hosts), disabled file uploads (`CYCLO_ALLOW_UPLOADS=0`), and SigMF v1.2 archive export.

---

## 1. Deploy on Railway Pro (~2 minutes)

1. Push this repository (`https://github.com/enzokro/cyclo-viz`) to GitHub.
2. In your **Railway Pro** workspace, click **New Project** (or **+ Create** inside an existing project) → **Deploy from GitHub repo** → select `cyclo-viz`.
3. Railway automatically reads [railway.json](../railway.json):
   - Builds [Dockerfile](../Dockerfile) (compact CPU PyTorch wheel, ~600 MB).
   - Injects `PORT` automatically and waits for `GET /healthz` (`200 OK`) before cutting traffic over.
   - Keeps **App Sleeping = Off** (default on always-on services; verify under **Settings → Deploy → Serverless / App Sleeping** that sleeping is **disabled** so WebSockets and initial loads are always warm).
   - Under **Settings → Deploy → Region**, select the region closest to your primary audience (e.g., **US East / Virginia** rather than US West if primarily East Coast / Europe) to keep WebSocket round-trip latency under ~20 ms.

### Optional Environment Overrides (Railway → Service → Variables)

All production defaults are already baked into [Dockerfile](../Dockerfile); override only if desired:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CYCLO_WORKERS` | `1` | Uvicorn worker processes (`1`–`2`) |
| `CYCLO_THREADS` | `4` | PyTorch ATen / OpenMP threads per worker (4 avoids barrier contention on 64-core nodes) |
| `CYCLO_MAX_WS` | `24` | Concurrent WebSocket cap per worker |
| `CYCLO_IDLE_TIMEOUT` | `900` | Seconds of user inactivity before pausing an idle WebSocket tab |
| `CYCLO_STATIC_MAX_AGE` | `0` | `0` uses `Cache-Control: no-cache` (ETag/304 validation so deploys are instant with zero stale ES modules) |
| `CYCLO_ALLOW_UPLOADS` | `0` | Disables `/api/recording` uploads in production |

---

## 2. Connect `cycloviz.com` on Cloudflare

1. In Railway, open the service → **Settings → Networking → Public Networking → + Custom Domain** and enter **`cycloviz.com`**.
   - If Railway offers **1-click Cloudflare Domain Connect**, authorize it to insert the `CNAME` and ownership `TXT` records automatically.
   - Otherwise, copy the `CNAME` target (`*.up.railway.app`) and verification `TXT` record into **Cloudflare → `cycloviz.com` → DNS → Records** (Cloudflare automatically flattens apex `@` `CNAME` records).
2. Check three Cloudflare settings for **`cycloviz.com`** to ensure clean TLS and long-lived WebSockets (`wss://cycloviz.com/ws`):
   - **SSL/TLS → Overview:** Set encryption mode to **Full** *(not `Flexible`; if `Full (strict)` triggers a `525` handshake error against Railway's edge certificate during custom-domain provisioning, keep **Full** until Railway's cert status shows green/active)*.
   - **Network → WebSockets:** Confirm **WebSockets** is toggled **On** (enabled by default).
   - **Optional `www` redirect:** Add `www.cycloviz.com` in Cloudflare DNS (`CNAME` `www` → `cycloviz.com`, Proxied) and a Cloudflare **Redirect Rule** forwarding `https://www.cycloviz.com/*` → `https://cycloviz.com/$1` (`301`).

---

## 3. Verify Production Deployment

```bash
curl -sS https://cycloviz.com/healthz
# Expected: {"status":"ok","device":"cpu","active_ws":0,"max_ws":24}

curl -sS https://cycloviz.com/api/errata | head -c 120
```

Open `https://cycloviz.com/` (along with `/#overview`, `/#errata`, and `/#data`), confirm `Live` streaming connects cleanly over `wss://cycloviz.com/ws`, and test downloading a SigMF v1.2 bundle on `/#data`.

---

## Alternative: Self-Hosted Docker Compose / CUDA GPU Host

- **CPU Linux VM:** Run `cp deploy/.env.example deploy/.env && docker compose -f deploy/docker-compose.yml up -d --build` (includes Caddy automatic HTTPS).
- **NVIDIA CUDA GPU host:** Build with `docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t cycloviz:cuda .` (`CYCLO_DEVICE=auto` selects CUDA automatically).
