# Deploying CycloViz to https://cycloviz.app (Hetzner CAX21 + Cloudflare DNS + Caddy)

This directory contains the complete, always-warm production stack for **CycloViz** (~$7.50/mo VPS + ~$14/yr domain, zero cold starts, automatic HTTPS, multi-worker WebSockets, zero server-side file uploads, and deterministic SigMF v1.2 export).

## 1. Accounts & Services Needed

1. **Domain Registrar & DNS:** [Cloudflare Registrar](https://dash.cloudflare.com/) — register `cycloviz.app` at wholesale cost (~$14/yr; `.app` enforces HTTPS via HSTS preload).
2. **Always-Warm Server:** [Hetzner Cloud](https://console.hetzner.cloud/) — create a **CAX21** instance (4 ARM64 vCPU, 8 GB RAM, 80 GB NVMe, 20 TB egress, ~$7.50/mo) in **Ashburn (`ash`)** or **Hillsboro (`hil`)** (US) or **Falkenstein (`fsn1`)** (EU), running **Ubuntu 24.04 LTS**, with your SSH key attached.
3. **Firewall (Hetzner Cloud Firewall):** Allow inbound TCP `22` (SSH), `80` (ACME HTTP-01), `443` (HTTPS/WSS), and UDP `443` (HTTP/3); block all other inbound ports.

## 2. DNS Configuration (Cloudflare)

In Cloudflare DNS for `cycloviz.app`, create:
- `A` record: `@` → `<your-hetzner-ipv4>` (start with **DNS only / grey cloud** while Caddy obtains its initial Let's Encrypt cert; you can leave it grey-clouded for direct low-latency WebSockets or enable proxy with SSL mode **Full (strict)**).
- `AAAA` record: `@` → `<your-hetzner-ipv6>` (same proxy setting).
- Optional `CNAME`: `www` → `cycloviz.app`.

## 3. Server Bootstrap (One-Time, ~2 min)

```bash
ssh root@<your-hetzner-ip>

# Install Docker Engine + Compose plugin
curl -fsSL https://get.docker.com | sh

# Clone CycloViz and configure domain
git clone https://github.com/<your-org>/cyclo-viz.git /opt/cycloviz
cd /opt/cycloviz
cp deploy/.env.example deploy/.env
# Verify DOMAIN=cycloviz.app in deploy/.env

# Build and start always-warm stack (auto-restarts on reboot)
docker compose -f deploy/docker-compose.yml up -d --build
```

## 4. Verify Production Deployment

```bash
curl -sS https://cycloviz.app/healthz
# Expected: {"status":"ok","device":"cpu","active_ws":0,"max_ws":24}

curl -sS https://cycloviz.app/api/errata | head -c 120
```

Open `https://cycloviz.app/` (and `/#primer`, `/#errata`, `/#data`), confirm WebSocket connects cleanly, test Live play, and test downloading a deterministic SigMF v1.2 bundle on `/#data`.

## 5. Updating Later (~20 seconds)

```bash
cd /opt/cycloviz
git pull --ff-only
docker compose -f deploy/docker-compose.yml up -d --build
```

## Optional: CUDA GPU Build

The same [Dockerfile](../Dockerfile) supports NVIDIA CUDA GPUs with one build arg:

```bash
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t cycloviz:cuda .
```
