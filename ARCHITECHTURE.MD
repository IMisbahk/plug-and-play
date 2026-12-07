# Plug-and-Play (`pnp`) — Technical Architecture

## 1. Executive Summary

**Plug-and-Play (`pnp`)** is a single static Go binary (`CGO_ENABLED=0`) that combines five tightly integrated subsystems:
1. **Hardware-Aware Quantization & Flag Solver:** Probes CUDA, Metal, ROCm/Vulkan, Host RAM, and disk, enforces a strict `>= IQ4_XS` intelligence floor, models exact `q8_0` KV-cache + MoE N-gram table memory budgets, and generates optimal `llama.cpp` v1.1+ flags.
2. **Self-Updating Two-Tier Model Catalog & Resumable Downloader:** Auto-syncs `catalog.json` from GitHub via HTTP `ETag` (`If-None-Match`, 2.5s timeout, embedded offline fallback), supports arbitrary Hugging Face GGUF repos (`--hf owner/repo`), and downloads sharded weights concurrently via HTTP Range with `.part` resume and SHA-256 verification against HF LFS `oid`.
3. **Router-Mode Inference & Deployment Engine:** Manages `llama-server` (`--models-preset presets.ini`) with both co-resident dedicated embeddings and optional same-model embeddings, pre-flight DNS verification, Caddy Auto-HTTPS (`flush_interval -1`), Open WebUI, and `systemd`/`launchd` services.
4. **Zero-Buffering Multi-Tenant Telemetry Proxy:** Sits on loopback (`127.0.0.1:8081`) with pure-Go SQLite (`modernc.org/sqlite`) API keys, O(1) lock-free SHA-256 auth, dual RPM/TPM token buckets, least-inflight horizontal upstream pooling, and a zero-copy SSE interceptor feeding windowed **p50 / p95 / p99** HDR Histograms.
5. **Cohesive Charm v2 CLI & TUI Control Plane:** 30+ Cobra commands, bare `pnp` Command Palette, split-pane Model Explorer & Solver X-Ray, full-screen streaming `pnp chat` with collapsible `<think>` reasoning, animated `doctor`/`bench`/`tune` views, and a 5-tab `pnp top` live telemetry cockpit.

---

## 2. System Topology & Data Flow

```text
                        ┌─────────────────────────────────────────┐
                        │           Public Internet (:443)        │
                        └────────────────────┬────────────────────┘
                                             │ TLS 1.3 (Auto-HTTPS via Let's Encrypt)
                                             ▼
                        ┌─────────────────────────────────────────┐
                        │      Caddy Reverse Proxy (Docker)       │
                        │   CORS • HSTS • flush_interval -1 SSE   │
                        └──────────┬───────────────────┬──────────┘
                                   │                   │
                 chat.<domain>     │                   │  api.<domain>
                                   ▼                   │
                 ┌───────────────────────────┐         │
                 │    Open WebUI (Docker)    │         │
                 │   127.0.0.1:3000          │         │
                 │   Pre-wired internal key  │         │
                 └─────────────┬─────────────┘         │
                               │                       │
                               └───────────┬───────────┘
                                           ▼
                 ┌──────────────────────────────────────────────────┐
                 │           pnp proxy (127.0.0.1:8081)             │
                 │  1. Bearer Auth (SHA-256 lock-free map cache)    │
                 │  2. Dual Token-Bucket Rate Limiter (RPM + TPM)   │
                 │  3. Upstream Pool (Local + Remote GPU Workers)   │
                 │  4. Zero-Copy SSE Tee (TTFT / TPOT / Usage)      │
                 │  5. Windowed HDR Histograms (5m / 1h / All)      │
                 │  6. Async SQLite Usage Ledger (WAL mode)         │
                 │  7. Control & Telemetry Socket (pnp.sock, 0600)  │
                 └─────────────────────────┬────────────────────────┘
                                           │ Internal shared secret (--api-key)
                                           ▼
                 ┌──────────────────────────────────────────────────┐
                 │      llama-server Router (127.0.0.1:9931)        │
                 │          --models-preset presets.ini             │
                 │  • /v1/chat/completions  • /v1/embeddings        │
                 │  • /v1/messages (Anthropic) • /metrics • /slots  │
                 ├─────────────────────────┬────────────────────────┤
                 │ Primary Chat/Code Model │ Co-Resident Embedder   │
                 │ (e.g. Qwen4-35B-A3B)    │ (e.g. Qwen3-Embed-0.6B)│
                 └─────────────────────────┴────────────────────────┘
                                           ▲
                                           │ Unix Socket + /metrics + /slots + HW Poller
                 ┌─────────────────────────┴────────────────────────┐
                 │         pnp top / pnp chat / pnp stats           │
                 └──────────────────────────────────────────────────┘
Local-Only Mode (--local): Skips DNS verification and Caddy. Binds Open WebUI to 127.0.0.1:3000 (omitted when --no-ui is set) and pnp proxy to 127.0.0.1:8081.

3. Repository Structure