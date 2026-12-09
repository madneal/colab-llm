---
name: colab-llm
description: Deploy, manage, hot-resize, keep alive, and stop private OpenAI/Anthropic-compatible LLM APIs on Google Colab GPUs (L4/A100/G4) via google-colab-cli, check Colab compute-unit (CU) balance/burn rate, and sync endpoints into local Magpie and Paseo. Use whenever the user asks to spin up a Colab GPU model (Qwen4-35B-Cyber, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen3.8-27B), grab/retry a Colab GPU, check Colab balance/sessions, adjust context length, connect a Colab LLM to Magpie or Paseo, or stop/shut down a running Colab GPU.
---

# Colab LLM Ops

Deploy and operate hardened private LLM endpoints on Google Colab GPUs using `google-colab-cli` and the hardened notebooks from `madneal/colab-llm`.

## Quick Routing

Run `scripts/colab_llm.py` from this skill directory (auto-injects macOS `SSL_CERT_FILE`, prevents macOS idle sleep with `caffeinate`, and auto-locates the local `colab-llm` checkout or uses `--repo` / `COLAB_LLM_REPO`):

| User Intent | Command |
|---|---|
| Check CU balance, eligible GPUs, running sessions | `python3 scripts/colab_llm.py status` |
| Deploy a model + sync Magpie & Paseo | `python3 scripts/colab_llm.py deploy --model qwen4-cyber --gpu L4 --session qwen4-cyber --sync-magpie --sync-paseo` |
| Reuse existing session from step N (e.g. rebuild tunnel) | `python3 scripts/colab_llm.py deploy --model qwen4-cyber --session qwen4-cyber --reuse --from-step 5 --sync-magpie` |
| Hot-resize `llama-server` context (no re-download/compile) | `python3 scripts/colab_llm.py resize --session qwen4-cyber --ctx 196608 --kv q4_0 --magpie colab-qwen4` |
| Run 5-minute keepalive daemon (background) | `python3 scripts/colab_llm.py keepalive --session qwen4-cyber` |
| Re-sync `.env` endpoint to Magpie & Paseo | `python3 scripts/colab_llm.py sync --provider colab-qwen4 --paseo` |
| Stop session & release GPU immediately | `python3 scripts/colab_llm.py stop --session qwen4-cyber` |

For model specs, exact SHA256s, VRAM/context presets, and CU/hr rates, read [references/models.md](references/models.md).

## Execution Workflow

1. **Pre-flight**: Run `status` first when deploying or advising on GPU choice. Report remaining CU balance, eligible GPUs, and estimated runtime (`CU / rate`).
2. **Pick GPU & Model**:
   - **L4 (24GB, `2.73 CU/hr`)**: Default high-value pick (`qwen4-cyber`, 192K ctx + `q4_0` KV, `~44 tok/s`, allocates in seconds).
   - **A100 (40GB, `8.16 CU/hr`)**: `qwen4-cyber` (`Q6_K`, 128K ctx) or `qwen27b` (`Q8_0`, 64K ctx).
   - **G4 (96GB, `12.35 CU/hr`)**: `flash-next` (180B MoE, 1M ctx) or `glm` (GLM-5.3-Flash 320B MoE, 512K ctx).
3. **Deploy**: Run `deploy` with `--sync-magpie` (and `--sync-paseo` if the user uses Paseo). Start `keepalive` as a background daemon once the endpoint passes `/v1/models` check, so Colab does not idle-reclaim the VM.
4. **Handoff**: Always report:
   - Public URL (never print secrets unnecessarily; `.env` is `0600`), model ID, exact `context=` synced to Magpie/Paseo
   - Current CU balance, hourly burn rate, and remaining hours
   - Exact stop command (`colab stop -s <session>`) so the user can stop billing anytime

## Mandatory Guardrails (Lessons Learned)

- **macOS SSL**: Never run bare `colab ...` without `SSL_CERT_FILE` on macOS Python 3.14 (`websocket-client` fails with `CERTIFICATE_VERIFY_FAILED`). Always use `scripts/colab_llm.py` (which injects `certifi/cacert.pem` automatically).
- **Build Timeouts & WS Drops**: Always pass `--timeout 0` to `colab exec` for compile/download cells; `deploy_colab.py` already detects `RuntimeError: Connection was lost.` and retries up to 3x.
- **Exact Context Matching**: Magpie's `context=` MUST match `llama-server -c` (e.g., L4 `196608` -> `context=192k`). Mismatched higher values cause agent `400 context_length_exceeded` errors. On L4 24GB, `262144` OOMs; `196608` (`192k`) with `-ctk q4_0 -ctv q4_0` fits at `22.3/23.0 GB`.
- **Colab `503 Service Unavailable`**: Regional GPU pool exhaustion (common on G4/A100). Retry on schedule, switch exit region, or fall back to L4.
- **`trycloudflare.com` `429` / No `colab ssh`**: Do NOT attempt `colab ssh --proxy-mode` (Colab runtime-proxy returns `403 Forbidden`). If `trycloudflare.com` rate-limits a shared VM IP (`429`), retry on a fresh VM or configure a fixed Cloudflare Tunnel via `scripts/setup_tunnel.sh`.
- **Security Baseline**: Keep pinned commits/SHA256s (`cloudflared 2026.11.2`, `llama.cpp 2ed8d097`, official GGUF `SHA256SUMS`), `--no-webui`, env-var secrets (`LLAMA_API_KEY`, `TUNNEL_TOKEN`, `STRATA_API_KEY`), and hardened `keepalive_proxy.py` (`/v1/*` allowlist, fail-closed auth before body read, 32MB limit). Never commit `.env` or `secrets.json`.
- **Cost Safety**: Never leave an unwanted session running; conversely, never stop an active session the user is using unless explicitly asked.
