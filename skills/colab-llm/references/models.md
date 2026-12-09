# Colab LLM Verified Models & Hardware Matrix

## GPU Pricing & Availability Reference

| GPU | VRAM | Burn Rate | Typical Availability | Best Fit |
|---|---:|---:|---|---|
| **L4** | 24 GB | `2.73 CU/hr` | Seconds (high) | `qwen4-cyber` (`Q4_K_M`, 192K ctx) |
| **A100** | 40 GB | `8.16 CU/hr` | Medium (occasional 503) | `qwen4-cyber` (`Q6_K`, 128K ctx) / `qwen27b` (`Q8_0`) |
| **G4 (RTX PRO 6000)** | 96 GB | `12.35 CU/hr` | Low / peak-hour 503 | `flash-next` (180B MoE) / `glm` (320B MoE) |

---

## Verified Models

### 1. `qwen4-cyber` / `qwen4-35b` (Recommended Daily Driver)
- **Notebook**: `notebooks/05_serve_qwen4_35b.ipynb`
- **HF Repo**: `sergiogmn/Qwen4-35B-A3B-Cyber-GGUF` (Apache 2.0, Rank-2 surgical edit preserving coding & tool calling; PLE mmap offloads cleanly)
- **Model Alias**: `qwen4-35b-cyber` | **Default Magpie Provider**: `colab-qwen4`
- **Official SHA256SUMS**:
  - `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (32.9 GB, L4): `ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a`
  - `Qwen4-35B-A3B-Cyber-Q5_K_M.gguf` (39.5 GB, A100 alt): `ebe6bbffafded351d97c753fd66414bf192fd808ec441b08df8b24b43ad50400`
  - `Qwen4-35B-A3B-Cyber-Q6_K.gguf` (43.8 GB, A100/G4): `d1affeed46b56ab75b2f05d856faac6328a0f572be91457bc2a5afd60315880f`
- **Verified L4 24GB Config**: `-c 196608 -np 1 -ctk q4_0 -ctv q4_0 --fit on -lm mmap --lazy-mode on` -> `22.3 / 23.0 GB` VRAM, `0.60s` TTFT, `43.7 tok/s`, Magpie `context=192k`.
- **Verified A100 40GB Config**: `Q6_K`, `-c 131072 -np 2 -ctk q8_0 -ctv q8_0`, Magpie `context=128k`.

### 2. `flash-next` (180B MoE Ultra-Long Context)
- **Notebook**: `notebooks/03_serve_flash_next.ipynb`
- **HF Repo**: `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` (`IQ3_S`, ~84 GB)
- **GPU**: G4 96GB (`12.35 CU/hr`) | **Context**: `1024k` | **Speed**: ~100 tok/s
- **Default Magpie Provider**: `colab-flash`

### 3. `glm` (GLM-5.3-Flash 320B MoE via Strata-GLM)
- **Notebook**: `notebooks/04_serve_glm_strata.ipynb`
- **HF Repo**: `peasantsmith/GLM-5.3-Flash-Maya-GGUF` (`Maya-S-v2-IQ2_XXS`, 96 GB) + `GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF` (`Ablitered2-LoRA-v2`)
- **GPU**: G4 96GB (`12.35 CU/hr`) -> `76.9 / 97.9 GB` VRAM, `42.4 tok/s`, single concurrency, `context=512k`
- **Default Magpie Provider**: `colab-glm`

### 4. `qwen27b` (Dense 27B)
- **Notebook**: `notebooks/02_serve.ipynb`
- **HF Repo**: `JonathanColetti/Qwen3.8-27B-Uncensored-GGUF` (`Q8_0`, 29.1 GB)
- **GPU**: A100 40GB (`8.16 CU/hr`) -> `49.1 tok/s`, `context=64k`
- **Default Magpie Provider**: `colab-qwen27b`

---

## Pinned Security Baselines

- `cloudflared`: `2026.11.2`, `cloudflared-linux-amd64` SHA256 `56f13335143ec0e22772963290683a84a04114a35ec64cbc794a4d39ff9bb8cf`
- `llama.cpp`: commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737`
- `keepalive_proxy.py`: `/v1/*` allowlist, path-traversal block, fail-closed `PROXY_API_KEY`, constant-time auth before `request.read()`, `PROXY_MAX_BODY_MB=32`, startup 401/404 self-check
