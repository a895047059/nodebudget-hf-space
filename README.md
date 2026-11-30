---
title: NodeBudget Live LLM VRAM & Hardware Fit Checker
emoji: 🧮
colorFrom: teal
colorTo: blue
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
license: mit
short_description: Live Hugging Face config.json GQA KV-cache & 7-node hardware VRAM checker.
tags:
  - vram
  - local-llm
  - kv-cache
  - gqa
  - quantization
  - hardware
  - ollama
  - mcp-server
---

# NodeBudget Live LLM VRAM & Hardware Fit Checker

Paste **any Hugging Face model ID** (for example `Qwen/Qwen2.5-Coder-32B-Instruct`, `meta-llama/Llama-3.3-70B-Instruct`, `Qwen/Qwen3-30B-A3B`, or custom Dense/MoE specs) to fetch its real public `config.json` and calculate exact weight VRAM, exact GQA/MLA KV-cache VRAM (`FP16` / `Q8_0` / `Q4_0`), and realistic decode `tok/s` across **7 real developer hardware nodes**:

| Hardware / GPU Node | Total Pool | Usable Pool | Bandwidth | Typical Runtime |
| --- | ---: | ---: | ---: | --- |
| Beelink EQ14 (Intel N150) | 16 GB | 12 GB | 38 GB/s | CPU `llama.cpp` (DDR4) |
| Mac mini M4 Pro | 48 GB | 37 GB | 273 GB/s | macOS MLX (~14W idle) |
| Strix Halo 128GB (GMKtec EVO-X2) | 128 GB | 96 GB | 256 GB/s | Linux ROCm / Vulkan |
| Mac Studio M4 Max | 128 GB | 96 GB | 546 GB/s | macOS MLX |
| NVIDIA DGX Spark (GB10) | 128 GB | 118 GB | 273 GB/s | CUDA / TensorRT-LLM |
| Cloud RTX 5090 | 32 GB | 31 GB | 1,792 GB/s | vLLM / SGLang (GDDR7) |
| Cloud NVIDIA L40S | 48 GB | 46 GB | 864 GB/s | vLLM / SGLang (GDDR6) |

## Why Exact `config.json` GQA Math Matters

Generic "params × 0.6 GB" calculators miss two costly failure modes in coding-agent workflows:

1. **Long-context KV cache explosion**: Exact GQA KV memory is `2 × num_hidden_layers × num_key_value_heads × head_dim × context_tokens × bytes_per_kv_element` (and supports explicit `head_dim` overrides in Qwen3/Gemma as well as DeepSeek MLA `kv_lora_rank`).
2. **Unified memory wiring caps**: A 48 GB Mac mini M4 Pro exposes ~37 GB wired GPU memory under macOS—meaning dense 70B Q4 (~40+ GB weights alone) spills straight into SSD swap or OOMs.

## Native MCP Server Support

This Space launches with Gradio's native `mcp_server=True` support (`gradio>=5.28.0`), exposing `evaluate_hf_model_vram(repo_id, weight_quant, kv_quant, context_k)` over `/gradio_api/mcp/sse` so Claude Code, Cursor, and MCP clients can verify hardware fit directly before downloading multi-gigabyte GGUF checkpoints.

## Companion Zero-Ad Engineering Calculators

- **Full Local LLM VRAM & Mini-PC Fit Checker**: [https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/](https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/)
- **24-Month LLM API vs Cloud GPU vs Local Box Break-Even TCO Calculator**: [https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/](https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/)

> Strictly zero-affiliate, zero-ad open engineering tool. Licensed under MIT.
