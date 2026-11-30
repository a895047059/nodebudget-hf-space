---
name: verify
description: Verify nodebudget-hf-space VRAM math, live Hugging Face config.json fetch, Gradio syntax, and A-layer purity.
---

# Verify `nodebudget-hf-space`

## 1. Static & Syntax Check (L1)

```bash
python3 -m py_compile hardware_catalog.py vram_engine.py app.py tests/test_vram_engine.py
```

## 2. Unit, Compliance & Live HF `config.json` Smoke Test (L2 / L3)

```bash
pytest -q
```

Expected: all tests pass, including:
- Exact GQA KV-cache math (`FP16`, `Q8_0`, `Q4_0`) + Qwen3 explicit `head_dim` + DeepSeek MLA
- All 7 hardware/GPU nodes (`beelink_eq14`, `mac_mini_m4_pro`, `strix_halo_128`, `mac_studio_m4_max`, `dgx_spark_128`, `cloud_rtx5090`, `cloud_l40s`)
- Offline & gated HTTP 403 graceful fallback
- Zero `/go/*` affiliate links & valid HF Space YAML frontmatter in `README.md`
- Live public `config.json` fetch for `Qwen/Qwen2.5-Coder-7B-Instruct` (`source == "hf_live_config"`)

## 3. CLI Live End-to-End Smoke (L3)

```bash
python3 -c "import json, vram_engine as ve; r = ve.evaluate_hf_model_vram('Qwen/Qwen2.5-Coder-32B-Instruct', 'Q4_K_M', 'Q8_0', 32); print(json.dumps({'source': r['model']['source'], 'vram': r['vram'], 'verdict': r['verdict'], 'tco': r['links']['tco_calculator_url']}, indent=2))"
```
