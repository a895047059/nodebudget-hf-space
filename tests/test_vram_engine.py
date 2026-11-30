"""Unit, invariant, compliance, and live Hugging Face config.json smoke tests."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
import sys
import types
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import vram_engine as ve


def test_exact_gqa_kv_cache_math_qwen32b_and_llama70b():
    """Verify exact GQA KV-cache GiB math for FP16, Q8_0, and Q4_0."""
    qwen32 = ve.parse_model_spec(
        ve.PRESET_CONFIGS["Qwen/Qwen2.5-Coder-32B-Instruct"],
        "Qwen/Qwen2.5-Coder-32B-Instruct",
    )
    assert qwen32.num_hidden_layers == 64
    assert qwen32.num_key_value_heads == 8
    assert qwen32.num_attention_heads == 40
    assert qwen32.hidden_size == 5120
    assert qwen32.head_dim == 128
    assert 32.0 <= qwen32.params_b <= 33.5

    # Exact: 2 * 64 * 8 * 128 * 32768 * 2 / 1024**3 = 8.00 GiB
    assert ve.compute_kv_cache_gb(qwen32, 32, "FP16") == 8.0
    # Q8_0: 8.0 * (1.0625 / 2.0) = 4.25 GiB
    assert ve.compute_kv_cache_gb(qwen32, 32, "Q8_0") == 4.25
    # Q4_0: 8.0 * (0.5625 / 2.0) = 2.25 GiB
    assert ve.compute_kv_cache_gb(qwen32, 32, "Q4_0") == 2.25

    llama70 = ve.parse_model_spec(
        ve.PRESET_CONFIGS["meta-llama/Llama-3.3-70B-Instruct"],
        "meta-llama/Llama-3.3-70B-Instruct",
    )
    assert llama70.num_hidden_layers == 80
    assert llama70.num_key_value_heads == 8
    assert llama70.head_dim == 128
    assert 69.0 <= llama70.params_b <= 72.0
    # Exact: 2 * 80 * 8 * 128 * 32768 * 2 / 1024**3 = 10.00 GiB
    assert ve.compute_kv_cache_gb(llama70, 32, "FP16") == 10.0


def test_explicit_head_dim_and_moe_active_params():
    """Qwen3 MoE sets head_dim=128 even though hidden_size // num_attention_heads == 64."""
    qwen3_moe = ve.parse_model_spec(ve.PRESET_CONFIGS["Qwen/Qwen3-30B-A3B"], "Qwen/Qwen3-30B-A3B")
    assert qwen3_moe.is_moe is True
    assert qwen3_moe.head_dim == 128
    assert qwen3_moe.num_experts == 128
    assert qwen3_moe.num_experts_per_tok == 8
    assert 29.5 <= qwen3_moe.params_b <= 31.5
    assert 2.5 <= qwen3_moe.active_params_b <= 4.2

    # Exact KV: 2 * 48 * 4 * 128 * 32768 * 2 / 1024**3 = 3.00 GiB
    assert ve.compute_kv_cache_gb(qwen3_moe, 32, "FP16") == 3.0


def test_deepseek_mla_and_vlm_nested_text_config():
    """Verify DeepSeek MLA formula and VLM nested `text_config` parsing."""
    mla_cfg = {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "vocab_size": 129280,
    }
    mla_spec = ve.parse_model_spec(mla_cfg, "deepseek-ai/DeepSeek-V3")
    # MLA: 61 * (512 + 64) * 32768 * 2 / 1024**3 = 2.14 GiB
    assert ve.compute_kv_cache_gb(mla_spec, 32, "FP16") == 2.14

    vlm_cfg = {
        "model_type": "qwen2_5_vl",
        "text_config": ve.PRESET_CONFIGS["Qwen/Qwen2.5-Coder-7B-Instruct"],
    }
    vlm_spec = ve.parse_model_spec(vlm_cfg, "Qwen/Qwen2.5-VL-7B-Instruct")
    assert vlm_spec.num_hidden_layers == 28
    assert vlm_spec.num_key_value_heads == 4


def test_seven_hardware_nodes_verdicts_across_model_tiers():
    """Confirm all 7 required hardware/GPU nodes return realistic Pass/Swap/OOM verdicts."""
    assert len(ve.HARDWARE_NODES) == 7
    node_ids = {n.id for n in ve.HARDWARE_NODES}
    assert node_ids == {
        "beelink_eq14",
        "mac_mini_m4_pro",
        "strix_halo_128",
        "mac_studio_m4_max",
        "dgx_spark_128",
        "cloud_rtx5090",
        "cloud_l40s",
    }

    # 7B Q4 @ 16k fits everywhere including Beelink EQ14 16GB
    res_7b = ve.evaluate_vram(
        ve.resolve_model_spec("Qwen/Qwen2.5-Coder-7B-Instruct", offline_only=True),
        weight_quant="Q4_K_M",
        kv_quant="Q8_0",
        context_k=16,
    )
    by_id_7b = {n["id"]: n for n in res_7b["nodes"]}
    assert by_id_7b["beelink_eq14"]["status"] in ("PASS", "TIGHT FIT")
    assert by_id_7b["cloud_rtx5090"]["est_tok_s"] > by_id_7b["beelink_eq14"]["est_tok_s"]

    # 70B Q4 @ 32k Q8_0 (~50 GB total): OOMs M4 Pro (37 GB) & RTX 5090 (31 GB) & L40S (46 GB), PASSes Strix Halo 128GB
    res_70b = ve.evaluate_vram(
        ve.resolve_model_spec("meta-llama/Llama-3.3-70B-Instruct", offline_only=True),
        weight_quant="Q4_K_M",
        kv_quant="Q8_0",
        context_k=32,
    )
    by_id_70b = {n["id"]: n for n in res_70b["nodes"]}
    assert by_id_70b["mac_mini_m4_pro"]["status"] == "OOM"
    assert by_id_70b["cloud_rtx5090"]["status"] == "OOM"
    assert by_id_70b["strix_halo_128"]["status"] == "PASS"
    assert by_id_70b["mac_studio_m4_max"]["est_tok_s"] > by_id_70b["strix_halo_128"]["est_tok_s"]

    # 40 GB footprint: hits SWAP on Mac mini M4 Pro (37 GB usable, within -6 GB) and OOM on RTX 5090 (31 GB cloud)
    swap_spec = ve.build_custom_spec(
        name="custom/dense-52b",
        params_b=52.0,
        active_params_b=52.0,
        num_hidden_layers=64,
        num_key_value_heads=8,
        num_attention_heads=40,
        hidden_size=5120,
        head_dim=128,
    )
    res_swap = ve.evaluate_vram(swap_spec, weight_quant="Q4_K_M", kv_quant="FP16", context_k=24)
    by_id_swap = {n["id"]: n for n in res_swap["nodes"]}
    assert by_id_swap["mac_mini_m4_pro"]["status"] == "SWAP"
    assert by_id_swap["cloud_rtx5090"]["status"] == "OOM"
    assert by_id_swap["cloud_l40s"]["status"] in ("PASS", "TIGHT FIT")

    # 235B MoE Q4 @ 32k (> 140 GB total): exceeds every single 128 GB node
    res_235b = ve.evaluate_vram(
        ve.resolve_model_spec("Qwen/Qwen3-235B-A22B", offline_only=True),
        weight_quant="Q4_K_M",
        kv_quant="Q8_0",
        context_k=32,
    )
    assert res_235b["cheapest_pass"] is None
    assert "Multi-GPU" in res_235b["verdict"]


def test_graceful_offline_gated_and_malformed_fallbacks():
    """Verify gated HTTP 401/403, network timeout, and invalid repo IDs never crash."""
    gated_err = HTTPError(
        url="https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/raw/main/config.json",
        code=403,
        msg="Forbidden",
        hdrs=None,
        fp=io.BytesIO(b"gated"),
    )
    with patch.object(ve, "urlopen", side_effect=gated_err):
        spec = ve.resolve_model_spec("meta-llama/Llama-3.3-70B-Instruct")
        assert spec.source == "preset_fallback"
        assert "gated" in (spec.fallback_reason or "").lower()
        assert spec.num_hidden_layers == 80

    with patch.object(ve, "urlopen", side_effect=URLError("offline")):
        spec = ve.resolve_model_spec("example-org/Custom-Coder-14B-Instruct")
        assert spec.source == "heuristic_fallback"
        assert spec.params_b == 14.0
        assert "offline" in (spec.fallback_reason or "").lower()

    # URL normalization and invalid path rejection
    assert ve.normalize_repo_id("https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/main") == (
        "Qwen/Qwen2.5-Coder-7B-Instruct"
    )
    cfg, err = ve.fetch_hf_config("../etc/passwd")
    assert cfg is None
    assert "Invalid Hugging Face model ID" in (err or "")


def test_monotonic_invariants_and_custom_spec():
    """Property check: higher context, higher KV precision, and higher weight bpw strictly increase VRAM."""
    spec = ve.build_custom_spec(
        name="custom/test-moe-64b",
        params_b=64.0,
        active_params_b=8.0,
        num_hidden_layers=48,
        num_key_value_heads=8,
        num_attention_heads=32,
        hidden_size=4096,
        head_dim=128,
    )
    assert spec.is_moe is True
    assert spec.source == "custom_manual"

    kv_q4 = ve.compute_kv_cache_gb(spec, 32, "Q4_0")
    kv_q8 = ve.compute_kv_cache_gb(spec, 32, "Q8_0")
    kv_f16 = ve.compute_kv_cache_gb(spec, 32, "FP16")
    assert kv_q4 < kv_q8 < kv_f16

    r_16k = ve.evaluate_vram(spec, weight_quant="Q4_K_M", kv_quant="Q8_0", context_k=16)
    r_64k = ve.evaluate_vram(spec, weight_quant="Q4_K_M", kv_quant="Q8_0", context_k=64)
    assert r_16k["vram"]["total_vram_gb"] < r_64k["vram"]["total_vram_gb"]

    r_q4 = ve.evaluate_vram(spec, weight_quant="Q4_K_M", kv_quant="Q8_0", context_k=32)
    r_fp16 = ve.evaluate_vram(spec, weight_quant="FP16", kv_quant="Q8_0", context_k=32)
    assert r_q4["vram"]["weights_gb"] < r_fp16["vram"]["weights_gb"]


def test_a_layer_purity_frontmatter_and_app_helpers():
    """Verify zero /go/* affiliate links, valid HF Space YAML frontmatter, and app.py rendering helpers."""
    for fname in ("app.py", "vram_engine.py", "hardware_catalog.py", "README.md", "DEPLOY.md", "requirements.txt", "index.html"):
        text = (ROOT / fname).read_text(encoding="utf-8")
        assert "/go/" not in text, f"Affiliate path /go/ found in {fname}"
        assert 'rel="sponsored"' not in text, f"Sponsored rel found in {fname}"
        assert "stackpilot-20" not in text, f"Affiliate tag leaked in {fname}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    fm_match = re.match(r"^---\n(.*?)\n---\n", readme, re.DOTALL)
    assert fm_match, "README.md missing Hugging Face Space YAML frontmatter"
    fm = fm_match.group(1)
    for required_key in ("title:", "emoji:", "sdk: static", "app_file: index.html", "pinned: false", "tags:"):
        assert required_key in fm, f"Missing HF Space frontmatter key: {required_key}"
    assert "https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/" in readme
    assert "https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/" in readme

    # Verify app.py parses cleanly and references mcp_server=True
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    ast.parse(app_src)
    assert 'mcp_server' in app_src

    # Verify app helper functions execute cleanly using a minimal gradio stub when gradio isn't installed
    fake_gr = types.ModuleType("gradio")
    fake_gr.Blocks = object
    with patch.dict(sys.modules, {"gradio": fake_gr}):
        import importlib
        app_mod = importlib.import_module("app")
        sample = ve.evaluate_vram(
            ve.resolve_model_spec("Qwen/Qwen2.5-Coder-32B-Instruct", offline_only=True),
            weight_quant="Q4_K_M",
            kv_quant="Q8_0",
            context_k=32,
        )
        md = app_mod._render_summary_md(sample)
        rows = app_mod._render_table_rows(sample)
        cta = app_mod._render_cta_html(sample)
        assert "Qwen/Qwen2.5-Coder-32B-Instruct" in md
        assert len(rows) == 7
        assert "https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/" in cta
        assert "/go/" not in cta


def test_live_huggingface_public_config_smoke():
    """Live public network smoke test on Qwen/Qwen2.5-Coder-7B-Instruct config.json."""
    res = ve.evaluate_hf_model_vram(
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        weight_quant="Q4_K_M",
        kv_quant="FP16",
        context_k=32,
    )
    m = res["model"]
    assert m["source"] == "hf_live_config", f"Expected live HF fetch, got {m['source']} ({m['fallback_reason']})"
    assert m["num_hidden_layers"] == 28
    assert m["num_key_value_heads"] == 4
    assert m["num_attention_heads"] == 28
    assert m["hidden_size"] == 3584
    assert m["head_dim"] == 128
    # Exact FP16 KV at 32k for 28 layers, 4 kv heads, head_dim 128 = 1.75 GiB
    assert res["vram"]["kv_cache_gb"] == 1.75
    assert res["links"]["tco_calculator_url"].startswith("https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/?")
    assert res["links"]["vram_checker_url"].startswith("https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/?")
