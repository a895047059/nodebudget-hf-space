"""NodeBudget Live Hugging Face VRAM & KV-Cache Engine.

Zero-dependency Python standard library engine that fetches real Hugging Face
`config.json` architecture metadata, computes exact Grouped-Query Attention (GQA)
and Multi-head Latent Attention (MLA) KV-cache + weight VRAM footprints, and
evaluates Pass / Tight Fit / Swap / OOM verdicts and bandwidth-bounded decode
speeds across 7 local mini-PC, workstation, and cloud GPU nodes.

Strictly A-layer pure: emits only canonical zero-affiliate tool links to
https://nodebudget.dev/tools/*.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from hardware_catalog import (
    HARDWARE_NODES,
    KV_QUANTS,
    PRESET_CONFIGS,
    PRESET_LOWER,
    WEIGHT_QUANTS,
    HardwareNode,
)

USER_AGENT = "NodeBudget-HF-VRAM-Checker/1.0 (+https://nodebudget.dev)"
HF_RAW_CONFIG_TEMPLATE = "https://huggingface.co/{repo_id}/raw/main/config.json"
REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
GIB = 1024 ** 3


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    model_type: str
    num_hidden_layers: int
    num_key_value_heads: int
    num_attention_heads: int
    hidden_size: int
    head_dim: int
    params_b: float
    active_params_b: float
    is_moe: bool
    num_experts: int = 1
    num_experts_per_tok: int = 1
    max_position_embeddings: int = 32768
    kv_lora_rank: int | None = None
    qk_rope_head_dim: int = 0
    source: str = "hf_live_config"
    fallback_reason: str | None = None


def normalize_repo_id(raw: str) -> str:
    """Normalize an HF model ID or full huggingface.co model URL."""
    text = (raw or "").strip()
    if text.startswith("https://huggingface.co/") or text.startswith("http://huggingface.co/"):
        text = re.sub(r"^https?://huggingface\.co/", "", text)
        parts = [p for p in text.split("/") if p]
        if len(parts) >= 2:
            text = f"{parts[0]}/{parts[1]}"
    return text.strip("/")


def fetch_hf_config(repo_id: str, timeout: float = 8.0) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch public `config.json` from Hugging Face with strict timeout and clean fallback errors."""
    clean_id = normalize_repo_id(repo_id)
    if not REPO_ID_RE.match(clean_id):
        return None, "Invalid Hugging Face model ID format (expected 'org/model-name')."

    url = HF_RAW_CONFIG_TEMPLATE.format(repo_id=clean_id)
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read(2 * 1024 * 1024).decode("utf-8"))
            if not isinstance(data, dict):
                return None, "Model config.json did not contain a JSON object."
            return data, None
    except HTTPError as exc:
        if exc.code in (401, 403):
            return None, f"Repository '{clean_id}' is gated (HTTP {exc.code}); using published architecture specs instead."
        if exc.code == 404:
            return None, f"config.json not found on Hugging Face for '{clean_id}' (HTTP 404)."
        return None, f"Hugging Face returned HTTP {exc.code} while fetching config.json."
    except (URLError, TimeoutError, OSError):
        return None, "Network timeout or offline mode while contacting huggingface.co."
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "Could not parse config.json from Hugging Face."


def _infer_params_from_name(repo_id: str) -> tuple[float, float, bool]:
    """Heuristic parameter extractor when neither config.json nor preset is available."""
    moe_match = re.search(r"(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)b", repo_id, re.IGNORECASE)
    if moe_match:
        experts, per_exp = float(moe_match.group(1)), float(moe_match.group(2))
        total = max(1.0, round(experts * per_exp * 0.83, 1))
        return total, max(1.0, min(total, round(per_exp * 1.85, 1))), True

    active_match = re.search(r"(\d+(?:\.\d+)?)b[-_ ]a(\d+(?:\.\d+)?)b", repo_id, re.IGNORECASE)
    if active_match:
        total = max(1.0, float(active_match.group(1)))
        return total, max(0.5, min(total, float(active_match.group(2)))), True

    size_match = re.search(r"(\d+(?:\.\d+)?)b\b", repo_id, re.IGNORECASE)
    if size_match:
        total = max(0.5, float(size_match.group(1)))
        return total, total, False
    return 32.0, 32.0, False


def _estimate_params_from_config(
    cfg: dict[str, Any],
    *,
    layers: int,
    hidden: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    num_experts: int,
    active_experts: int,
    repo_id: str,
) -> tuple[float, float]:
    """Compute exact total and active parameter counts (in billions) from config.json dimensions."""
    vocab = int(cfg.get("vocab_size") or 128000)
    tie_emb = bool(cfg.get("tie_word_embeddings", False))
    embed_params = vocab * hidden * (1 if tie_emb else 2)

    q_dim, kv_dim = q_heads * head_dim, kv_heads * head_dim
    attn_per_layer = hidden * q_dim + 2 * hidden * kv_dim + q_dim * hidden + 2 * hidden
    inter = int(cfg.get("intermediate_size") or 0)
    moe_inter = int(cfg.get("moe_intermediate_size") or 0)
    shared_experts = int(cfg.get("n_shared_experts") or 0)
    first_k_dense = int(cfg.get("first_k_dense_replace") or 0)

    if num_experts > 1:
        exp_inter = moe_inter if moe_inter > 0 else (inter if inter > 0 else hidden * 4)
        dense_inter = inter if inter > 0 else hidden * 4
        moe_layers = max(1, layers - first_k_dense)
        dense_layers = max(0, layers - moe_layers)
        router_per_layer = hidden * num_experts
        shared_ffn = shared_experts * 3 * hidden * exp_inter
        moe_ffn_total = num_experts * 3 * hidden * exp_inter + shared_ffn + router_per_layer
        moe_ffn_active = active_experts * 3 * hidden * exp_inter + shared_ffn + router_per_layer
        dense_ffn = 3 * hidden * dense_inter
        total = embed_params + layers * attn_per_layer + dense_layers * dense_ffn + moe_layers * moe_ffn_total
        active = vocab * hidden + layers * attn_per_layer + dense_layers * dense_ffn + moe_layers * moe_ffn_active
        return round(total / 1e9, 2), round(min(total, active) / 1e9, 2)

    if inter <= 0:
        inferred_total, inferred_active, _ = _infer_params_from_name(repo_id)
        return inferred_total, inferred_active

    model_type = str(cfg.get("model_type") or "").lower()
    ffn_mult = 2 if model_type in ("gpt2", "gpt_neox", "falcon", "bloom", "opt") else 3
    total_b = round((embed_params + layers * (attn_per_layer + ffn_mult * hidden * inter)) / 1e9, 2)
    return total_b, total_b


def parse_model_spec(
    config: dict[str, Any],
    repo_id: str,
    *,
    source: str = "hf_live_config",
    fallback_reason: str | None = None,
) -> ModelSpec:
    """Parse an HF `config.json` (including nested VLM `text_config`) into a ModelSpec."""
    cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 32)
    hidden = int(cfg.get("hidden_size") or cfg.get("n_embd") or 4096)
    q_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 32)
    kv_heads = int(cfg.get("num_key_value_heads") or cfg.get("num_kv_heads") or q_heads)
    head_dim = int(cfg.get("head_dim") or max(1, hidden // max(1, q_heads)))
    num_experts = int(cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts") or 1)
    active_experts = max(1, min(num_experts, int(cfg.get("num_experts_per_tok") or (2 if num_experts > 1 else 1))))

    params_b, active_params_b = _estimate_params_from_config(
        cfg,
        layers=layers,
        hidden=hidden,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        num_experts=num_experts,
        active_experts=active_experts,
        repo_id=repo_id,
    )
    kv_lora_raw = cfg.get("kv_lora_rank")
    kv_lora_int = int(kv_lora_raw) if kv_lora_raw else None
    return ModelSpec(
        repo_id=normalize_repo_id(repo_id) or "custom/model",
        model_type=str(cfg.get("model_type") or "transformer"),
        num_hidden_layers=layers,
        num_key_value_heads=kv_heads,
        num_attention_heads=q_heads,
        hidden_size=hidden,
        head_dim=head_dim,
        params_b=params_b,
        active_params_b=active_params_b,
        is_moe=num_experts > 1,
        num_experts=num_experts,
        num_experts_per_tok=active_experts,
        max_position_embeddings=int(cfg.get("max_position_embeddings") or cfg.get("n_positions") or 32768),
        kv_lora_rank=kv_lora_int,
        qk_rope_head_dim=int(cfg.get("qk_rope_head_dim") or 0) if kv_lora_int else 0,
        source=source,
        fallback_reason=fallback_reason,
    )


def resolve_model_spec(repo_id: str, *, timeout: float = 8.0, offline_only: bool = False) -> ModelSpec:
    """Resolve a Hugging Face repo ID via live `config.json` with graceful preset/heuristic fallback."""
    clean_id = normalize_repo_id(repo_id)
    err_reason: str | None = "Offline evaluation mode requested."

    if not offline_only:
        live_cfg, err_reason = fetch_hf_config(clean_id, timeout=timeout)
        if live_cfg is not None:
            return parse_model_spec(live_cfg, clean_id, source="hf_live_config", fallback_reason=None)

    preset = PRESET_LOWER.get(clean_id.lower())
    if preset is not None:
        canonical_id, preset_cfg = preset
        return parse_model_spec(preset_cfg, canonical_id, source="preset_fallback", fallback_reason=err_reason)

    total_b, active_b, is_moe = _infer_params_from_name(clean_id)
    if total_b <= 10:
        layers, hidden, q_heads, kv_heads = 32, 4096, 32, 8
    elif total_b <= 20:
        layers, hidden, q_heads, kv_heads = 48, 5120, 40, 8
    elif total_b <= 45:
        layers, hidden, q_heads, kv_heads = 64, 5120, 40, 8
    else:
        layers, hidden, q_heads, kv_heads = 80, 8192, 64, 8

    return ModelSpec(
        repo_id=clean_id or "custom/unknown-model",
        model_type="heuristic_gqa",
        num_hidden_layers=layers,
        num_key_value_heads=kv_heads,
        num_attention_heads=q_heads,
        hidden_size=hidden,
        head_dim=hidden // q_heads,
        params_b=total_b,
        active_params_b=active_b,
        is_moe=is_moe,
        num_experts=8 if is_moe else 1,
        num_experts_per_tok=2 if is_moe else 1,
        max_position_embeddings=32768,
        source="heuristic_fallback",
        fallback_reason=err_reason or "Used standard GQA heuristic geometry.",
    )


def build_custom_spec(
    *,
    name: str = "custom/model",
    params_b: float = 32.0,
    active_params_b: float = 32.0,
    num_hidden_layers: int = 64,
    num_key_value_heads: int = 8,
    num_attention_heads: int = 40,
    hidden_size: int = 5120,
    head_dim: int = 0,
) -> ModelSpec:
    """Build a custom Dense or MoE ModelSpec for unreleased/private checkpoints."""
    total = max(0.5, float(params_b))
    active = max(0.5, min(total, float(active_params_b)))
    layers = max(1, int(num_hidden_layers))
    q_heads = max(1, int(num_attention_heads))
    kv_heads = max(1, min(q_heads, int(num_key_value_heads)))
    hidden = max(64, int(hidden_size))
    resolved_head_dim = int(head_dim) if int(head_dim) > 0 else max(1, hidden // q_heads)
    is_moe = active < total * 0.9

    return ModelSpec(
        repo_id=(name or "custom/model").strip(),
        model_type="custom_moe" if is_moe else "custom_dense",
        num_hidden_layers=layers,
        num_key_value_heads=kv_heads,
        num_attention_heads=q_heads,
        hidden_size=hidden,
        head_dim=resolved_head_dim,
        params_b=round(total, 2),
        active_params_b=round(active, 2),
        is_moe=is_moe,
        num_experts=16 if is_moe else 1,
        num_experts_per_tok=2 if is_moe else 1,
        max_position_embeddings=131072,
        source="custom_manual",
        fallback_reason=None,
    )


def compute_kv_cache_gb(spec: ModelSpec, context_k: int, kv_quant: str = "Q8_0") -> float:
    """Compute exact KV-cache VRAM in GiB for GQA/MHA or DeepSeek MLA."""
    kv_meta = KV_QUANTS.get(kv_quant.upper(), KV_QUANTS["Q8_0"])
    ctx_tokens = max(1, int(context_k)) * 1024
    elems = (
        spec.kv_lora_rank + spec.qk_rope_head_dim
        if spec.kv_lora_rank
        else 2 * spec.num_key_value_heads * spec.head_dim
    )
    return round((spec.num_hidden_layers * elems * ctx_tokens * float(kv_meta["bytes_per_elem"])) / GIB, 2)


def build_nodebudget_links(spec: ModelSpec, weight_quant: str, context_k: int, kv_quant: str) -> dict[str, str]:
    """Generate pre-filled A-layer deep links to NodeBudget calculators (zero affiliate links)."""
    mc = "120b_moe" if (spec.is_moe and spec.params_b >= 60) else ("70b_dense" if spec.params_b >= 55 else "32b_dense")
    if spec.is_moe:
        preset_model = "moe_235b" if spec.params_b >= 180 else ("moe_122b" if spec.params_b >= 60 else "qwen_30b_moe")
    elif spec.params_b >= 55:
        preset_model = "llama_70b"
    elif spec.params_b >= 24:
        preset_model = "qwen_32b"
    elif spec.params_b >= 11:
        preset_model = "qwen_14b"
    else:
        preset_model = "qwen_7b"

    q_meta = WEIGHT_QUANTS.get(weight_quant.upper(), WEIGHT_QUANTS["Q4_K_M"])
    kv_meta = KV_QUANTS.get(kv_quant.upper(), KV_QUANTS["Q8_0"])
    tco_query = urlencode({"mc": mc, "from": "hf_space"})
    vram_query = urlencode(
        {
            "model": preset_model,
            "q": q_meta["id"],
            "ctx": max(4, min(128, int(context_k))),
            "kv": kv_meta["id"],
            "from": "hf_space",
        }
    )
    return {
        "tco_calculator_url": f"https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/?{tco_query}",
        "vram_checker_url": f"https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/?{vram_query}",
    }


def evaluate_vram(
    spec: ModelSpec,
    *,
    weight_quant: str = "Q4_K_M",
    kv_quant: str = "Q8_0",
    context_k: int = 32,
) -> dict[str, Any]:
    """Compute full VRAM breakdown, 7-node hardware matrix, verdict, and A-layer handoff links."""
    q_key = weight_quant.upper() if weight_quant.upper() in WEIGHT_QUANTS else "Q4_K_M"
    kv_key = kv_quant.upper() if kv_quant.upper() in KV_QUANTS else "Q8_0"
    ctx_k = max(1, min(256, int(context_k)))
    q_meta, kv_meta = WEIGHT_QUANTS[q_key], KV_QUANTS[kv_key]

    weights_gb = round(spec.params_b * float(q_meta["bytes_per_param"]), 2)
    kv_cache_gb = compute_kv_cache_gb(spec, ctx_k, kv_key)
    kv_mb_per_1k_fp16 = round(compute_kv_cache_gb(spec, 1, "FP16") * 1024, 1)
    runtime_overhead_gb = round(1.2 + min(2.8, spec.params_b * 0.015), 2)
    total_vram_gb = round(weights_gb + kv_cache_gb + runtime_overhead_gb, 2)
    active_weight_gb = max(1.5, spec.active_params_b * float(q_meta["bytes_per_param"]))

    nodes_out: list[dict[str, Any]] = []
    for node in HARDWARE_NODES:
        headroom_gb = round(node.usable_vram_gb - total_vram_gb, 2)
        raw_tok_s = (node.bandwidth_gb_s * node.eff_factor) / (active_weight_gb + kv_cache_gb * 0.12)
        if headroom_gb >= 4.0:
            status, est_tok_s, note = "PASS", max(1.5, round(raw_tok_s, 1)), f"{headroom_gb:.1f} GB spare VRAM headroom"
        elif headroom_gb >= 0.0:
            status, est_tok_s = "TIGHT FIT", max(1.5, round(raw_tok_s, 1))
            note = f"Only {headroom_gb:.1f} GB free — close browsers/containers"
        elif headroom_gb >= -6.0 and not node.is_cloud_gpu:
            status, est_tok_s = "SWAP", max(0.8, round(raw_tok_s * 0.16, 1))
            note = f"Short by {abs(headroom_gb):.1f} GB — spills to SSD/CPU swap"
        else:
            status, est_tok_s = "OOM", 0.0
            note = f"Exceeds {node.usable_vram_gb:.0f} GB usable pool by {abs(headroom_gb):.1f} GB"

        nodes_out.append(
            {
                "id": node.id,
                "name": node.name,
                "price_label": node.price_label,
                "total_mem_gb": node.total_mem_gb,
                "usable_vram_gb": node.usable_vram_gb,
                "bandwidth_gb_s": node.bandwidth_gb_s,
                "runtime": node.runtime,
                "status": status,
                "est_tok_s": est_tok_s,
                "tok_display": f"~{est_tok_s:.1f} tok/s" if est_tok_s > 0 else "OOM (Won't Load)",
                "headroom_gb": headroom_gb,
                "note": note,
            }
        )

    passing = [n for n in nodes_out if n["status"] in ("PASS", "TIGHT FIT")]
    cheapest_pass = passing[0] if passing else None
    fastest_pass = max(passing, key=lambda n: n["est_tok_s"]) if passing else None
    verdict = (
        f"Minimum Clean Fit: {cheapest_pass['name']} ({total_vram_gb:.1f} GB required)"
        if cheapest_pass
        else f"Multi-GPU Cluster Required ({total_vram_gb:.1f} GB exceeds single 128 GB node)"
    )
    ollama_snippet = (
        f"export OLLAMA_FLASH_ATTENTION=1\n"
        f"export OLLAMA_KV_CACHE_TYPE={kv_meta['id']}\n"
        f"export OLLAMA_CONTEXT_LENGTH={ctx_k * 1024}\n"
        f"# {spec.repo_id} ({q_key}) -> {total_vram_gb:.1f} GB total "
        f"({weights_gb:.1f} GB weights + {kv_cache_gb:.1f} GB KV + {runtime_overhead_gb:.1f} GB runtime)"
    )

    return {
        "model": {
            "repo_id": spec.repo_id,
            "model_type": spec.model_type,
            "source": spec.source,
            "fallback_reason": spec.fallback_reason,
            "num_hidden_layers": spec.num_hidden_layers,
            "num_key_value_heads": spec.num_key_value_heads,
            "num_attention_heads": spec.num_attention_heads,
            "hidden_size": spec.hidden_size,
            "head_dim": spec.head_dim,
            "gqa_ratio": f"{spec.num_attention_heads}:{spec.num_key_value_heads}",
            "params_b": spec.params_b,
            "active_params_b": spec.active_params_b,
            "is_moe": spec.is_moe,
            "num_experts": spec.num_experts,
            "num_experts_per_tok": spec.num_experts_per_tok,
            "max_position_embeddings": spec.max_position_embeddings,
            "kv_mb_per_1k_fp16": kv_mb_per_1k_fp16,
        },
        "inputs": {"weight_quant": q_key, "kv_quant": kv_key, "context_k": ctx_k},
        "vram": {
            "weights_gb": weights_gb,
            "kv_cache_gb": kv_cache_gb,
            "runtime_overhead_gb": runtime_overhead_gb,
            "total_vram_gb": total_vram_gb,
        },
        "verdict": verdict,
        "cheapest_pass": cheapest_pass["name"] if cheapest_pass else None,
        "fastest_pass": fastest_pass["name"] if fastest_pass else None,
        "fastest_tok_s": fastest_pass["est_tok_s"] if fastest_pass else 0.0,
        "nodes": nodes_out,
        "ollama_snippet": ollama_snippet,
        "links": build_nodebudget_links(spec, q_key, ctx_k, kv_key),
    }


def evaluate_hf_model_vram(
    repo_id: str,
    weight_quant: str = "Q4_K_M",
    kv_quant: str = "Q8_0",
    context_k: int = 32,
) -> dict[str, Any]:
    """Check real VRAM, GQA KV-cache, and hardware fit for any Hugging Face model ID.

    Designed for both Gradio UI handlers and Gradio MCP Server tool exposure.

    Args:
        repo_id: Hugging Face repository ID (e.g. 'Qwen/Qwen2.5-Coder-32B-Instruct') or model URL.
        weight_quant: Weight quantization level ('Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0', or 'FP16').
        kv_quant: KV-cache quantization ('FP16', 'Q8_0', or 'Q4_0').
        context_k: Target context window in thousands of tokens (1 to 256, e.g. 32 for 32,768 tokens).

    Returns:
        Structured dictionary with extracted config.json architecture, exact weight and KV-cache
        GiB requirements, Pass/Tight Fit/Swap/OOM verdicts across 7 local/cloud hardware nodes,
        copyable Ollama env flags, and canonical NodeBudget TCO calculator URLs.
    """
    spec = resolve_model_spec(repo_id)
    return evaluate_vram(spec, weight_quant=weight_quant, kv_quant=kv_quant, context_k=context_k)
