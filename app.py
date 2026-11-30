"""NodeBudget Live Hugging Face VRAM & Hardware Fit Checker (Gradio Space).

Fetches live Hugging Face `config.json` metadata to compute exact GQA/MLA KV-cache
and weight VRAM footprints across 7 local mini-PC, Apple Silicon, Strix Halo,
DGX Spark, and cloud GPU nodes.

MCP Server Compatibility:
    Runs with Gradio's native MCP server (`mcp_server=True` on Gradio >= 5.28)
    when `GRADIO_MCP_SERVER` is enabled (default: true), exposing
    `evaluate_hf_model_vram` as a structured MCP tool for Claude Code, Cursor,
    and Hugging Face MCP clients.

A-Layer Purity:
    Zero affiliate redirect links and zero sponsored links anywhere in this Space.
"""

from __future__ import annotations

import html
import inspect
import os
from typing import Any

import gradio as gr

from vram_engine import (
    KV_QUANTS,
    WEIGHT_QUANTS,
    build_custom_spec,
    evaluate_hf_model_vram,
    evaluate_vram,
)

SAMPLE_MODELS = [
    ["Qwen/Qwen2.5-Coder-32B-Instruct", "Q4_K_M", "Q8_0", 32],
    ["meta-llama/Llama-3.3-70B-Instruct", "Q4_K_M", "Q8_0", 32],
    ["Qwen/Qwen3-30B-A3B", "Q4_K_M", "Q8_0", 64],
    ["Qwen/Qwen2.5-Coder-7B-Instruct", "Q4_K_M", "FP16", 32],
    ["mistralai/Mixtral-8x7B-Instruct-v0.1", "Q4_K_M", "Q8_0", 32],
    ["Qwen/Qwen3-235B-A22B", "Q4_K_M", "Q8_0", 32],
]

TABLE_HEADERS = [
    "Hardware / GPU Node",
    "Usable Pool",
    "Verdict",
    "Est. Decode Speed",
    "Headroom",
    "Street / Cloud Price",
    "Runtime Notes",
]

CUSTOM_CSS = """
.nb-banner {
  border: 1px solid rgba(15, 118, 110, 0.28);
  border-radius: 12px;
  padding: 16px 20px;
  background: linear-gradient(135deg, rgba(15, 118, 110, 0.08), rgba(14, 165, 233, 0.06));
  margin-bottom: 12px;
}
.nb-cta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 10px;
}
.nb-cta-btn {
  display: inline-block;
  padding: 10px 16px;
  border-radius: 8px;
  font-weight: 600;
  text-decoration: none !important;
  border: 1px solid #0f766e;
  background: #0f766e;
  color: #ffffff !important;
}
.nb-cta-btn.secondary {
  background: transparent;
  color: #0f766e !important;
}
"""


def _format_source_badge(model_meta: dict[str, Any]) -> str:
    source = model_meta.get("source")
    reason = model_meta.get("fallback_reason")
    if source == "hf_live_config":
        return "Live `config.json` fetched directly from Hugging Face"
    if source == "preset_fallback":
        return f"Published architecture specs used ({reason or 'offline fallback'})"
    if source == "custom_manual":
        return "Custom manual Dense / MoE architecture specification"
    return f"Estimated GQA geometry ({reason or 'fallback'})"


def _render_summary_md(result: dict[str, Any]) -> str:
    m = result["model"]
    v = result["vram"]
    inp = result["inputs"]
    arch_kind = (
        f"MoE ({m['params_b']}B total / {m['active_params_b']}B active · "
        f"{m['num_experts_per_tok']}/{m['num_experts']} experts)"
        if m["is_moe"]
        else f"Dense ({m['params_b']}B params)"
    )

    lines = [
        f"### {result['verdict']}",
        "",
        f"- **Model**: `{m['repo_id']}` · **{arch_kind}** · Source: {_format_source_badge(m)}",
        (
            f"- **Exact Attention Geometry**: `{m['num_hidden_layers']}` layers · "
            f"`{m['num_attention_heads']}` Q heads / `{m['num_key_value_heads']}` KV heads "
            f"(GQA `{m['gqa_ratio']}`) · `hidden_size={m['hidden_size']}` · `head_dim={m['head_dim']}`"
        ),
        (
            f"- **VRAM Breakdown ({inp['weight_quant']} weights · {inp['kv_quant']} KV · "
            f"{inp['context_k']}k ctx)**: **{v['weights_gb']:.2f} GB** weights + "
            f"**{v['kv_cache_gb']:.2f} GB** KV cache (`{m['kv_mb_per_1k_fp16']} MB/1k` @ FP16) + "
            f"**{v['runtime_overhead_gb']:.2f} GB** runtime = **{v['total_vram_gb']:.2f} GB total**"
        ),
    ]
    if result["fastest_pass"]:
        lines.append(
            f"- **Fastest Passing Node**: **{result['fastest_pass']}** (~{result['fastest_tok_s']:.1f} tok/s)"
        )
    if inp["context_k"] * 1024 > m["max_position_embeddings"]:
        lines.append(
            f"- **Context Warning**: Requested `{inp['context_k'] * 1024:,}` tokens exceeds "
            f"native `max_position_embeddings={m['max_position_embeddings']:,}` (requires YaRN/RoPE scaling)."
        )
    return "\n".join(lines)


def _render_table_rows(result: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for n in result["nodes"]:
        headroom = f"+{n['headroom_gb']:.1f} GB" if n["headroom_gb"] >= 0 else f"{n['headroom_gb']:.1f} GB"
        rows.append(
            [
                n["name"],
                f"{n['usable_vram_gb']:.0f} GB / {n['total_mem_gb']:.0f} GB",
                n["status"],
                n["tok_display"],
                headroom,
                n["price_label"],
                f"{n['runtime']} · {n['note']}",
            ]
        )
    return rows


def _render_cta_html(result: dict[str, Any]) -> str:
    tco_url = html.escape(result["links"]["tco_calculator_url"], quote=True)
    vram_url = html.escape(result["links"]["vram_checker_url"], quote=True)
    repo_label = html.escape(result["model"]["repo_id"])
    return (
        '<div class="nb-banner">'
        f"<strong>Next Step for {repo_label}:</strong> Compare 24-month API vs On-Demand Cloud GPU vs Local Mini-PC "
        "break-even TCO and copy production Docker / Ollama blueprints (100% ad-free engineering tool on NodeBudget)."
        '<div class="nb-cta-row">'
        f'<a class="nb-cta-btn" href="{tco_url}" target="_blank" rel="noopener">'
        "Open 24-Month TCO &amp; Docker Blueprints on NodeBudget &#8599;</a>"
        f'<a class="nb-cta-btn secondary" href="{vram_url}" target="_blank" rel="noopener">'
        "Open Full Mini-PC VRAM Checker &#8599;</a>"
        "</div>"
        "</div>"
    )


def run_hf_lookup(
    repo_id: str,
    weight_quant: str,
    kv_quant: str,
    context_k: int,
) -> tuple[str, list[list[str]], str, str, dict[str, Any]]:
    """Gradio UI handler for Tab 1 (live Hugging Face repo lookup)."""
    res = evaluate_hf_model_vram(
        repo_id=repo_id,
        weight_quant=weight_quant,
        kv_quant=kv_quant,
        context_k=int(context_k),
    )
    return (
        _render_summary_md(res),
        _render_table_rows(res),
        res["ollama_snippet"],
        _render_cta_html(res),
        res,
    )


def run_custom_spec(
    model_name: str,
    params_b: float,
    active_params_b: float,
    num_hidden_layers: int,
    num_key_value_heads: int,
    num_attention_heads: int,
    hidden_size: int,
    head_dim: int,
    weight_quant: str,
    kv_quant: str,
    context_k: int,
) -> tuple[str, list[list[str]], str, str, dict[str, Any]]:
    """Gradio UI handler for Tab 2 (custom Dense / MoE architecture)."""
    spec = build_custom_spec(
        name=model_name,
        params_b=params_b,
        active_params_b=active_params_b,
        num_hidden_layers=num_hidden_layers,
        num_key_value_heads=num_key_value_heads,
        num_attention_heads=num_attention_heads,
        hidden_size=hidden_size,
        head_dim=head_dim,
    )
    res = evaluate_vram(
        spec,
        weight_quant=weight_quant,
        kv_quant=kv_quant,
        context_k=int(context_k),
    )
    return (
        _render_summary_md(res),
        _render_table_rows(res),
        res["ollama_snippet"],
        _render_cta_html(res),
        res,
    )


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application (supports native Gradio MCP server)."""
    initial = evaluate_hf_model_vram("Qwen/Qwen2.5-Coder-32B-Instruct", "Q4_K_M", "Q8_0", 32)
    quant_choices = list(WEIGHT_QUANTS.keys())
    kv_choices = list(KV_QUANTS.keys())

    with gr.Blocks(title="NodeBudget Live HF VRAM & Hardware Fit Checker", css=CUSTOM_CSS) as demo:
        gr.Markdown(
            "# NodeBudget Live Hugging Face VRAM & Hardware Fit Checker\n"
            "Inspect **any Hugging Face model ID** using its real `config.json` "
            "(`num_hidden_layers`, `num_key_value_heads`, `hidden_size`, `head_dim`) to compute exact "
            "**weight GB + GQA/MLA KV-cache GB** and realistic `tok/s` across 7 mini-PC, Apple Silicon, "
            "Strix Halo, DGX Spark, and cloud GPU nodes.\n\n"
            "Built by [NodeBudget](https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/) · "
            "100% open math · Zero affiliate links · MCP-ready."
        )

        with gr.Tabs():
            with gr.Tab("1. Hugging Face Model ID (Live config.json)"):
                with gr.Row():
                    repo_input = gr.Textbox(
                        label="Hugging Face Repo ID or Model URL",
                        value="Qwen/Qwen2.5-Coder-32B-Instruct",
                        placeholder="e.g. Qwen/Qwen2.5-Coder-32B-Instruct or meta-llama/Llama-3.3-70B-Instruct",
                        scale=3,
                    )
                    quant_input = gr.Dropdown(
                        label="Weight Quantization",
                        choices=quant_choices,
                        value="Q4_K_M",
                        scale=1,
                    )
                    kv_input = gr.Radio(
                        label="KV-Cache Quant",
                        choices=kv_choices,
                        value="Q8_0",
                        scale=1,
                    )
                ctx_input = gr.Slider(
                    label="Context Window (k tokens · 1k = 1,024)",
                    minimum=4,
                    maximum=128,
                    step=4,
                    value=32,
                )
                run_hf_btn = gr.Button("Analyze Live config.json & Hardware Fit", variant="primary")

                gr.Examples(
                    examples=SAMPLE_MODELS,
                    inputs=[repo_input, quant_input, kv_input, ctx_input],
                    label="Quick Presets (Dense & MoE Coding Models)",
                )

            with gr.Tab("2. Custom Dense / MoE Specs"):
                with gr.Row():
                    c_name = gr.Textbox(label="Model Label", value="custom/coder-122b-moe")
                    c_params = gr.Number(label="Total Params (B)", value=122.0, minimum=0.5, maximum=1000.0)
                    c_active = gr.Number(label="Active Params (B)", value=11.5, minimum=0.5, maximum=1000.0)
                with gr.Row():
                    c_layers = gr.Number(label="Hidden Layers (num_hidden_layers)", value=64, precision=0, minimum=1)
                    c_kv_heads = gr.Number(label="KV Heads (num_key_value_heads)", value=8, precision=0, minimum=1)
                    c_q_heads = gr.Number(label="Query Heads (num_attention_heads)", value=64, precision=0, minimum=1)
                    c_hidden = gr.Number(label="Hidden Size (hidden_size)", value=5120, precision=0, minimum=64)
                    c_head_dim = gr.Number(label="Head Dim (head_dim, 0 = auto)", value=128, precision=0, minimum=0)
                with gr.Row():
                    c_quant = gr.Dropdown(label="Weight Quantization", choices=quant_choices, value="Q4_K_M")
                    c_kv = gr.Radio(label="KV-Cache Quant", choices=kv_choices, value="Q8_0")
                    c_ctx = gr.Slider(label="Context Window (k)", minimum=4, maximum=128, step=4, value=32)
                run_custom_btn = gr.Button("Calculate Custom Architecture Fit", variant="primary")

        summary_md = gr.Markdown(value=_render_summary_md(initial))
        matrix_df = gr.Dataframe(
            headers=TABLE_HEADERS,
            value=_render_table_rows(initial),
            interactive=False,
            wrap=True,
            label="7-Node Local Mini-PC vs Workstation vs Cloud GPU Fit Matrix",
        )
        cta_html = gr.HTML(value=_render_cta_html(initial))

        with gr.Accordion("Ollama / llama.cpp Runtime Flags & Structured JSON (MCP Output)", open=False):
            snippet_code = gr.Code(
                value=initial["ollama_snippet"],
                language="shell",
                label="Copy-Paste Runtime Environment",
            )
            raw_json = gr.JSON(value=initial, label="Structured JSON Payload")

        outputs = [summary_md, matrix_df, snippet_code, cta_html, raw_json]

        run_hf_btn.click(
            fn=run_hf_lookup,
            inputs=[repo_input, quant_input, kv_input, ctx_input],
            outputs=outputs,
            api_name="check_hf_model_vram",
        )
        run_custom_btn.click(
            fn=run_custom_spec,
            inputs=[
                c_name,
                c_params,
                c_active,
                c_layers,
                c_kv_heads,
                c_q_heads,
                c_hidden,
                c_head_dim,
                c_quant,
                c_kv,
                c_ctx,
            ],
            outputs=outputs,
            api_name="check_custom_model_vram",
        )

        # Register clean typed MCP API endpoint if supported by installed Gradio version
        if hasattr(gr, "api"):
            gr.api(evaluate_hf_model_vram, api_name="evaluate_hf_model_vram")

    return demo


def launch_space() -> None:
    """Launch the Space with automatic MCP Server support on Gradio >= 5.28."""
    demo = build_demo()
    launch_kwargs: dict[str, Any] = {}
    want_mcp = os.environ.get("GRADIO_MCP_SERVER", "true").lower() not in ("0", "false", "no")
    if want_mcp and "mcp_server" in inspect.signature(demo.launch).parameters:
        launch_kwargs["mcp_server"] = True
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    launch_space()
