"""Static hardware node specifications, quantization tables, and offline model presets.

Used by `vram_engine.py` for zero-dependency VRAM and decode throughput modeling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

WEIGHT_QUANTS: dict[str, dict[str, Any]] = {
    "Q4_K_M": {
        "id": "q4_k_m",
        "label": "Q4_K_M (~4.85 bpw · Best Balance)",
        "bytes_per_param": 0.61,
    },
    "Q5_K_M": {
        "id": "q6_k",
        "label": "Q5_K_M (~5.68 bpw · Balanced+)",
        "bytes_per_param": 0.71,
    },
    "Q6_K": {
        "id": "q6_k",
        "label": "Q6_K (~6.56 bpw · Near-Lossless)",
        "bytes_per_param": 0.82,
    },
    "Q8_0": {
        "id": "q8_0",
        "label": "Q8_0 (~8.50 bpw · High Precision)",
        "bytes_per_param": 1.0625,
    },
    "FP16": {
        "id": "fp16",
        "label": "FP16 / BF16 (16.0 bpw · Reference)",
        "bytes_per_param": 2.0,
    },
}

# Exact GGML block byte sizes per KV element:
# - FP16: 2.0 bytes/elem
# - Q8_0: 34 bytes per 32-element block = 1.0625 bytes/elem
# - Q4_0: 18 bytes per 32-element block = 0.5625 bytes/elem
KV_QUANTS: dict[str, dict[str, Any]] = {
    "FP16": {"id": "f16", "label": "FP16 (2.00 B/elem · Default)", "bytes_per_elem": 2.0},
    "Q8_0": {"id": "q8_0", "label": "Q8_0 (1.06 B/elem · FlashAttn)", "bytes_per_elem": 1.0625},
    "Q4_0": {"id": "q4_0", "label": "Q4_0 (0.56 B/elem · Max Context)", "bytes_per_elem": 0.5625},
}


@dataclass(frozen=True)
class HardwareNode:
    id: str
    name: str
    price_label: str
    total_mem_gb: float
    usable_vram_gb: float
    bandwidth_gb_s: float
    eff_factor: float
    runtime: str
    is_cloud_gpu: bool = False


HARDWARE_NODES: tuple[HardwareNode, ...] = (
    HardwareNode(
        id="beelink_eq14",
        name="Beelink EQ14 (Intel N150 · 16 GB)",
        price_label="~$199 once",
        total_mem_gb=16.0,
        usable_vram_gb=12.0,
        bandwidth_gb_s=38.0,
        eff_factor=0.42,
        runtime="CPU llama.cpp (DDR4)",
        is_cloud_gpu=False,
    ),
    HardwareNode(
        id="mac_mini_m4_pro",
        name="Mac mini M4 Pro (48 GB)",
        price_label="~$1,999 once",
        total_mem_gb=48.0,
        usable_vram_gb=37.0,
        bandwidth_gb_s=273.0,
        eff_factor=0.72,
        runtime="macOS MLX (14W idle)",
        is_cloud_gpu=False,
    ),
    HardwareNode(
        id="strix_halo_128",
        name="Strix Halo 128GB (GMKtec EVO-X2)",
        price_label="~$2,199 once",
        total_mem_gb=128.0,
        usable_vram_gb=96.0,
        bandwidth_gb_s=256.0,
        eff_factor=0.68,
        runtime="Linux ROCm / Vulkan",
        is_cloud_gpu=False,
    ),
    HardwareNode(
        id="mac_studio_m4_max",
        name="Mac Studio M4 Max (128 GB)",
        price_label="~$3,499 once",
        total_mem_gb=128.0,
        usable_vram_gb=96.0,
        bandwidth_gb_s=546.0,
        eff_factor=0.74,
        runtime="macOS MLX (546 GB/s)",
        is_cloud_gpu=False,
    ),
    HardwareNode(
        id="dgx_spark_128",
        name="DGX Spark (128 GB GB10)",
        price_label="~$6,950 once",
        total_mem_gb=128.0,
        usable_vram_gb=118.0,
        bandwidth_gb_s=273.0,
        eff_factor=0.76,
        runtime="DGX OS CUDA / TRT-LLM",
        is_cloud_gpu=False,
    ),
    HardwareNode(
        id="cloud_rtx5090",
        name="Cloud RTX 5090 (32 GB)",
        price_label="~$0.55/hr",
        total_mem_gb=32.0,
        usable_vram_gb=31.0,
        bandwidth_gb_s=1792.0,
        eff_factor=0.65,
        runtime="vLLM / SGLang (GDDR7)",
        is_cloud_gpu=True,
    ),
    HardwareNode(
        id="cloud_l40s",
        name="Cloud L40S (48 GB)",
        price_label="~$0.85/hr",
        total_mem_gb=48.0,
        usable_vram_gb=46.0,
        bandwidth_gb_s=864.0,
        eff_factor=0.68,
        runtime="vLLM / SGLang (GDDR6)",
        is_cloud_gpu=True,
    ),
)

# Curated offline/gated fallback configs (exact published HF architecture specs)
PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": {
        "model_type": "qwen2",
        "num_hidden_layers": 28,
        "num_key_value_heads": 4,
        "num_attention_heads": 28,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "vocab_size": 152064,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": False,
    },
    "Qwen/Qwen2.5-14B-Instruct": {
        "model_type": "qwen2",
        "num_hidden_layers": 48,
        "num_key_value_heads": 8,
        "num_attention_heads": 40,
        "hidden_size": 5120,
        "intermediate_size": 13824,
        "vocab_size": 152064,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": False,
    },
    "Qwen/Qwen2.5-Coder-32B-Instruct": {
        "model_type": "qwen2",
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "num_attention_heads": 40,
        "hidden_size": 5120,
        "intermediate_size": 27648,
        "vocab_size": 152064,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": False,
    },
    "Qwen/Qwen3-30B-A3B": {
        "model_type": "qwen3_moe",
        "num_hidden_layers": 48,
        "num_key_value_heads": 4,
        "num_attention_heads": 32,
        "hidden_size": 2048,
        "head_dim": 128,
        "intermediate_size": 6144,
        "moe_intermediate_size": 768,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": False,
    },
    "meta-llama/Llama-3.3-70B-Instruct": {
        "model_type": "llama",
        "num_hidden_layers": 80,
        "num_key_value_heads": 8,
        "num_attention_heads": 64,
        "hidden_size": 8192,
        "intermediate_size": 28672,
        "vocab_size": 128256,
        "max_position_embeddings": 131072,
        "tie_word_embeddings": False,
    },
    "Qwen/Qwen2.5-72B-Instruct": {
        "model_type": "qwen2",
        "num_hidden_layers": 80,
        "num_key_value_heads": 8,
        "num_attention_heads": 64,
        "hidden_size": 8192,
        "intermediate_size": 29568,
        "vocab_size": 152064,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": False,
    },
    "mistralai/Mixtral-8x7B-Instruct-v0.1": {
        "model_type": "mixtral",
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "num_attention_heads": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 32000,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": False,
    },
    "Qwen/Qwen3-235B-A22B": {
        "model_type": "qwen3_moe",
        "num_hidden_layers": 94,
        "num_key_value_heads": 4,
        "num_attention_heads": 64,
        "hidden_size": 4096,
        "head_dim": 128,
        "intermediate_size": 12288,
        "moe_intermediate_size": 1536,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": False,
    },
}

PRESET_LOWER: dict[str, tuple[str, dict[str, Any]]] = {
    k.lower(): (k, v) for k, v in PRESET_CONFIGS.items()
}
