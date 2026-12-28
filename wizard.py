"""Shared hardware recommendations, Strata/file discovery, and Easy Setup Wizard backend.

Both `app.py` (Web UI + API) and `setup.py` (first-run Tkinter/CLI wizard) import this
module so hardware recommendations, Strata setup, profile presets, and model-card creation
always stay in sync.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any


RECOMMENDED_LINKS = {
    "llama_cpp_releases": "https://github.com/ggml-org/llama.cpp/releases",
    "strata_releases": "https://github.com/Niko1221/Strata",
    "prismml_fork": "https://huggingface.co/prism-ml",
    "hf_trending_gguf": "https://huggingface.co/models?library=gguf&pipeline_tag=text-generation&sort=trending",
    "qwen4_gsq_rco": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    "qwen4_unsloth": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF",
    "bonsai_2_5": "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
    "muse_glimmer_1_5": "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF",
    "gemma4_26b_a4b": "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF",
    "ornith_1_5_9b": "https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF",
}

QWEN4_STRATA_DEFAULTS = {
    "kv": "int8",
    "kv_resident": 16384,
    "prefill": 4096,
    "vram_reserve_mib": 512,
    "expert_cache": "auto",
}

QWEN4_INSTRUCT_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repeat_penalty": 1.0,
}

QWEN4_THINKING_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}

QWEN4_FILES = [
    {
        "role": "model",
        "label": "Main model shard (IQ3_XXS)",
        "filename": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "size_gb": 15.5,
        "required": True,
        "url": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    },
    {
        "role": "ple",
        "label": "N-gram table (--ple, keep on SSD)",
        "filename": "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        "size_gb": 41.0,
        "required": True,
        "url": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        "note": "Must live on an SSD (memory-mapped on demand). A smaller Q8_0 n-gram file also exists in the same repo (not benchmarked here).",
    },
    {
        "role": "mmproj",
        "label": "Vision projector (optional, for pictures)",
        "filename": "mmproj-BF16.gguf",
        "size_gb": 0.9,
        "required": False,
        "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf",
    },
]


def _qwen4_primary_pick(
    *,
    quant: str,
    disk_gb_llama: float,
    disk_gb_strata: float,
    has_nvidia: bool,
    measured: bool,
    speed_summary: str,
    speed_basis: str,
    why: str,
    url: str = RECOMMENDED_LINKS["qwen4_gsq_rco"],
) -> dict[str, Any]:
    recommended_engine = "strata" if has_nvidia else "llama.cpp"
    return {
        "id": "qwen4-35b-a3b-gsq-rco",
        "model": "Qwen 4 35B A3B GSQ-RCO",
        "family": "Qwen 4",
        "quant": quant,
        "preset_id": "qwen4-35b-a3b",
        "url": url,
        "why": why,
        "supports_strata": True,
        "recommended_engine": recommended_engine,
        "strata_family": "qwen4-35b-a3b",
        "strata_model": "gsq-rco-iq3_xxs",
        "disk_gb_llama": disk_gb_llama,
        "disk_gb_strata": disk_gb_strata,
        "disk_gb": disk_gb_strata if recommended_engine == "strata" else disk_gb_llama,
        "min_ram_gb": 24,
        "expected_speed": speed_summary,
        "evidence": "measured" if measured else "estimated",
        "speed_basis": speed_basis,
        "files": list(QWEN4_FILES),
    }


def recommend_hardware_picks(
    vram_mib: int | None,
    ram_mib: int | None,
    *,
    has_nvidia: bool | None = None,
    disk_free_gib: float | None = None,
) -> dict[str, Any]:
    """Single source of truth for hardware-tier model recommendations.

    Every recommendation explicitly flags whether its speed figure was measured on
    real hardware or estimated from architecture and memory bandwidth.
    """
    vram_gib = (vram_mib or 0) / 1024.0
    ram_gib = (ram_mib or 0) / 1024.0
    nvidia_capable = bool(has_nvidia) if has_nvidia is not None else (vram_gib >= 6.5)

    if vram_gib >= 20:
        tier = "High VRAM (20+ GB)"
        primary = _qwen4_primary_pick(
            quant="UD-Q4_K_XL or GSQ-RCO IQ3_XXS",
            disk_gb_llama=57.5,
            disk_gb_strata=75.0,
            has_nvidia=nvidia_capable,
            measured=False,
            speed_summary="Estimated ~90–140+ tok/s on Strata or ~45–80+ tok/s on llama.cpp",
            speed_basis="Estimated from 24 GB VRAM bandwidth and 3B active MoE parameters",
            why="Best overall coding and general reasoning MoE; 24+ GB VRAM keeps almost everything on GPU with generous 64K–128K context.",
            url=RECOMMENDED_LINKS["qwen4_unsloth"],
        )
        starter_picks = [
            {
                "use_case": "Best overall MoE (Recommended)",
                "model": "Qwen 4 35B A3B",
                "quant": "UD-Q4_K_XL (llama.cpp) or GSQ-RCO IQ3_XXS (Strata)",
                "engine": "Strata or llama.cpp v1.1.1+",
                "disk_gb": 57.5,
                "expected_speed": "Estimated ~45–140 tok/s",
                "evidence": "estimated",
                "url": RECOMMENDED_LINKS["qwen4_unsloth"],
                "notes": "3B active params; enable MTP when VRAM headroom allows. Use SSD for GSQ-RCO n-gram table.",
            },
            {
                "use_case": "Dense 30B agentic coder (Full GPU + optional DFlash-2)",
                "model": "Meta Muse Glimmer 1.5 30B",
                "quant": "INT4 Q4_K (~17.4 GB) + optional DFlash-2 draft (~1.9 GB)",
                "engine": "llama.cpp or Strata",
                "disk_gb": 19.5,
                "expected_speed": "Estimated ~35–55 tok/s plain; ~100–140+ tok/s with DFlash-2 draft on code",
                "evidence": "estimated",
                "url": RECOMMENDED_LINKS["muse_glimmer_1_5"],
                "notes": "Fits completely in 24 GB VRAM with long context and no SSD n-gram table; set reasoning effort to medium for faster coding.",
            },
            {
                "use_case": "Dense 27B all-rounder (Full GPU)",
                "model": "Qwen 3.8 27B",
                "quant": "Q4_K_M or IQ4_XS (~16–18 GB)",
                "engine": "llama.cpp",
                "disk_gb": 17.5,
                "expected_speed": "Estimated ~35–55 tok/s",
                "evidence": "estimated",
                "url": RECOMMENDED_LINKS["hf_trending_gguf"],
                "notes": "Fits completely in 24 GB VRAM with 64K+ context and no SSD n-gram table needed.",
            },
        ]
    elif vram_gib >= 11:
        tier = "Mid-High VRAM (11–19 GB)"
        if ram_gib >= 24:
            primary = _qwen4_primary_pick(
                quant="IQ3_XXS (GSQ-RCO)",
                disk_gb_llama=57.5,
                disk_gb_strata=75.0,
                has_nvidia=nvidia_capable,
                measured=True,
                speed_summary="Measured 100.8 tok/s decode / 1,739 prefill at 128K on Strata (8 GB RTX 3060 Ti); 23–26 tok/s on llama.cpp",
                speed_basis="Measured on RTX 3060 Ti 8 GB + 32 GB RAM; 12–16 GB VRAM gives extra headroom",
                why="Top coding & reasoning MoE with 128K context. On NVIDIA GPUs, Strata with MTP runs 3–4x faster than llama.cpp; llama.cpp v1.1.1+ works cleanly as a fallback.",
            )
            starter_picks = [
                {
                    "use_case": "Best coding & reasoning (Recommended)",
                    "model": "Qwen 4 35B A3B GSQ-RCO",
                    "quant": "IQ3_XXS + BF16 --ple (Strata MTP or llama.cpp)",
                    "engine": "Strata (optional) or llama.cpp v1.1.1+",
                    "disk_gb": 75.0 if nvidia_capable else 57.5,
                    "expected_speed": "Measured 100.8 tok/s on Strata (128K); 23–26 tok/s on llama.cpp (64K)",
                    "evidence": "measured",
                    "url": RECOMMENDED_LINKS["qwen4_gsq_rco"],
                    "notes": "Needs ~57 GB SSD (~75 GB with Strata prepared files). On llama.cpp use batch/ubatch 2048, MTP off.",
                },
                {
                    "use_case": "Dense 30B coder (12–16 GB full-GPU fit)",
                    "model": "Meta Muse Glimmer 1.5 30B",
                    "quant": "IQ3_XXS (~11 GB on 12 GB) or IQ3_S (~13 GB on 16 GB)",
                    "engine": "llama.cpp or Strata (16 GB+ for DFlash-2 draft)",
                    "disk_gb": 13.0,
                    "expected_speed": "Estimated ~20–35 tok/s plain; faster with ngram-mod (12 GB) or DFlash-2 (16 GB)",
                    "evidence": "estimated",
                    "url": RECOMMENDED_LINKS["muse_glimmer_1_5"],
                    "notes": "No 41 GB n-gram table needed. Avoid DFlash-2 draft on 12 GB cards (spills to RAM); use --spec-type ngram-mod instead.",
                },
                {
                    "use_case": "Lighter MoE alternative (less disk)",
                    "model": "Gemma 4 26B A4B",
                    "quant": "UD-IQ4_XS (~13.6 GB)",
                    "engine": "llama.cpp",
                    "disk_gb": 14.0,
                    "expected_speed": "Estimated ~25–45 tok/s",
                    "evidence": "estimated",
                    "url": RECOMMENDED_LINKS["gemma4_26b_a4b"],
                    "notes": "Good writing, general assistant and science Q&A without a 41 GB n-gram file; weaker on agentic coding than Qwen 4.",
                },
            ]
        else:
            primary = {
                "id": "gemma-4-26b-a4b",
                "model": "Gemma 4 26B A4B",
                "family": "Gemma 4",
                "quant": "UD-IQ4_XS",
                "preset_id": "gemma4-26b-a4b",
                "url": RECOMMENDED_LINKS["gemma4_26b_a4b"],
                "why": "Fits 16 GB VRAM or light RAM offload when system RAM is under 24 GB.",
                "supports_strata": False,
                "recommended_engine": "llama.cpp",
                "disk_gb_llama": 14.0,
                "disk_gb_strata": 14.0,
                "disk_gb": 14.0,
                "min_ram_gb": 16,
                "expected_speed": "Estimated ~25–45 tok/s",
                "evidence": "estimated",
                "speed_basis": "Estimated for 4B active MoE on 12–16 GB VRAM",
                "files": [],
            }
            starter_picks = [
                {
                    "use_case": "Best fit for 12–16 GB VRAM (< 24 GB RAM)",
                    "model": "Gemma 4 26B A4B",
                    "quant": "UD-IQ4_XS (~13.6 GB)",
                    "engine": "llama.cpp",
                    "disk_gb": 14.0,
                    "expected_speed": "Estimated ~25–45 tok/s",
                    "evidence": "estimated",
                    "url": RECOMMENDED_LINKS["gemma4_26b_a4b"],
                    "notes": "4B active params; fits 16 GB VRAM or spills lightly on 12 GB.",
                },
                {
                    "use_case": "Fast full-GPU 9B",
                    "model": "Ornith 1.5 9B",
                    "quant": "Q4_K_M (~5.8 GB)",
                    "engine": "llama.cpp",
                    "disk_gb": 6.7,
                    "expected_speed": "Measured 68 tok/s decode / 2,300 prefill on 8 GB RTX 3060 Ti",
                    "evidence": "measured",
                    "url": RECOMMENDED_LINKS["ornith_1_5_9b"],
                    "notes": "Fits completely in VRAM with generous 64K–128K context.",
                },
            ]
    elif vram_gib >= 6.5 and ram_gib >= 24:
        tier = "8 GB VRAM + 24–32+ GB RAM"
        primary = _qwen4_primary_pick(
            quant="IQ3_XXS (GSQ-RCO)",
            disk_gb_llama=57.5,
            disk_gb_strata=75.0,
            has_nvidia=nvidia_capable,
            measured=True,
            speed_summary=(
                "Measured 100.8 tok/s decode / 1,739 prefill at 128K on Strata (~7.4 GB VRAM, 12–14 GB RAM); "
                "23–26 tok/s decode / 1,060–1,190 prefill at 64K on llama.cpp"
            ),
            speed_basis="Measured on RTX 3060 Ti 8 GB + 32 GB RAM",
            why=(
                "Far stronger comprehension and coding quality than 4B–9B models on 8 GB VRAM. "
                "With Strata + MTP on NVIDIA, it runs at ~100 tok/s with 128K context; on stock llama.cpp v1.1.1+ "
                "it still runs cleanly at 23–26 tok/s (64K f16 or 128K q8_0)."
            ),
        )
        starter_picks = [
            {
                "use_case": "Best overall for 8 GB VRAM + 32 GB RAM (Recommended)",
                "model": "Qwen 4 35B A3B GSQ-RCO",
                "quant": "IQ3_XXS + BF16 --ple (Strata MTP or llama.cpp)",
                "engine": "Strata (optional, NVIDIA) or llama.cpp v1.1.1+",
                "disk_gb": 75.0 if nvidia_capable else 57.5,
                "expected_speed": "Measured 100.8 tok/s on Strata (128K MTP); 23–26 tok/s on llama.cpp (64K)",
                "evidence": "measured",
                "url": RECOMMENDED_LINKS["qwen4_gsq_rco"],
                "notes": (
                    "Needs ~57 GB free on SSD (~75 GB with Strata prepared files). "
                    "Strata default: Instruct 128K (MTP). llama.cpp: batch/ubatch 2048, fit on, MTP off."
                ),
            },
            {
                "use_case": "Smaller-disk MoE alternative (writing & general chat)",
                "model": "Gemma 4 26B A4B",
                "quant": "UD-IQ4_XS (~13.6 GB)",
                "engine": "llama.cpp",
                "disk_gb": 14.0,
                "expected_speed": "Estimated ~15–25 tok/s (MoE RAM offload)",
                "evidence": "estimated",
                "url": RECOMMENDED_LINKS["gemma4_26b_a4b"],
                "notes": "No 41 GB n-gram shard needed; good prose and general Q&A, weaker at multi-file coding than Qwen 4.",
            },
            {
                "use_case": "Full-GPU 27B without RAM offload (PrismML fork)",
                "model": "Ternary Bonsai 2.5 27B",
                "quant": "PTQ1_0 (~6.0 GB, non-MTP)",
                "engine": "PrismML llama.cpp fork",
                "disk_gb": 6.0,
                "expected_speed": "Estimated ~30–35 tok/s at 32K q8_0 (Bonsai 2 measured 32.9 tok/s at 32K f16; Bonsai 2.5 not yet GPU-tested here)",
                "evidence": "estimated",
                "url": RECOMMENDED_LINKS["bonsai_2_5"],
                "notes": "Fits inside 8 GB VRAM with gpu_layers 99, fit off, batch 512/256, min_p 0.0, 32K q8_0 KV.",
            },
        ]
    elif vram_gib >= 6.5:
        tier = "8 GB VRAM class (< 24 GB RAM)"
        primary = {
            "id": "ornith-1-5-9b",
            "model": "Ornith 1.5 9B",
            "family": "Ornith",
            "quant": "Q4_K_M",
            "preset_id": "ornith-1-5-9b",
            "url": RECOMMENDED_LINKS["ornith_1_5_9b"],
            "why": "Fits 100% inside 8 GB VRAM on standard llama.cpp without needing 32 GB RAM or a custom fork.",
            "supports_strata": False,
            "recommended_engine": "llama.cpp",
            "disk_gb_llama": 5.8,
            "disk_gb_strata": 5.8,
            "disk_gb": 5.8,
            "min_ram_gb": 16,
            "expected_speed": "Measured 68 tok/s decode / 2,300 prefill at 64K q8_0 (-ngl 99 --fit off)",
            "evidence": "measured",
            "speed_basis": "Measured on RTX 3060 Ti 8 GB (~7.0 GB total VRAM)",
            "files": [],
        }
        starter_picks = [
            {
                "use_case": "Fast full-GPU 9B on stock llama.cpp (Recommended)",
                "model": "Ornith 1.5 9B",
                "quant": "Q4_K_M (~5.8 GB)",
                "engine": "llama.cpp",
                "disk_gb": 5.8,
                "expected_speed": "Measured 68 tok/s decode / 2,300 prefill (64K q8_0)",
                "evidence": "measured",
                "url": RECOMMENDED_LINKS["ornith_1_5_9b"],
                "notes": "Use gpu_layers 99, fit off, 64K q8_0 KV (~1.2 GB VRAM spare). Upgrade RAM to 32 GB to unlock Qwen 4 35B A3B.",
            },
            {
                "use_case": "Full-GPU 27B agentic option (PrismML fork)",
                "model": "Ternary Bonsai 2.5 27B",
                "quant": "PTQ1_0 (~6.0 GB, non-MTP)",
                "engine": "PrismML llama.cpp fork",
                "disk_gb": 6.0,
                "expected_speed": "Estimated ~30–35 tok/s at 32K q8_0 (not yet GPU-tested here)",
                "evidence": "estimated",
                "url": RECOMMENDED_LINKS["bonsai_2_5"],
                "notes": "Needs PrismML llama.cpp fork; use gpu_layers 99, fit off, batch 512/256, min_p 0.0, 32K q8_0 KV.",
            },
        ]
    elif vram_gib >= 3.5:
        tier = "Entry GPU (4–6 GB VRAM)"
        primary = {
            "id": "minicpm5-2b",
            "model": "MiniCPM5 2B / Qwen 3.5 4B",
            "family": "MiniCPM5",
            "quant": "Q8_0 (2B) or Q4_K_M (4B)",
            "preset_id": "minicpm5-2b",
            "url": RECOMMENDED_LINKS["hf_trending_gguf"],
            "why": "Stays completely inside 4–6 GB VRAM with room for 32K context.",
            "supports_strata": False,
            "recommended_engine": "llama.cpp",
            "disk_gb_llama": 2.7,
            "disk_gb_strata": 2.7,
            "disk_gb": 2.7,
            "min_ram_gb": 8,
            "expected_speed": "Measured 107–119 tok/s for MiniCPM5 2B Q8_0 (+3.8 GB VRAM on RTX 3060 Ti); 4B Q4_K_M estimated ~55–85 tok/s",
            "evidence": "measured",
            "speed_basis": "MiniCPM5 2B measured on RTX 3060 Ti; 4B class estimated",
            "files": [],
        }
        starter_picks = [
            {
                "use_case": "Fast compact model (Full GPU)",
                "model": "MiniCPM5 2B / Qwen 3.5 4B",
                "quant": "Q8_0 (2.7 GB) or Q4_K_M (~2.8 GB)",
                "engine": "llama.cpp",
                "disk_gb": 2.8,
                "expected_speed": "Measured 107–119 tok/s (MiniCPM5 2B on 3060 Ti); 4B estimated ~55–85 tok/s",
                "evidence": "measured",
                "url": RECOMMENDED_LINKS["hf_trending_gguf"],
                "notes": "Keeps all layers inside 4–6 GB VRAM. For MiniCPM5 2B keep min_p 0 and top_k 0.",
            },
            {
                "use_case": "Ultra-fast tiny utility (1.7B)",
                "model": "LFM3 1.7B",
                "quant": "Q8_0 (1.85 GB)",
                "engine": "llama.cpp",
                "disk_gb": 1.9,
                "expected_speed": "Measured 160–169 tok/s (+2.3 GB VRAM at 32K on RTX 3060 Ti)",
                "evidence": "measured",
                "url": RECOMMENDED_LINKS["hf_trending_gguf"],
                "notes": "Tiny KV footprint (12 KiB/token), supports up to 256K context in ~4.2 GB VRAM with q8_0 KV.",
            },
        ]
    else:
        tier = "CPU / System RAM only"
        if ram_gib >= 30:
            primary = _qwen4_primary_pick(
                quant="IQ3_XXS (GSQ-RCO)",
                disk_gb_llama=57.5,
                disk_gb_strata=57.5,
                has_nvidia=False,
                measured=False,
                speed_summary="Estimated ~8–15 tok/s decode on CPU (prefill is slower without GPU)",
                speed_basis="Estimated for 3B active MoE on desktop DDR4/DDR5 CPU",
                why="Only 3B active parameters per token make Qwen 4 35B A3B usable even on 32+ GB CPU-only machines (with SSD for the n-gram file).",
            )
            primary["supports_strata"] = False
            primary["recommended_engine"] = "llama.cpp"
        else:
            primary = {
                "id": "lfm3-1-7b",
                "model": "LFM3 1.7B / MiniCPM5 2B",
                "family": "LFM3",
                "quant": "Q8_0 or Q4_K_M",
                "preset_id": "lfm3-1-7b",
                "url": RECOMMENDED_LINKS["hf_trending_gguf"],
                "why": "Runs responsively on CPU with --device none when no dedicated GPU is present.",
                "supports_strata": False,
                "recommended_engine": "llama.cpp",
                "disk_gb_llama": 1.9,
                "disk_gb_strata": 1.9,
                "disk_gb": 1.9,
                "min_ram_gb": 8,
                "expected_speed": "Estimated ~20–45 tok/s on modern desktop CPU",
                "evidence": "estimated",
                "speed_basis": "Estimated for 1.7B–2B models on AVX2/AVX-512 CPU",
                "files": [],
            }
        starter_picks = [
            {
                "use_case": "Small fast CPU model",
                "model": "LFM3 1.7B / MiniCPM5 2B / Qwen 3.5 4B",
                "quant": "Q4_K_M or Q8_0",
                "engine": "llama.cpp (--device none)",
                "disk_gb": 2.8,
                "expected_speed": "Estimated ~15–45 tok/s on CPU",
                "evidence": "estimated",
                "url": RECOMMENDED_LINKS["hf_trending_gguf"],
                "notes": "Choose --device none in Setup when no GPU accelerator is available.",
            },
            {
                "use_case": "Small-active MoE on 32+ GB RAM",
                "model": "Qwen 4 35B A3B GSQ-RCO",
                "quant": "IQ3_XXS + --ple (32+ GB RAM + SSD)",
                "engine": "llama.cpp (--device none)",
                "disk_gb": 57.5,
                "expected_speed": "Estimated ~8–15 tok/s decode on CPU",
                "evidence": "estimated",
                "url": RECOMMENDED_LINKS["qwen4_gsq_rco"],
                "notes": "Only 3B active params per token, though prompt prefill is much slower without a GPU.",
            },
        ]

    disk_warning = None
    if disk_free_gib is not None and primary.get("disk_gb"):
        needed = float(primary["disk_gb"])
        if disk_free_gib < needed:
            disk_warning = (
                f"Low free disk space ({disk_free_gib:.1f} GiB free; "
                f"{primary['model']} needs about {needed:.0f} GB including companion files). "
                "Pick another drive, use llama.cpp without Strata prepared copies, or choose a smaller model."
            )

    return {
        "tier": tier,
        "vram_gib": round(vram_gib, 1),
        "ram_gib": round(ram_gib, 1),
        "has_nvidia": nvidia_capable,
        "disk_free_gib": round(disk_free_gib, 1) if disk_free_gib is not None else None,
        "disk_warning": disk_warning,
        "primary_pick": primary,
        "starter_picks": starter_picks,
        "links": dict(RECOMMENDED_LINKS),
    }


def sourcing_guide_data() -> dict[str, Any]:
    """Single source of truth for the Setup & Quant Guide links and companion-file help."""
    return {
        "runtimes": [
            {
                "name": "Official llama.cpp (Recommended baseline)",
                "url": RECOMMENDED_LINKS["llama_cpp_releases"],
                "summary": (
                    "Download the latest Windows prebuilt archive: win-cuda-12.4-x64 + cudart for NVIDIA GPUs, "
                    "win-vulkan-x64 for AMD/Intel GPUs, or win-cpu-x64 for CPU. Use v1.1.1 (b12977) or newer for Qwen 4, --ple, and MTP."
                ),
            },
            {
                "name": "Strata engine (Optional, MIT licence — 3–4x faster Qwen 4 on 8 GB GPUs)",
                "url": RECOMMENDED_LINKS["strata_releases"],
                "summary": (
                    "Optional high-speed engine for Qwen 4 35B A3B GSQ-RCO with MTP drafting (~100 tok/s measured on 8 GB RTX 3060 Ti + 32 GB RAM). "
                    "Install Strata, then point Launchpad's Setup Wizard at Strata's control folder (the folder with python\\python.exe and serve\\)."
                ),
            },
            {
                "name": "PrismML llama.cpp fork (Ternary models only)",
                "url": RECOMMENDED_LINKS["prismml_fork"],
                "summary": (
                    "Only needed for PTQ1_0 / PQ2_0 ternary models such as Ternary Bonsai 2.5 27B. "
                    "Extract to its own folder and add it in Setup so Launchpad switches builds per model card."
                ),
            },
        ],
        "model_sources": [
            {
                "name": "Qwen 4 35B A3B GSQ-RCO (Recommended for 8 GB VRAM + 32 GB RAM)",
                "url": RECOMMENDED_LINKS["qwen4_gsq_rco"],
                "summary": (
                    "Download Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf (15.5 GB) plus "
                    "ngram/Qwen4-35B-A3B-ngram-BF16.gguf (41 GB, keep on SSD). Optional vision projector: "
                    "mmproj-BF16.gguf (0.9 GB) from unsloth/Qwen4-35B-A3B-GGUF."
                ),
            },
            {
                "name": "Trending GGUF models on Hugging Face",
                "url": RECOMMENDED_LINKS["hf_trending_gguf"],
                "summary": (
                    "Browse current open-weight GGUF releases. Reputable publishers include Qwen, google, "
                    "unsloth, bartowski, ggml-org, prism-ml, and ISTA-DASLab."
                ),
            },
            {
                "name": "Ternary Bonsai 2.5 27B (Compact 6 GB full-GPU 27B)",
                "url": RECOMMENDED_LINKS["bonsai_2_5"],
                "summary": (
                    "Download Ternary-Bonsai-2.5-27B-PTQ1_0.gguf (6.0 GB, non-MTP recommended for 8 GB VRAM) "
                    "and run with the PrismML llama.cpp build."
                ),
            },
        ],
        "companion_files": [
            {
                "label": "Main model (.gguf)",
                "detail": "Required. If split across parts (-00001-of-0000N.gguf), keep all numbered shards together and pick part 00001.",
            },
            {
                "label": "N-gram / PLE shard (--ple)",
                "detail": "Required for Qwen 4 GSQ-RCO (ngram/Qwen4-35B-A3B-ngram-BF16.gguf, 41 GB). Keep on an SSD so it memory-maps fast without filling RAM.",
            },
            {
                "label": "Vision projector (mmproj-*.gguf)",
                "detail": "Optional. Download only if you want to send pictures to the model.",
            },
            {
                "label": "Strata prepared files (optional)",
                "detail": "Prepared once by Strata under its data folder: trunk40-*.gguf, expert-profile-*.bin, mtp-rt-* folder, and packs/<model> (with native_experts.txt and tokenizer/vocab.json). Adds ~17.4 GB on SSD.",
            },
        ],
    }


def detect_disk_space(path: str | Path | None = None) -> dict[str, Any]:
    """Return free/total GiB for the drive containing `path` (or current working directory)."""
    candidate = Path(str(path).strip().strip('"')).expanduser() if path else Path.cwd()
    probe = candidate
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            probe = Path.cwd()
            break
        probe = parent
    try:
        usage = shutil.disk_usage(probe)
        return {
            "path": str(probe),
            "drive": probe.anchor or str(probe),
            "free_bytes": usage.free,
            "total_bytes": usage.total,
            "free_gib": round(usage.free / (1024 ** 3), 2),
            "total_gib": round(usage.total / (1024 ** 3), 2),
        }
    except OSError:
        return {"path": str(probe), "drive": "", "free_bytes": None, "total_bytes": None, "free_gib": None, "total_gib": None}


def validate_strata_control_dir(raw_path: str | Path) -> Path:
    """Validate a Strata `control` folder (or its parent Strata install folder)."""
    text = str(raw_path or "").strip().strip('"')
    if not text:
        raise ValueError("Strata control folder path is empty")
    candidate = Path(text).expanduser().resolve()
    if (candidate / "control" / "serve").is_dir():
        candidate = candidate / "control"
    if not candidate.is_dir():
        raise FileNotFoundError(f"Strata folder not found: {candidate}")
    python_exe = candidate / "python" / ("python.exe" if os.name == "nt" else "python")
    if not python_exe.is_file():
        raise FileNotFoundError(f"Strata Python not found at {python_exe} (pick Strata's 'control' folder)")
    if not (candidate / "serve").is_dir():
        raise FileNotFoundError(f"Strata 'serve' package not found inside {candidate}")
    return candidate


def _strata_cli_path(control_dir: Path) -> Path | None:
    for rel in ("bin/strata.cmd", "bin/strata.bat", "bin/strata.exe", "bin/strata"):
        candidate = control_dir / rel
        if candidate.is_file():
            return candidate
    return None


def _read_strata_data_dir(control_dir: Path) -> str:
    """Best-effort read of Strata's configured data_dir without hardcoding any machine path."""
    candidates = [
        control_dir.parent / "app-settings.json",
        control_dir / "app-settings.json",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(Path(local_app) / "Strata" / "app-settings.json")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            data_dir = data.get("data_dir") or data.get("dataDir")
            if isinstance(data_dir, str) and data_dir.strip() and Path(data_dir.strip()).is_dir():
                return str(Path(data_dir.strip()).resolve())
    return ""


def _strata_install_configs_dir(override_dir: str | Path | None = None) -> Path | None:
    if override_dir:
        candidate = Path(str(override_dir)).expanduser()
        return candidate if candidate.is_dir() else None
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidate = Path(local_app) / "Strata" / "install"
        if candidate.is_dir():
            return candidate
    home_candidate = Path.home() / ".local" / "share" / "Strata" / "install"
    return home_candidate if home_candidate.is_dir() else None


def _parse_arg_value(args: list[Any], flag: str) -> str:
    if not isinstance(args, list):
        return ""
    for index, item in enumerate(args):
        if item == flag and index + 1 < len(args) and isinstance(args[index + 1], str):
            return args[index + 1].strip()
    return ""


def discover_strata_installed_models(
    *,
    install_dir: str | Path | None = None,
    existing_model_paths: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Discover models already prepared by Strata via its `install/strata-*.json` run configs."""
    cfg_dir = _strata_install_configs_dir(install_dir)
    if cfg_dir is None:
        return []
    existing_norm = {str(Path(p).resolve()).casefold() for p in (existing_model_paths or set()) if p}
    discovered: list[dict[str, Any]] = []
    for cfg_file in sorted(cfg_dir.glob("strata-*.json")):
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        args = data.get("args") or data.get("args_written") or []
        trunk_path = _parse_arg_value(args, "--native")
        pack_path = _parse_arg_value(args, "--pack")
        ple_path = _parse_arg_value(args, "--ple-gguf")
        expert_profile = _parse_arg_value(args, "--expert-profile")
        mtp_path = str(data.get("qwen4_mtp") or "").strip()
        mtp_spec = int(data.get("qwen4_mtp_spec") or 3) if str(data.get("qwen4_mtp_spec") or "").isdigit() else 3
        vision_cfg = data.get("vision") if isinstance(data.get("vision"), dict) else {}
        own_files = data.get("own_gguf_files") if isinstance(data.get("own_gguf_files"), dict) else {}
        mmproj_path = str(vision_cfg.get("mmproj") or own_files.get("mmproj") or "").strip()
        shard1 = str(own_files.get("shard1") or "").strip()
        model_path = shard1 if (shard1 and Path(shard1).is_file()) else trunk_path
        if not trunk_path or not pack_path:
            continue
        control_dir = str(data.get("cwd") or "").strip()
        model_name = str(data.get("model_name") or cfg_file.stem.removeprefix("strata-")).strip()
        title = str(data.get("shape_title") or "").strip()
        inferred_name, family, alias = _infer_model_name_and_family(Path(model_path).name if model_path else model_name)
        display_name = inferred_name if inferred_name else (title or model_name)
        quant = _infer_quant_label(Path(model_path).name if model_path else model_name)

        missing: list[str] = []
        if not Path(trunk_path).is_file():
            missing.append(f"trunk_path missing: {trunk_path}")
        if not _is_valid_pack_dir(Path(pack_path)):
            missing.append(f"pack_path invalid or missing: {pack_path}")
        if ple_path and not Path(ple_path).is_file():
            missing.append(f"ple_path missing: {ple_path}")
        if mmproj_path and not Path(mmproj_path).is_file():
            mmproj_path = ""
        if expert_profile and not Path(expert_profile).is_file():
            expert_profile = ""
        if mtp_path and not Path(mtp_path).is_dir():
            mtp_path = ""

        candidate_paths = {p for p in (model_path, trunk_path) if p and Path(p).exists()}
        already_registered = any(str(Path(p).resolve()).casefold() in existing_norm for p in candidate_paths)

        strata_block: dict[str, Any] = {
            "trunk_path": str(Path(trunk_path).resolve()) if Path(trunk_path).is_file() else trunk_path,
            "pack_path": str(Path(pack_path).resolve()) if Path(pack_path).is_dir() else pack_path,
            "model_name": model_name,
            "mtp_spec": mtp_spec,
        }
        if expert_profile:
            strata_block["expert_profile"] = str(Path(expert_profile).resolve())
        if mtp_path:
            strata_block["mtp_path"] = str(Path(mtp_path).resolve())

        discovered.append({
            "source": "strata",
            "config_file": str(cfg_file),
            "control_dir": control_dir,
            "name": display_name,
            "family": family,
            "alias": alias,
            "quant": quant,
            "model_path": str(Path(model_path).resolve()) if model_path and Path(model_path).is_file() else model_path,
            "ple_path": str(Path(ple_path).resolve()) if ple_path and Path(ple_path).is_file() else "",
            "mmproj_path": str(Path(mmproj_path).resolve()) if mmproj_path and Path(mmproj_path).is_file() else "",
            "strata": strata_block,
            "ready": len(missing) == 0,
            "missing": missing,
            "already_registered": already_registered,
            "is_qwen4": bool(re.search(r"qwen4[._-]?35b[._-]?a3b", f"{model_name} {model_path}", re.IGNORECASE)),
        })
    return discovered


def scan_folder_for_models(
    folder: str | Path,
    *,
    existing_model_paths: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Scan a user folder (up to 3 levels deep) for existing GGUF models ready to import."""
    root = Path(str(folder or "").strip().strip('"')).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    existing_norm = {str(Path(p).resolve()).casefold() for p in (existing_model_paths or set()) if p}

    all_ggufs: list[Path] = []
    for pattern in ("*.gguf", "*/*.gguf", "*/*/*.gguf", "*/*/*/*.gguf"):
        for match in root.glob(pattern):
            if match.is_file():
                all_ggufs.append(match.resolve())
    all_ggufs = sorted(set(all_ggufs), key=lambda p: (str(p.parent).casefold(), p.name.casefold()))

    def is_mmproj(p: Path) -> bool:
        return "mmproj" in p.name.casefold()

    def is_ple(p: Path) -> bool:
        low = p.name.casefold()
        return "ngram" in low or ("ple" in low and not low.startswith("sample"))

    def is_trunk(p: Path) -> bool:
        return p.name.casefold().startswith("trunk40-")

    def is_non_first_shard(p: Path) -> bool:
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", p.name, re.IGNORECASE)
        return bool(m and int(m.group(1)) > 1)

    results: list[dict[str, Any]] = []
    for gguf in all_ggufs:
        if is_mmproj(gguf) or is_ple(gguf) or is_trunk(gguf) or is_non_first_shard(gguf):
            continue
        parent = gguf.parent
        # Look for nearby mmproj and ple/ngram
        mmproj = ""
        ple = ""
        for sib in all_ggufs:
            if sib.parent == parent or sib.parent.parent == parent:
                if not mmproj and is_mmproj(sib):
                    mmproj = str(sib)
                if not ple and is_ple(sib):
                    ple = str(sib)
        name, family, alias = _infer_model_name_and_family(gguf.name)
        quant = _infer_quant_label(gguf.name)
        size_gib = round(gguf.stat().st_size / (1024 ** 3), 2)
        results.append({
            "source": "folder",
            "name": name,
            "family": family,
            "alias": alias,
            "quant": quant,
            "model_path": str(gguf),
            "ple_path": ple,
            "mmproj_path": mmproj,
            "size_gib": size_gib,
            "already_registered": str(gguf).casefold() in existing_norm,
            "is_qwen4": bool(re.search(r"qwen4[._-]?35b[._-]?a3b", gguf.name, re.IGNORECASE)),
            "is_ternary": bool(re.search(r"ptq1_0|pq2_0", gguf.name, re.IGNORECASE)),
        })
    return results


def detect_strata_install(configured_dir: str = "", *, install_dir: str | Path | None = None) -> dict[str, Any]:
    """Detect whether Strata is installed on this machine using portable standard locations only."""
    search_candidates: list[Path] = []
    if configured_dir and configured_dir.strip():
        search_candidates.append(Path(configured_dir.strip().strip('"')).expanduser())
    # Also read `cwd` from any existing Strata install config (`%LOCALAPPDATA%\Strata\install\strata-*.json`).
    cfg_dir = _strata_install_configs_dir(install_dir)
    if cfg_dir is not None:
        for cfg_file in sorted(cfg_dir.glob("strata-*.json")):
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            cwd = data.get("cwd") if isinstance(data, dict) else ""
            if isinstance(cwd, str) and cwd.strip():
                search_candidates.append(Path(cwd.strip()))
    which_strata = shutil.which("strata.cmd") or shutil.which("strata")
    if which_strata:
        cli = Path(which_strata).resolve()
        # Usually <strata>/control/bin/strata.cmd
        search_candidates.append(cli.parent.parent)
        search_candidates.append(cli.parent)
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        search_candidates.append(Path(local_app) / "Strata" / "control")
    search_candidates.append(Path.home() / "Strata" / "control")
    if os.name == "nt":
        prog_files = os.environ.get("ProgramFiles", "")
        if prog_files:
            search_candidates.append(Path(prog_files) / "Strata" / "control")

    seen: set[str] = set()
    for raw_candidate in search_candidates:
        key = str(raw_candidate).casefold()
        if key in seen:
            continue
        seen.add(key)
        try:
            control = validate_strata_control_dir(raw_candidate)
        except (OSError, ValueError):
            continue
        cli = _strata_cli_path(control)
        return {
            "available": True,
            "control_dir": str(control),
            "python_exe": str(control / "python" / ("python.exe" if os.name == "nt" else "python")),
            "cli_path": str(cli) if cli else "",
            "data_dir": _read_strata_data_dir(control),
        }
    return {
        "available": False,
        "control_dir": "",
        "python_exe": "",
        "cli_path": "",
        "data_dir": "",
    }


def _is_valid_pack_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "native_experts.txt").is_file()
        and (path / "tokenizer" / "vocab.json").is_file()
    )


def _find_strata_files(roots: list[Path], *, quant_hint: str = "") -> dict[str, Any]:
    """Search candidate roots for Strata prepared files (trunk40, expert_profile, mtp_path, pack_path)."""
    trunk_path = ""
    expert_profile = ""
    mtp_path = ""
    pack_path = ""
    model_name = ""

    checked_roots: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        if not root or not root.exists():
            continue
        base = root if root.is_dir() else root.parent
        for extra in (base, base / "Models" / "qwen4-35b-a3b" / "prepared", base / "qwen4-35b-a3b" / "prepared", base.parent):
            if extra.is_dir():
                key = str(extra.resolve()).casefold()
                if key not in seen:
                    seen.add(key)
                    checked_roots.append(extra.resolve())

    # 1. Find trunk40 GGUF
    trunk_candidates: list[Path] = []
    for root in checked_roots:
        for pattern in ("trunk40-*.gguf", "*/trunk40-*.gguf", "*/*/trunk40-*.gguf", "*trunk40*.gguf"):
            for match in root.glob(pattern):
                if match.is_file():
                    trunk_candidates.append(match.resolve())
    if trunk_candidates:
        trunk_candidates = sorted(set(trunk_candidates), key=lambda p: (quant_hint.lower() not in p.name.lower(), len(str(p))))
        chosen_trunk = trunk_candidates[0]
        trunk_path = str(chosen_trunk)
        prep_dir = chosen_trunk.parent
        for prof in sorted(prep_dir.glob("expert-profile-*.bin")):
            if prof.is_file():
                expert_profile = str(prof.resolve())
                break
        for mtp_dir in sorted(prep_dir.glob("mtp-rt-*")):
            if mtp_dir.is_dir():
                mtp_path = str(mtp_dir.resolve())
                break

    # 2. Find pack directory containing native_experts.txt + tokenizer/vocab.json
    pack_candidates: list[Path] = []
    for root in checked_roots:
        if _is_valid_pack_dir(root):
            pack_candidates.append(root)
        for sub in (root / "packs", root.parent / "packs"):
            if sub.is_dir():
                for child in sub.iterdir():
                    if _is_valid_pack_dir(child):
                        pack_candidates.append(child.resolve())
        for child in root.iterdir():
            if _is_valid_pack_dir(child):
                pack_candidates.append(child.resolve())
    if pack_candidates:
        pack_candidates = sorted(set(pack_candidates), key=lambda p: (quant_hint.lower() not in p.name.lower(), len(str(p))))
        chosen_pack = pack_candidates[0]
        pack_path = str(chosen_pack)
        model_name = chosen_pack.name

    ready = bool(trunk_path and pack_path)
    missing: list[str] = []
    if not trunk_path:
        missing.append("trunk40-*.gguf (prepared trunk-view GGUF)")
    if not pack_path:
        missing.append("packs/<model> folder (with native_experts.txt and tokenizer/vocab.json)")
    return {
        "ready": ready,
        "trunk_path": trunk_path,
        "expert_profile": expert_profile,
        "mtp_path": mtp_path,
        "pack_path": pack_path,
        "model_name": model_name or "qwen4-35b-a3b-gsq-rco-iq3_xxs",
        "missing": missing,
    }


def _infer_quant_label(filename: str) -> str:
    upper = filename.upper()
    for pattern in (
        r"(PTQ1_0|PQ2_0)",
        r"(UD-I?Q\d_[A-Z0-9_]+)",
        r"(I?Q\d_[A-Z0-9_]+)",
        r"(BF16|F16|FP16|FP8)",
    ):
        match = re.search(pattern, upper)
        if match:
            label = match.group(1)
            if "GSQ-RCO" in upper and "GSQ-RCO" not in label:
                return f"{label} (GSQ-RCO)"
            if label in {"PTQ1_0", "PQ2_0"}:
                return f"{label} (ternary)"
            return label
    return "Custom"


def _infer_model_name_and_family(filename: str) -> tuple[str, str, str]:
    stem = re.sub(r"\.gguf$", "", filename, flags=re.IGNORECASE)
    stem = re.sub(r"-00001-of-\d{5}$", "", stem, flags=re.IGNORECASE)
    lower = stem.lower()
    if re.search(r"qwen4[._-]?35b[._-]?a3b", lower):
        name = "Qwen 4 35B A3B GSQ-RCO" if "gsq" in lower else "Qwen 4 35B A3B"
        return name, "Qwen 4", "Qwen4-35B-A3B"
    if re.search(r"ternary[._-]?bonsai[._-]?2[._-]?5[._-]?27b", lower):
        return "Ternary Bonsai 2.5 27B", "Qwen 3.8", "Ternary-Bonsai-2.5-27B"
    if re.search(r"gemma[._-]?4[._-]?26b", lower):
        return "Gemma 4 26B A4B", "Gemma 4", "gemma-4-26b-a4b"
    if re.search(r"ornith[._-]?1[._-]?5[._-]?9b", lower):
        return "Ornith 1.5 9B", "Ornith", "Ornith-1.5-9B"
    if re.search(r"dory[._-]?2", lower):
        return "Dory 2.0 4B", "Nemotron", "Dory-2.0-4B"
    cleaned = re.sub(r"[-_]+", " ", stem).strip()
    cleaned = re.sub(r"\b(UD\s+)?I?Q\d+[A-Z0-9\s]*$", "", cleaned, flags=re.IGNORECASE).strip() or stem
    family = cleaned.split()[0] if cleaned else "Custom"
    alias = re.sub(r"[^A-Za-z0-9._-]+", "-", cleaned).strip("-") or "local-model"
    return cleaned[:100], family[:60], alias[:100]


def discover_model_files(
    search_path: str | Path = "",
    *,
    strata_data_dir: str | Path = "",
    preferred_model_id: str = "",
) -> dict[str, Any]:
    """Auto-discover main GGUF, companion --ple/mmproj files, and Strata prepared files."""
    model_path = ""
    ple_path = ""
    mmproj_path = ""
    search_roots: list[Path] = []

    raw_search = str(search_path or "").strip().strip('"')
    if raw_search:
        target = Path(raw_search).expanduser()
        if target.is_file() and target.suffix.casefold() == ".gguf":
            model_path = str(target.resolve())
            search_roots.append(target.resolve().parent)
        elif target.is_dir():
            search_roots.append(target.resolve())

    raw_data = str(strata_data_dir or "").strip().strip('"')
    if raw_data:
        data_target = Path(raw_data).expanduser()
        if data_target.is_dir():
            search_roots.append(data_target.resolve())

    # Scan search_roots for GGUF files if not explicitly chosen or for companions.
    gguf_files: list[Path] = []
    for root in search_roots:
        for pattern in ("*.gguf", "*/*.gguf", "*/*/*.gguf"):
            for match in root.glob(pattern):
                if match.is_file():
                    gguf_files.append(match.resolve())
    gguf_files = sorted(set(gguf_files), key=lambda p: (len(p.parts), p.name.casefold()))

    def is_mmproj(p: Path) -> bool:
        return "mmproj" in p.name.casefold()

    def is_ple(p: Path) -> bool:
        low = p.name.casefold()
        return "ngram" in low or ("ple" in low and not low.startswith("sample"))

    def is_trunk(p: Path) -> bool:
        return p.name.casefold().startswith("trunk40-")

    def is_non_first_shard(p: Path) -> bool:
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", p.name, re.IGNORECASE)
        return bool(m and int(m.group(1)) > 1)

    if not model_path:
        primary_candidates = [
            p for p in gguf_files
            if not is_mmproj(p) and not is_ple(p) and not is_trunk(p) and not is_non_first_shard(p)
        ]
        if preferred_model_id == "qwen4-35b-a3b-gsq-rco":
            qwen4_matches = [p for p in primary_candidates if re.search(r"qwen4[._-]?35b[._-]?a3b", p.name, re.IGNORECASE)]
            if qwen4_matches:
                primary_candidates = qwen4_matches
        if primary_candidates:
            model_path = str(primary_candidates[0])

    # Search for companions near the chosen model_path first, then all search_roots
    companion_pool = list(gguf_files)
    if model_path:
        mp = Path(model_path)
        nearby = [p for p in gguf_files if p.parent == mp.parent or p.parent.parent == mp.parent]
        companion_pool = nearby + [p for p in gguf_files if p not in nearby]

    for p in companion_pool:
        if not ple_path and is_ple(p):
            ple_path = str(p)
        if not mmproj_path and is_mmproj(p):
            mmproj_path = str(p)

    quant_hint = "iq3_xxs" if (preferred_model_id == "qwen4-35b-a3b-gsq-rco" or "iq3_xxs" in model_path.casefold()) else ""
    strata_files = _find_strata_files(search_roots, quant_hint=quant_hint)

    # Trunk view is a valid GGUF for llama.cpp too when shard 1 is absent.
    if not model_path and strata_files["trunk_path"]:
        model_path = strata_files["trunk_path"]

    is_qwen4 = bool(
        preferred_model_id == "qwen4-35b-a3b-gsq-rco"
        or re.search(r"qwen4[._-]?35b[._-]?a3b", model_path, re.IGNORECASE)
        or (strata_files["ready"] and "qwen4" in strata_files["model_name"].casefold())
    )

    name, family, alias = _infer_model_name_and_family(Path(model_path).name) if model_path else ("", "", "")
    quant = _infer_quant_label(Path(model_path).name) if model_path else ""

    missing_llama: list[str] = []
    if not model_path:
        missing_llama.append("Main model GGUF file")
    if is_qwen4 and not ple_path:
        missing_llama.append("N-gram / PLE shard (ngram/Qwen4-35B-A3B-ngram-BF16.gguf)")

    disk = detect_disk_space(raw_data or raw_search or model_path or Path.cwd())

    return {
        "model_path": model_path,
        "ple_path": ple_path,
        "mmproj_path": mmproj_path,
        "is_qwen4": is_qwen4,
        "name": name,
        "family": family,
        "alias": alias,
        "quant": quant,
        "strata": strata_files,
        "missing_llama": missing_llama,
        "missing_strata": list(strata_files["missing"]) + ([] if ple_path or not is_qwen4 else ["N-gram / PLE shard"]),
        "disk": disk,
    }


def preview_strata_plan(
    control_dir: str | Path,
    *,
    data_dir: str = "",
    model_path: str = "",
    family: str = "qwen4-35b-a3b",
    model: str = "gsq-rco-iq3_xxs",
    vision: bool = False,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Run `strata launch --plan --output json` (read-only) to preview downloads and preparation."""
    control = validate_strata_control_dir(control_dir)
    cli = _strata_cli_path(control)
    if cli is None:
        raise FileNotFoundError(f"Strata CLI (bin\\strata.cmd) not found under {control}")
    command = [
        str(cli),
        "launch",
        "--family", family,
        "--model", model,
        "--mtp", "on",
        "--vision", "on" if vision else "off",
        "--plan",
        "--output", "json",
    ]
    if data_dir and data_dir.strip():
        command.extend(["--data-dir", str(Path(data_dir.strip()).expanduser().resolve())])
    if model_path and model_path.strip():
        command.extend(["--model-path", str(Path(model_path.strip()).expanduser().resolve())])

    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        completed = subprocess.run(
            command,
            cwd=str(control),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            creationflags=creation_flags,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Strata plan timed out before returning a preview") from exc
    except OSError as exc:
        raise RuntimeError(f"Unable to run Strata CLI: {exc}") from exc

    raw_out = (completed.stdout or "").strip()
    raw_err = (completed.stderr or "").strip()
    if completed.returncode != 0:
        raise RuntimeError(raw_err or raw_out or f"Strata plan exited with code {completed.returncode}")
    parsed = None
    if raw_out:
        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError:
            # Strata may print preamble lines before a JSON object
            start = raw_out.find("{")
            end = raw_out.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(raw_out[start : end + 1])
                except json.JSONDecodeError:
                    parsed = None
    return {
        "ok": True,
        "command": command,
        "plan": parsed,
        "raw_output": raw_out[:4000],
    }


def prepare_strata_model(
    control_dir: str | Path,
    *,
    data_dir: str = "",
    model_path: str = "",
    family: str = "qwen4-35b-a3b",
    model: str = "gsq-rco-iq3_xxs",
    vision: bool = False,
    port: int = 8091,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    """Run Strata to download/prepare files, then immediately stop Strata so Launchpad owns VRAM/port."""
    control = validate_strata_control_dir(control_dir)
    cli = _strata_cli_path(control)
    if cli is None:
        raise FileNotFoundError(f"Strata CLI (bin\\strata.cmd) not found under {control}")
    command = [
        str(cli),
        "launch",
        "--family", family,
        "--model", model,
        "--mtp", "on",
        "--vision", "on" if vision else "off",
        "--tune", "skip",
        "--access", "local",
        "--port", str(int(port)),
        "--no-tui",
        "--yes",
    ]
    if data_dir and data_dir.strip():
        command.extend(["--data-dir", str(Path(data_dir.strip()).expanduser().resolve())])
    if model_path and model_path.strip():
        command.extend(["--model-path", str(Path(model_path.strip()).expanduser().resolve())])

    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        completed = subprocess.run(
            command,
            cwd=str(control),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            creationflags=creation_flags,
        )
    finally:
        # Always stop Strata's background server so Launchpad can start the model cleanly.
        try:
            subprocess.run(
                [str(cli), "launch", "--stop"],
                cwd=str(control),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
                creationflags=creation_flags,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(detail or f"Strata preparation failed with code {completed.returncode}")
    discovered = discover_model_files(
        model_path or data_dir,
        strata_data_dir=data_dir or _read_strata_data_dir(control),
        preferred_model_id="qwen4-35b-a3b-gsq-rco",
    )
    return {
        "ok": True,
        "discovered": discovered,
        "output": (completed.stdout or "")[-2000:],
    }


def wizard_profile_options(*, is_qwen4: bool, engine: str, has_mmproj: bool, has_strata_files: bool) -> list[dict[str, Any]]:
    """Return plain-English profile checkboxes for Step 4 of the Easy Setup Wizard."""
    if is_qwen4 and engine == "strata" and has_strata_files:
        options = [
            {
                "id": "strata_instruct_128k",
                "label": "Everyday fast — Strata Instruct 128K (MTP)",
                "detail": "Recommended daily profile: 128K context, no thinking delay, MTP on (~100 tok/s measured on 8 GB RTX 3060 Ti).",
                "default": True,
            },
            {
                "id": "strata_thinking_128k",
                "label": "Thinking / Coding — Strata Thinking 128K (MTP)",
                "detail": "128K context with high reasoning effort and MTP on for harder debugging and planning.",
                "default": True,
            },
            {
                "id": "strata_compact_64k",
                "label": "Compact 64K — Strata Instruct & Thinking 64K (MTP)",
                "detail": "64K context variants for lighter RAM usage.",
                "default": False,
            },
            {
                "id": "strata_vision_64k",
                "label": "Pictures — Strata Image 64K (MTP)",
                "detail": "Adds Instruct & Thinking 64K profiles with image input enabled." if has_mmproj else "Requires a vision projector (mmproj-BF16.gguf).",
                "default": bool(has_mmproj),
                "disabled": not has_mmproj,
            },
            {
                "id": "llama_fallback",
                "label": "Also add llama.cpp fallback profiles (64K f16 & 128K q8_0)",
                "detail": "Lets you switch this card between Strata and llama.cpp from its engine dropdown anytime.",
                "default": True,
            },
        ]
        return options
    if is_qwen4:
        return [
            {
                "id": "llama_everyday_64k",
                "label": "Everyday 64K — Thinking & Instruct (f16 KV, batch 2048)",
                "detail": "64K context with MoE RAM offload tuning (~23–26 tok/s measured on 8 GB RTX 3060 Ti, MTP off).",
                "default": True,
            },
            {
                "id": "llama_long_128k",
                "label": "Long context 128K — Thinking & Instruct (q8_0 KV, batch 2048)",
                "detail": "128K context with q8_0 KV cache (~22–24 tok/s measured, fits 8 GB VRAM).",
                "default": True,
            },
            {
                "id": "llama_vision_64k",
                "label": "Pictures — Image 64K (q8_0 KV)",
                "detail": "Thinking 64K with vision enabled." if has_mmproj else "Requires a vision projector (mmproj-*.gguf).",
                "default": bool(has_mmproj),
                "disabled": not has_mmproj,
            },
        ]
    return [
        {
            "id": "everyday",
            "label": "Everyday (recommended creator preset / Thinking)",
            "detail": "Uses official model-card sampling when recognised in the preset library.",
            "default": True,
        },
        {
            "id": "instruct",
            "label": "Fast / Direct (Instruct / Non-Thinking)",
            "detail": "Adds a direct non-thinking profile when supported by the model.",
            "default": True,
        },
        {
            "id": "long_context",
            "label": "Long context (128K q8_0 KV)",
            "detail": "Extra 128K profile with q8_0 KV cache for long documents or coding sessions.",
            "default": False,
        },
        {
            "id": "vision",
            "label": "Pictures (Vision enabled)",
            "detail": "Enables image input on a vision profile." if has_mmproj else "Requires a vision projector (mmproj-*.gguf).",
            "default": bool(has_mmproj),
            "disabled": not has_mmproj,
        },
    ]


def build_wizard_card_payload(
    *,
    model_path: str,
    engine: str = "llama.cpp",
    name: str = "",
    family: str = "",
    alias: str = "",
    quant: str = "",
    ple_path: str = "",
    mmproj_path: str = "",
    strata: dict[str, Any] | None = None,
    selected_profiles: list[str] | None = None,
    server_build: str = "default",
    preset_id: str | None = None,
    preset_profiles: list[dict[str, Any]] | None = None,
    preset_source_url: str = "",
    is_moe_offload: bool = False,
) -> dict[str, Any]:
    """Build a complete, validated payload for `ModelRegistry.add_model` from wizard choices."""
    if not model_path or not str(model_path).strip():
        raise ValueError("Choose a model GGUF file before creating the card")
    mp = Path(str(model_path).strip().strip('"')).expanduser()
    inferred_name, inferred_family, inferred_alias = _infer_model_name_and_family(mp.name)
    card_name = (name or inferred_name).strip()
    card_family = (family or inferred_family).strip()
    card_alias = (alias or inferred_alias).strip()
    card_quant = (quant or _infer_quant_label(mp.name)).strip()

    is_qwen4 = bool(re.search(r"qwen4[._-]?35b[._-]?a3b", mp.name, re.IGNORECASE) or preset_id == "qwen4-35b-a3b")
    is_bonsai_2_5 = bool(re.search(r"ternary[._-]?bonsai[._-]?2[._-]?5[._-]?27b", mp.name, re.IGNORECASE))
    has_mmproj = bool(mmproj_path and str(mmproj_path).strip())

    clean_strata = None
    if strata and isinstance(strata, dict) and strata.get("trunk_path") and strata.get("pack_path"):
        clean_strata = {
            "trunk_path": str(strata["trunk_path"]),
            "pack_path": str(strata["pack_path"]),
            "model_name": str(strata.get("model_name") or "qwen4-35b-a3b-gsq-rco-iq3_xxs"),
            "mtp_spec": int(strata.get("mtp_spec") or 3),
        }
        if strata.get("expert_profile"):
            clean_strata["expert_profile"] = str(strata["expert_profile"])
        if strata.get("mtp_path"):
            clean_strata["mtp_path"] = str(strata["mtp_path"])

    use_strata = engine == "strata" and clean_strata is not None
    chosen = set(selected_profiles or [])
    if not chosen:
        if is_qwen4 and use_strata:
            chosen = {"strata_instruct_128k", "strata_thinking_128k", "llama_fallback"}
        elif is_qwen4:
            chosen = {"llama_everyday_64k", "llama_long_128k"}
        else:
            chosen = {"everyday", "instruct"}

    profiles: list[dict[str, Any]] = []
    if is_qwen4:
        llama_perf_f16 = {
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "batch_size": 2048,
            "ubatch_size": 2048,
            "parallel": 1,
            "fit": "on",
            "fit_target": 1024,
            "flash_attention": "on",
            "gpu_layers": "auto",
        }
        llama_perf_q8 = {**llama_perf_f16, "cache_type_k": "q8_0", "cache_type_v": "q8_0"}
        has_strata_mtp = bool(clean_strata and clean_strata.get("mtp_path"))

        if use_strata:
            if "strata_instruct_128k" in chosen:
                profiles.append({
                    "name": "Strata Instruct 128K (MTP)" if has_strata_mtp else "Strata Instruct 128K",
                    "mode": "Strata · Instruct · 128K",
                    "engine": "strata",
                    "context": 131072,
                    "vision": False,
                    "mtp": has_strata_mtp,
                    "reasoning": "off",
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_INSTRUCT_SAMPLING),
                    "strata": dict(QWEN4_STRATA_DEFAULTS),
                    "preset_source": "creator-model-card",
                })
            if "strata_thinking_128k" in chosen:
                profiles.append({
                    "name": "Strata Thinking 128K (MTP)" if has_strata_mtp else "Strata Thinking 128K",
                    "mode": "Strata · Thinking · 128K",
                    "engine": "strata",
                    "context": 131072,
                    "vision": False,
                    "mtp": has_strata_mtp,
                    "reasoning": "on",
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_THINKING_SAMPLING),
                    "strata": {**QWEN4_STRATA_DEFAULTS, "effort": "high"},
                    "preset_source": "creator-model-card",
                })
            if "strata_compact_64k" in chosen:
                profiles.append({
                    "name": "Strata Instruct 64K (MTP)" if has_strata_mtp else "Strata Instruct 64K",
                    "mode": "Strata · Instruct · 64K",
                    "engine": "strata",
                    "context": 65536,
                    "vision": False,
                    "mtp": has_strata_mtp,
                    "reasoning": "off",
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_INSTRUCT_SAMPLING),
                    "strata": dict(QWEN4_STRATA_DEFAULTS),
                    "preset_source": "creator-model-card",
                })
                profiles.append({
                    "name": "Strata Thinking 64K (MTP)" if has_strata_mtp else "Strata Thinking 64K",
                    "mode": "Strata · Thinking · 64K",
                    "engine": "strata",
                    "context": 65536,
                    "vision": False,
                    "mtp": has_strata_mtp,
                    "reasoning": "on",
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_THINKING_SAMPLING),
                    "strata": {**QWEN4_STRATA_DEFAULTS, "effort": "high"},
                    "preset_source": "creator-model-card",
                })
            if "strata_vision_64k" in chosen and has_mmproj:
                profiles.append({
                    "name": "Strata Image Instruct 64K (MTP)" if has_strata_mtp else "Strata Image Instruct 64K",
                    "mode": "Strata · Image · Instruct · 64K",
                    "engine": "strata",
                    "context": 65536,
                    "vision": True,
                    "mtp": has_strata_mtp,
                    "reasoning": "off",
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_INSTRUCT_SAMPLING),
                    "strata": dict(QWEN4_STRATA_DEFAULTS),
                    "preset_source": "creator-model-card",
                })
                profiles.append({
                    "name": "Strata Image Thinking 64K (MTP)" if has_strata_mtp else "Strata Image Thinking 64K",
                    "mode": "Strata · Image · Thinking · 64K",
                    "engine": "strata",
                    "context": 65536,
                    "vision": True,
                    "mtp": has_strata_mtp,
                    "reasoning": "on",
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_THINKING_SAMPLING),
                    "strata": {**QWEN4_STRATA_DEFAULTS, "effort": "high"},
                    "preset_source": "creator-model-card",
                })
            if not profiles:
                # Always ensure at least one Strata profile when Strata engine is chosen
                profiles.append({
                    "name": "Strata Instruct 128K (MTP)" if has_strata_mtp else "Strata Instruct 128K",
                    "mode": "Strata · Instruct · 128K",
                    "engine": "strata",
                    "context": 131072,
                    "vision": False,
                    "mtp": has_strata_mtp,
                    "reasoning": "off",
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_INSTRUCT_SAMPLING),
                    "strata": dict(QWEN4_STRATA_DEFAULTS),
                    "preset_source": "creator-model-card",
                })

        add_llama = (not use_strata) or ("llama_fallback" in chosen)
        if add_llama:
            if (not use_strata and "llama_everyday_64k" in chosen) or (use_strata and "llama_fallback" in chosen):
                profiles.append({
                    "name": "Thinking",
                    "mode": "Thinking / General and Coding",
                    "vision": False,
                    "reasoning": "on",
                    "context": 65536,
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_THINKING_SAMPLING),
                    "performance": dict(llama_perf_f16),
                    "preset_source": "creator-model-card",
                })
                profiles.append({
                    "name": "Instruct",
                    "mode": "Instruct / Non-Thinking",
                    "vision": False,
                    "reasoning": "off",
                    "context": 65536,
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_INSTRUCT_SAMPLING),
                    "performance": dict(llama_perf_f16),
                    "preset_source": "creator-model-card",
                })
            if (not use_strata and "llama_long_128k" in chosen) or (use_strata and "llama_fallback" in chosen):
                profiles.append({
                    "name": "Thinking (128K q8_0)",
                    "mode": "Thinking / General and Coding · 128K q8_0 KV",
                    "vision": False,
                    "reasoning": "on",
                    "context": 131072,
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_THINKING_SAMPLING),
                    "performance": dict(llama_perf_q8),
                    "preset_source": "creator-model-card",
                })
                profiles.append({
                    "name": "Instruct (128K q8_0)",
                    "mode": "Instruct / Non-Thinking · 128K q8_0 KV",
                    "vision": False,
                    "reasoning": "off",
                    "context": 131072,
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_INSTRUCT_SAMPLING),
                    "performance": dict(llama_perf_q8),
                    "preset_source": "creator-model-card",
                })
            if not use_strata and "llama_vision_64k" in chosen and has_mmproj:
                profiles.append({
                    "name": "Image (64K q8_0)",
                    "mode": "Thinking / Image · 64K q8_0 KV",
                    "vision": True,
                    "reasoning": "on",
                    "context": 65536,
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_THINKING_SAMPLING),
                    "performance": dict(llama_perf_q8),
                    "preset_source": "creator-model-card",
                })
            if not profiles:
                profiles.append({
                    "name": "Thinking",
                    "mode": "Thinking / General and Coding",
                    "vision": False,
                    "reasoning": "on",
                    "context": 65536,
                    "n_predict": 32768,
                    "sampling": dict(QWEN4_THINKING_SAMPLING),
                    "performance": dict(llama_perf_f16),
                    "preset_source": "creator-model-card",
                })
        default_context = 65536
    else:
        default_context = 32768
        base_perf = None
        if is_bonsai_2_5:
            base_perf = {
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "batch_size": 512,
                "ubatch_size": 256,
                "parallel": 1,
                "fit": "off",
                "fit_target": 1024,
                "flash_attention": "on",
                "gpu_layers": 99,
            }
        elif is_moe_offload:
            base_perf = {
                "cache_type_k": "f16",
                "cache_type_v": "f16",
                "batch_size": 2048,
                "ubatch_size": 2048,
                "parallel": 1,
                "fit": "on",
                "fit_target": 1024,
                "flash_attention": "on",
                "gpu_layers": "auto",
            }
        if preset_profiles:
            for item in preset_profiles:
                is_instruct = item.get("reasoning") == "off"
                if is_instruct and "instruct" not in chosen and len(preset_profiles) > 1:
                    continue
                if not is_instruct and "everyday" not in chosen and len(preset_profiles) > 1:
                    continue
                prof = {
                    "name": item["name"],
                    "mode": item["mode"],
                    "vision": False,
                    "reasoning": item.get("reasoning", "auto"),
                    "sampling": dict(item["sampling"]),
                    "preset_source": "creator-model-card",
                }
                if "generation" in item:
                    prof.update(item["generation"])
                if "context" in item:
                    prof["context"] = item["context"]
                if "extra_args" in item:
                    prof["extra_args"] = list(item["extra_args"])
                if "performance" in item:
                    prof["performance"] = dict(item["performance"])
                elif base_perf:
                    prof["performance"] = dict(base_perf)
                profiles.append(prof)
            if not profiles:
                first = preset_profiles[0]
                prof = {
                    "name": first["name"],
                    "mode": first["mode"],
                    "vision": False,
                    "reasoning": first.get("reasoning", "auto"),
                    "sampling": dict(first["sampling"]),
                    "preset_source": "creator-model-card",
                }
                if "generation" in first:
                    prof.update(first["generation"])
                if base_perf:
                    prof["performance"] = dict(base_perf)
                profiles.append(prof)
        else:
            prof = {
                "name": "Everyday",
                "mode": "General",
                "vision": False,
                "reasoning": "auto",
                "sampling": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "top_k": 40,
                    "min_p": 0.05,
                    "presence_penalty": 0.0,
                    "repeat_penalty": 1.0,
                },
            }
            if base_perf:
                prof["performance"] = dict(base_perf)
            profiles.append(prof)

        if "long_context" in chosen:
            base = dict(profiles[0])
            base_sampling = dict(base["sampling"])
            perf = dict(base.get("performance") or {})
            perf.update({"cache_type_k": "q8_0", "cache_type_v": "q8_0"})
            profiles.append({
                "name": f"{base['name']} (128K q8_0)",
                "mode": f"{base['mode']} · 128K q8_0 KV",
                "vision": False,
                "reasoning": base.get("reasoning", "auto"),
                "context": 131072,
                "sampling": base_sampling,
                "performance": perf,
                **({"n_predict": base["n_predict"]} if "n_predict" in base else {}),
            })
        if "vision" in chosen and has_mmproj:
            base = dict(profiles[0])
            profiles.append({
                "name": "Image",
                "mode": "Vision / Image",
                "vision": True,
                "reasoning": base.get("reasoning", "auto"),
                "sampling": dict(base["sampling"]),
                **({"performance": dict(base["performance"])} if base.get("performance") else {}),
                **({"n_predict": base["n_predict"]} if "n_predict" in base else {}),
            })

    payload: dict[str, Any] = {
        "name": card_name,
        "family": card_family,
        "alias": card_alias,
        "quant": card_quant,
        "model_path": str(mp.resolve()),
        "defaults": {"context": default_context},
        "server_build": server_build or "default",
        "wizard_profiles": profiles,
    }
    if ple_path and str(ple_path).strip():
        payload["ple_path"] = str(Path(str(ple_path).strip().strip('"')).expanduser().resolve())
    if has_mmproj:
        payload["mmproj_path"] = str(Path(str(mmproj_path).strip().strip('"')).expanduser().resolve())
    if clean_strata:
        payload["strata"] = clean_strata
    if use_strata:
        payload["engine"] = "strata"
    if is_qwen4:
        payload["preset_library_id"] = "qwen4-35b-a3b"
        payload["preset_source_url"] = RECOMMENDED_LINKS["qwen4_gsq_rco"]
        if not mp.name.casefold().startswith("trunk40-"):
            payload["mtp_supported"] = True
    elif preset_id:
        payload["preset_library_id"] = preset_id
        if preset_source_url:
            payload["preset_source_url"] = preset_source_url
    return payload
