#!/usr/bin/env python3
"""Warp L3 HTTP/SSE serving benchmark harness emitting bench_result.v1.json."""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import contextlib
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from warp_bench.bench_diff import load_json
from warp_bench.bench_suite import (
    DEFAULT_L2_MODEL_ID,
    REPO_ROOT,
    WARP_FILE_HEADER_STRUCT,
    WARP_HEADER_SIZE,
    WARP_MAGIC,
    WARP_MAX_SECTIONS,
    WARP_VERSION,
    has_warp_section,
    read_warp_model_id,
)
from warp_bench.nvml_helper import (
    HostRamPeakPoller,
    HostRamPollSummary,
    NvmlMonitor,
    PollSummary,
    VramPeakPoller,
    collect_process_tree_pids,
    is_throttled,
)
from warp_bench.sse_client import HttpStatusError, KeepAliveHttpClient, StreamMetrics

GEMMA4_26B_MODEL_ID = "gemma4:26b-a4b-it-qat"
QWEN4_35B_MODEL_ID = "qwen4:35b-a3b"
SPECULATIVE_MODES = ("auto", "enabled", "suffix_only", "disabled")
KV_CODEC_MODES = ("auto", "bf16", "int8", "nvfp4_fwht256")
PLE_PLACEMENT_MODES = ("auto", "nvme_iouring", "host_ram")

L3_VALID_CASES = (
    "pp512",
    "tg128_b1",
    "tg128_b2",
    "tg128_b4",
    "tg128_b1_llg_json",
    "tg128_b1_llg_tools",
)
L3_GEMMA4_12B_SPEC_CASES = (
    "tg256_b1_prose_mtp",
    "tg256_b1_code_mtp",
    "tg256_b4_prose_mtp",
    "tg256_b4_code_mtp",
    "tg128_b1_llg_json_mtp",
    "tg128_b1_llg_tools_mtp",
)
L3_GEMMA4_12B_MULTIMODAL_CASES = (
    "vision_single_img",
    "audio_30s_wav",
    "trimodal_img_audio",
)
L3_GEMMA4_12B_TEXT_ALL_CASES = (*L3_VALID_CASES, *L3_GEMMA4_12B_SPEC_CASES)
L3_GEMMA4_12B_ALL_CASES = (*L3_GEMMA4_12B_TEXT_ALL_CASES, *L3_GEMMA4_12B_MULTIMODAL_CASES)

L3_GEMMA4_26B_NON_MTP_CASES = (
    "pp512",
    "pp4096",
    "pp32768",
    "tg128_b1",
    "tg128_b2",
)
L3_GEMMA4_26B_SPEC_CASES = (
    "tg256_b1_prose_mtp",
    "tg256_b1_code_mtp",
    "tg256_b2_code_mtp",
    "tg128_b1_llg_json_mtp",
    "tg128_b1_llg_tools_mtp",
)
L3_GEMMA4_26B_VISION_CASES = (
    "vision_single_img",
    "vision_multi_img",
)
L3_GEMMA4_26B_TEXT_CASES = (*L3_GEMMA4_26B_NON_MTP_CASES, *L3_GEMMA4_26B_SPEC_CASES)
L3_GEMMA4_26B_VALID_CASES = (*L3_GEMMA4_26B_TEXT_CASES, *L3_GEMMA4_26B_VISION_CASES)
L3_GEMMA4_26B_ALL_CASES = (
    *L3_GEMMA4_26B_VALID_CASES,
    "tg256_b2_prose_mtp",
    "tg128_b1_llg_json",
    "tg128_b1_llg_tools",
)

PPLX_DECIDER_MODEL_ID = "pplx-decider:4b"
L3_PPLX_VALID_CASES = (
    "classify_short_noul",
    "classify_choice_4",
    "classify_opts_255",
    "classify_multi_sep",
    "classify_multi_iso",
)
L3_PPLX_COEXIST_CASE = "coexist_12b_pplx"
L3_PPLX_ALL_CASES = (*L3_PPLX_VALID_CASES, L3_PPLX_COEXIST_CASE)

EMBEDDING_GEMMA2_MODEL_ID = "embeddinggemma-2:latest"
L3_EMBGEMMA2_VALID_CASES = (
    "embed_text_b1_s32_float",
    "embed_text_b1_s32_b64",
    "embed_text_b64_s64",
    "embed_image_single",
    "embed_audio_30s",
    "embed_trimodal",
    "rerank_dense_16",
)
L3_EMBGEMMA2_COEXIST_12B_CASE = "coexist_12b_embgemma2"
L3_EMBGEMMA2_COEXIST_26B_CASE = "coexist_26b_embgemma2"
L3_EMBGEMMA2_HYBRID_RERANK_CASE = "rerank_hybrid_16"
L3_EMBGEMMA2_EXTRA_CASES = (
    L3_EMBGEMMA2_COEXIST_12B_CASE,
    L3_EMBGEMMA2_COEXIST_26B_CASE,
    L3_EMBGEMMA2_HYBRID_RERANK_CASE,
)
L3_EMBGEMMA2_ALL_CASES = (*L3_EMBGEMMA2_VALID_CASES, *L3_EMBGEMMA2_EXTRA_CASES)

L3_QWEN4_TEXT_CASES = (
    "ttft",
    "tg_b1",
    "prefix_cached",
    "tools_xml_sse",
)
L3_QWEN4_DFLASH2_TEXT_CASES = (
    "tg_b1_dflash2",
    "tools_xml_sse_dflash2",
)
L3_QWEN4_VISION_CASES = ("vision_4096",)
L3_QWEN4_COEXIST_65K_CASE = "coexist_qwen4_65k_vit_embgemma2"
L3_QWEN4_COEXIST_DFLASH2_CASE = "coexist_dflash2_embgemma2"
L3_QWEN4_ALL_CASES = (
    *L3_QWEN4_TEXT_CASES,
    *L3_QWEN4_DFLASH2_TEXT_CASES,
    *L3_QWEN4_VISION_CASES,
    L3_QWEN4_COEXIST_65K_CASE,
    L3_QWEN4_COEXIST_DFLASH2_CASE,
)

L3_DECODE_OVERHEAD_LIMIT_PCT = 2.0
L3_TTFT_OVERHEAD_LIMIT_MS = 1.5

# Derived from benchmarks/baselines/rtx5060ti_16g/l2_gemma4_12b.json (Option A MXFP8 lm_head + INT4 dense).
GEMMA4_12B_ACTIVE_WEIGHT_BYTES = 7_169_384_293
GEMMA4_12B_KV_BYTES_PER_TOKEN = 335_504
# Derived from src/models/gemma4_26b/gemma4_26b_weights.cu:
# 30L dense INT4 + router BF16 + Gate B Tied BF16 lm_head + top-8 experts.
GEMMA4_26B_ACTIVE_WEIGHT_BYTES = 3_226_482_688
GEMMA4_26B_SWA_KV_BYTES_PER_TOKEN = 204_800
GEMMA4_26B_GLOBAL_KV_BYTES_PER_TOKEN = 10_240
GEMMA4_SWA_WINDOW = 1024
# Derived from pplx-decider:4b.warp dense + readout VirtualArena weights (2.408 GiB).
PPLX_DECIDER_ACTIVE_WEIGHT_BYTES = 2_585_356_288
# Derived from src/models/qwen4_35b/qwen4_35b_weights.cu & qwen4_35b_config.cpp:
# 40L dense FP8/BF16 + FP8 lm_head + top-8/256 NVFP4 experts + shared expert + 10L QSA INT8/Indexer K.
QWEN4_35B_ACTIVE_WEIGHT_BYTES = 2_912_043_008
QWEN4_35B_QSA_KV_BYTES_PER_TOKEN = 10_880
QWEN4_35B_QSA_INDEXER_K_BYTES_PER_TOKEN = 640
QWEN4_35B_QSA_INDEXER_BUDGET = 2048

_BYTES_PER_MIB = 1024.0 * 1024.0
_MIN_OVERHEAD_BASE = 1e-12
_HTTP_OK = 200
_MIN_DECODE_TOKENS = 2
_DEFAULT_GEN_TOKENS = 128
_SPEC_GEN_TOKENS = 256
_VISION_GEN_TOKENS = 32
_VISION_IMAGE_SIZE = 768
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_BIT_DEPTH = 8
_PNG_COLOR_RGB = 2
_PNG_RGB_CHANNELS = 3
_PNG_BAND_COUNT = 16
_PNG_BAND_HEIGHT = 48
_WAV_SAMPLE_RATE = 48_000
_WAV_CHANNELS = 1
_WAV_BITS_PER_SAMPLE = 16
_WAV_BYTES_PER_SAMPLE = _WAV_BITS_PER_SAMPLE // 8
_WAV_PCM_FORMAT = 1
_WAV_FMT_CHUNK_SIZE = 16
_WAV_RIFF_HEADER_OVERHEAD = 36
_WAV_DEFAULT_DURATION_S = 30.0
_WAV_PERIOD_SAMPLES = 4_800
_WAV_INT16_MAX = 32_767
_WAV_BASE_FREQ_HZ = 220.0
_WAV_FREQ_STEP_HZ = 17.0
_WAV_FREQ_MOD = 11
_WAV_PRIMARY_AMP = 0.35
_WAV_HARMONIC_AMP = 0.15
_WAV_SEED_SAMPLES = 4
_COLD_PROMPT_OVERHEAD_RESERVE = 34
_COLD_PROBE_MAX_WORDS = 1024
_COLD_PROBE_MIN_WORDS = 64
_COLD_PROBE_DIVISOR = 4
_COLD_SLOPE_MIN_WORD_DELTA = 8
_COLD_UNIT_RATE_TOLERANCE = 0.1
_STDERR_TAIL_BYTES = 2048
_BYTE_SIZE_RE = re.compile(r"^\d+(?:[kmg]ib)?$", re.IGNORECASE)
_UNIT_TOK_S = "tok/s"
_UNIT_REQ_S = "req/s"
_UNIT_Q_S = "q/s"
_UNIT_EMB_S = "emb/s"
_EMBGEMMA2_P0_ULTRA_SLA_MS = 2.5
# L3 Python HTTP /v1/embeddings envelope matches Phase 20 (2.0 ms C-ABI P0-Ultra SLA is enforced
# directly by l1_qwen_vit.json; solo L3 Python HTTP itself runs ~1.81 ms p50 / ~2.13 ms p95).
_QWEN4_COEXIST_P0_ULTRA_SLA_MS = _EMBGEMMA2_P0_ULTRA_SLA_MS
_QWEN4_DFLASH2_COEXIST_P0_ULTRA_SLA_MS = _QWEN4_COEXIST_P0_ULTRA_SLA_MS
_QWEN4_DFLASH2_COEXIST_MIN_PROBES = 30
_QWEN4_DFLASH2_IDLE_MAX_PASSES = 2
_HTTP_SERVICE_UNAVAILABLE = 503
_QWEN4_RAW_XML_LEAK_MARKERS = (
    "<tool_call",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
)
_QWEN4_L2_OFF_BASELINE_IDS: tuple[str, ...] = (
    "l2_tg256_b1_code_tok_s",
    "l2_tg256_b1_prose_tok_s",
    "l2_tg512_b1_tok_s",
    "l2_tg128_b1_prose_tok_s",
)
_QWEN4_4K_IMAGE_SIZE = 1024
_QWEN4_65K_IMAGE_SIZE = 4096
_QWEN4_4K_PATCHES = 4096
_QWEN4_65K_PATCHES = 65536
_QWEN4_TTFT_TARGET_TOKENS = 512
_QWEN4_PREFIX_CACHE_WORDS = 3968
_QWEN4_COEXIST_MIN_PROBES = 20
_QWEN4_COEXIST_ENTRY_TIMEOUT_S = 0.5
_QWEN4_COEXIST_ENTRY_POLL_S = 0.05
_QWEN4_COEXIST_PROBE_INTERVAL_S = 0.2
_EMBGEMMA2_DEFAULT_DIM = 768
_EMBGEMMA2_RERANK_DIM = 256
_EMBGEMMA2_B64_BATCH = 64
_EMBGEMMA2_SHORT_WORDS = 16
_EMBGEMMA2_BATCH_WORDS = 48
_EMBGEMMA2_TRIMODAL_AUDIO_S = 1.0
_EMBGEMMA2_RERANK_DOC_COUNT = 16
_EMBGEMMA2_HYBRID_TOP_N = 3
_EMBGEMMA2_HYBRID_OVERFETCH_FACTOR = 3
_RERANK_QUERY = "How do GPU green contexts and intra-layer preemption isolate P0-Ultra embedding latency from chat?"
_RERANK_DOCUMENTS: tuple[str, ...] = (
    (
        "NVIDIA CUDA Green Contexts partition GPU streaming multiprocessors into isolated execution pools so "
        "low-latency Pipeline B embeddings run without head-of-line blocking from Pipeline A autoregressive decoding."
    ),
    (
        "On GPUs with fewer than 64 streaming multiprocessors, intra-layer cooperative preemption yields Pipeline A "
        "between segmented decode graphlets so P0-Ultra B=1 embedding requests complete under 2 ms."
    ),
    (
        "Matryoshka Representation Learning slices 768-dimensional embeddings to 256 dimensions followed by L2 "
        "re-normalization for fast dense pre-filtering before cross-encoder reranking."
    ),
    (
        "Two-stage hybrid reranking runs Pipeline B dense cosine retrieval with 3x overfetch and rescores the top "
        "candidates on Pipeline A using a non-saturating cross-encoder logit margin."
    ),
    (
        "CUDA Graphs capture fixed-shape B=1 embedding forward passes after cuBLASLt workspace preparation to remove "
        "per-kernel host launch overhead."
    ),
    (
        "UsmConformerAudio processes 128-bin mel spectrograms through two stride-2 convolutions and twelve Macaron "
        "Conformer blocks with causal-left 12x24 local attention."
    ),
    (
        "Per-layer embeddings project input representations into every transformer layer and gate residual updates "
        "with GeGLU activations scaled by a learnable layer scalar."
    ),
    (
        "Two-level CUDA Virtual Memory Management reserves contiguous virtual arenas and dynamically maps 2 MiB "
        "physical pages from a shared reservoir without fragmentation."
    ),
    (
        "Sourdough bread fermentation develops complex organic acids when levain is retarded overnight at four "
        "degrees Celsius before baking in a preheated cast-iron Dutch oven."
    ),
    (
        "Botanical pruning of dormant apple orchards during late winter opens the canopy to sunlight and improves "
        "air circulation across fruiting spurs."
    ),
    (
        "Medieval maritime charts known as portolans used networks of rhumb lines radiating from compass roses to "
        "guide Mediterranean coastal navigation."
    ),
    (
        "Baroque harpsichord tuning systems such as Werckmeister III tempered fifths unevenly so each musical key "
        "retained a distinct harmonic color."
    ),
    (
        "Alpine glaciers carve U-shaped valleys and deposit unsorted terminal moraines as ice advances and retreats "
        "across bedrock ridges."
    ),
    (
        "Traditional indigo vat dyeing reduces insoluble blue pigment in an alkaline bath before atmospheric oxygen "
        "oxidizes the dye onto cotton fibers."
    ),
    (
        "Origami tessellations fold periodic geometric crease patterns from a single uncut sheet of paper using "
        "alternating mountain and valley folds."
    ),
    (
        "Tidal salt marshes buffer coastal storm surges and provide nursery habitats for juvenile crustaceans and "
        "migratory shorebirds."
    ),
)
_PPLX_SHORT_SLA_32G_MS = 3.0
_PPLX_SHORT_SLA_HIGH_BW_MS = 9.0
_PPLX_SHORT_SLA_5060TI_MS = 12.0
_PPLX_HIGH_BW_THRESHOLD_GBS = 600.0
_PPLX_32G_VRAM_THRESHOLD_MIB = 26_624.0
_PPLX_HIGH_SM_THRESHOLD = 64
_PPLX_MIN_SHORT_PASSES = 15
_PPLX_DEFAULT_PASSES_THRESHOLD = 5
_PPLX_OPTS_255_COUNT = 255
_PPLX_OPTS_255_TARGET_INDEX = 137
_PPLX_MULTI_QUESTION_COUNT = 8
_PPLX_MULTI_STATE_WORDS = 360
_PPLX_32G_PLUS_TIERS = frozenset({"32G", "48G", "96G"})
_PROMPT_WORDS = (
    "alpha",
    "amber",
    "anchor",
    "apple",
    "arch",
    "arrow",
    "atlas",
    "autumn",
    "badge",
    "basin",
    "beacon",
    "birch",
    "blade",
    "bloom",
    "boulder",
    "bridge",
    "brook",
    "cabin",
    "canyon",
    "cedar",
    "chalk",
    "cider",
    "cliff",
    "cloud",
    "clover",
    "cobalt",
    "comet",
    "copper",
    "coral",
    "crane",
    "creek",
    "crest",
    "crown",
    "crystal",
    "delta",
    "drift",
    "dune",
    "eagle",
    "ember",
    "falcon",
    "fern",
    "field",
    "flint",
    "forest",
    "forge",
    "frost",
    "garden",
    "glacier",
    "granite",
    "grove",
    "harbor",
    "hazel",
    "hearth",
    "horizon",
    "indigo",
    "island",
    "ivory",
    "jasper",
    "juniper",
    "kettle",
    "lagoon",
    "lantern",
    "laurel",
    "ledge",
)

_LLG_JSON_PROMPT = (
    "Output a JSON catalog of 5 European cities with country, population_k, and nested weather (temp_c, condition)."
)
_LLG_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "region": {"type": "string", "minLength": 3, "maxLength": 32},
        "cities": {
            "type": "array",
            "minItems": 4,
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 2, "maxLength": 24},
                    "country": {"type": "string", "minLength": 2, "maxLength": 24},
                    "population_k": {"type": "integer", "minimum": 100, "maximum": 20000},
                    "weather": {
                        "type": "object",
                        "properties": {
                            "temp_c": {"type": "integer", "minimum": -30, "maximum": 50},
                            "condition": {"type": "string", "enum": ["sunny", "cloudy", "rainy", "windy"]},
                        },
                        "required": ["temp_c", "condition"],
                        "additionalProperties": False,
                    },
                },
                "required": ["name", "country", "population_k", "weather"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["region", "cities"],
    "additionalProperties": False,
}

_LLG_TOOLS_PROMPT = (
    "Plan a 3-city business trip across Madrid, Paris, and Berlin: "
    "emit flight searches and hotel bookings for the legs."
)
_LLG_TOOLS_DEFS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search flights between two cities",
            "parameters": {
                "type": "object",
                "properties": {
                    "cabin": {
                        "type": "string",
                        "description": "Cabin class",
                        "enum": ["economy", "business", "first"],
                    },
                    "date": {"type": "string", "description": "Travel date"},
                    "destination": {"type": "string", "description": "Destination city"},
                    "origin": {"type": "string", "description": "Origin city"},
                    "passengers": {"type": "integer", "description": "Passenger count"},
                },
                "required": ["cabin", "date", "destination", "origin", "passengers"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_hotel",
            "description": "Book a hotel stay",
            "parameters": {
                "type": "object",
                "properties": {
                    "check_in": {"type": "string", "description": "Check-in date"},
                    "city": {"type": "string", "description": "Hotel city"},
                    "guests": {"type": "integer", "description": "Guest count"},
                    "nights": {"type": "integer", "description": "Night count"},
                    "wifi": {"type": "boolean", "description": "Require wifi"},
                },
                "required": ["check_in", "city", "guests", "nights", "wifi"],
                "additionalProperties": False,
            },
        },
    },
]

_PROSE_CORPUS_PROMPTS: tuple[str, ...] = (
    (
        "Write an in-depth technical design review of a replicated log-structured storage engine built on Raft "
        "consensus. Cover the write-ahead log framing format, CRC32C checksum verification on recovery, leader "
        "lease reads versus ReadIndex linearizability, snapshot transfer chunking over gRPC, and how LSM-tree "
        "leveled compaction interacts with write stalls and p99 tail latency under mixed point-lookup and range-scan "
        "workloads. Organize the review into clear technical subsections with concrete invariants."
    ),
    (
        "Explain the GPU memory hierarchy and kernel scheduling tradeoffs for quantized large language model "
        "inference on NVIDIA Blackwell architecture. Discuss how GDDR7 memory bandwidth bounds single-batch decode "
        "while Tensor Core throughput bounds long-context prefill, how warp-specialized TMA pipelines hide global "
        "memory latency behind shared-memory double buffering, why CUDA Graphs eliminate host launch overhead, "
        "and how paged KV caches prevent external fragmentation while preserving coalesced memory accesses."
    ),
    (
        "Provide a thorough engineering explanation of Linux virtual memory management for high-throughput "
        "inference servers. Walk through four-level page table translation, TLB reach with 4 KiB pages versus "
        "2 MiB huge pages, page fault overhead during cold mmap reads versus O_DIRECT asynchronous I/O with "
        "io_uring, mlock memory pinning constraints under RLIMIT_MEMLOCK, and how NUMA-aware thread pinning "
        "reduces cross-socket interconnect traffic during hybrid CPU-GPU execution."
    ),
    (
        "Write a detailed technical analysis of speculative decoding for autoregressive transformers. Explain "
        "how a lightweight multi-token prediction drafter proposes candidate continuations over frozen target "
        "KV states, how lossless rejection sampling guarantees identical output distributions at temperature "
        "greater than zero, why suffix-matching n-gram drafters accelerate structured code and repetitive edits, "
        "and how online acceptance-rate adaptation chooses draft length K across varying batch sizes."
    ),
)

_CODE_CORPUS_PROMPTS: tuple[str, ...] = (
    (
        "Refactor and extend the following C++20 lock-free single-producer single-consumer ring buffer to support "
        "bulk push/pop spans, cache-line padding to prevent false sharing, and unit test cases verifying "
        "acquire-release memory ordering:\n\n"
        "```cpp\n"
        "#include <atomic>\n"
        "#include <cstddef>\n"
        "#include <vector>\n\n"
        "template <typename T>\n"
        "class SpscRing {\n"
        " public:\n"
        "  explicit SpscRing(size_t capacity_pow2)\n"
        "      : mask_(capacity_pow2 - 1), buf_(capacity_pow2) {}\n\n"
        "  bool try_push(const T& item) {\n"
        "    const size_t h = head_.load(std::memory_order_relaxed);\n"
        "    const size_t next = (h + 1) & mask_;\n"
        "    if (next == tail_.load(std::memory_order_acquire)) return false;\n"
        "    buf_[h] = item;\n"
        "    head_.store(next, std::memory_order_release);\n"
        "    return true;\n"
        "  }\n\n"
        "  bool try_pop(T& out) {\n"
        "    const size_t t = tail_.load(std::memory_order_relaxed);\n"
        "    if (t == head_.load(std::memory_order_acquire)) return false;\n"
        "    out = buf_[t];\n"
        "    tail_.store((t + 1) & mask_, std::memory_order_release);\n"
        "    return true;\n"
        "  }\n\n"
        " private:\n"
        "  size_t mask_;\n"
        "  std::vector<T> buf_;\n"
        "  std::atomic<size_t> head_{0};\n"
        "  std::atomic<size_t> tail_{0};\n"
        "};\n"
        "```\n"
        "Write the complete updated C++20 header and a self-contained test harness."
    ),
    (
        "Extend the following Python 3.12 asyncio token-bucket rate limiter with per-tenant quotas, monotonic "
        "deadline cancellation, metrics export, and comprehensive pytest cases:\n\n"
        "```python\n"
        "from __future__ import annotations\n"
        "import asyncio\n"
        "import time\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class TokenBucket:\n"
        "    rate_per_sec: float\n"
        "    burst: float\n"
        "    tokens: float = 0.0\n"
        "    last_refill: float = 0.0\n\n"
        "    def __post_init__(self) -> None:\n"
        "        self.tokens = self.burst\n"
        "        self.last_refill = time.monotonic()\n\n"
        "    def _refill(self, now: float) -> None:\n"
        "        elapsed = max(0.0, now - self.last_refill)\n"
        "        self.tokens = min(self.burst, self.tokens + elapsed * self.rate_per_sec)\n"
        "        self.last_refill = now\n\n"
        "    async def acquire(self, cost: float = 1.0) -> None:\n"
        "        while True:\n"
        "            self._refill(time.monotonic())\n"
        "            if self.tokens >= cost:\n"
        "                self.tokens -= cost\n"
        "                return\n"
        "            wait_s = (cost - self.tokens) / self.rate_per_sec\n"
        "            await asyncio.sleep(wait_s)\n"
        "```\n"
        "Provide the full typed implementation and pytest suite."
    ),
    (
        "Complete and harden the following Python incremental HTTP/1.1 chunked-transfer SSE frame decoder to "
        "handle split CRLF boundaries, chunk extensions, multi-line SSE data fields, and strict framing validation:\n\n"
        "```python\n"
        "from __future__ import annotations\n\n"
        "class ChunkedSseDecoder:\n"
        "    def __init__(self) -> None:\n"
        "        self._buf = bytearray()\n"
        "        self._events: list[bytes] = []\n"
        "        self._done = False\n\n"
        "    def feed(self, chunk: bytes) -> list[bytes]:\n"
        "        self._buf.extend(chunk)\n"
        "        out = list(self._events)\n"
        "        self._events.clear()\n"
        "        return out\n"
        "```\n"
        "Implement the complete state machine with clear error handling and unit tests covering split chunks."
    ),
    (
        "Implement the missing `allocate`, `deallocate`, and `stats` methods of this C++20 fixed-size slab "
        "allocator with 64-byte alignment, intrusive freelist, and double-free detection in debug builds:\n\n"
        "```cpp\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <memory>\n"
        "#include <vector>\n\n"
        "struct SlabStats {\n"
        "  size_t capacity_slots = 0;\n"
        "  size_t live_slots = 0;\n"
        "  size_t peak_slots = 0;\n"
        "};\n\n"
        "class AlignedSlabPool {\n"
        " public:\n"
        "  AlignedSlabPool(size_t slot_bytes, size_t slot_count);\n"
        "  void* allocate();\n"
        "  void deallocate(void* ptr);\n"
        "  SlabStats stats() const;\n"
        " private:\n"
        "  size_t stride_ = 0;\n"
        "  size_t capacity_ = 0;\n"
        "  std::vector<std::byte> storage_;\n"
        "};\n"
        "```\n"
        "Write the full implementation plus unit tests verifying alignment, reuse, and exhaustion behavior."
    ),
)

_PROM_METRIC_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)")
_PROM_MODEL_LABEL_RE = re.compile(r'\bmodel="((?:\\.|[^"\\])*)"')
_VMHWM_RE = re.compile(r"^VmHWM:\s+(\d+)\s+kB$")


@dataclass(frozen=True)
class BenchStats:
    p50: float
    p95: float
    p99: float
    min: float
    iqr: float


@dataclass(frozen=True)
class Phase16MetricsSnapshot:
    decode_steps: float = 0.0
    spec_draft_tokens: float = 0.0
    spec_accepted_tokens: float = 0.0
    spec_verify_steps: float = 0.0
    spec_suffix_hits: float = 0.0
    spec_drafter_time_us: float = 0.0
    moe_gpu_time_us: float = 0.0
    moe_cpu_time_us: float = 0.0
    moe_cold_experts: float = 0.0
    vram_moe_bytes: float = 0.0
    moe_hot_experts: float = 0.0
    moe_total_experts: float = 0.0
    pinned_ram_peak_bytes: float = 0.0
    vram_weights_bytes: float = 0.0


@dataclass(frozen=True)
class Phase16CaseMetrics:
    decode_steps: int = 0
    spec_draft_tokens: int = 0
    spec_accepted_tokens: int = 0
    spec_verify_steps: int = 0
    spec_suffix_hits: int = 0
    spec_drafter_time_us: float = 0.0
    tokens_per_verify_step: float | None = None
    spec_acceptance_rate: float | None = None
    drafter_ms_per_step: float | None = None
    moe_gpu_time_us: float = 0.0
    moe_cpu_time_us: float = 0.0
    moe_cold_experts: int = 0
    moe_gpu_pct: float | None = None
    moe_cpu_pct: float | None = None
    vram_moe_mib: float | None = None
    moe_hot_experts: int | None = None
    moe_total_experts: int | None = None


@dataclass(frozen=True)
class PipeBMetricsSnapshot:
    embed_requests_total: float = 0.0
    embed_items_total: float = 0.0
    embed_graph_launches_total: float = 0.0
    embed_eager_launches_total: float = 0.0
    pipe_a_preempt_yields_total: float = 0.0
    green_ctx_active: int = 0
    green_ctx_p0_sms: int = 0
    green_ctx_backfill_sms: int = 0
    pinned_ram_peak_bytes: float = 0.0


@dataclass(frozen=True)
class PipeBCaseMetrics:
    embed_requests: int = 0
    embed_items: int = 0
    embed_graph_launches: int = 0
    embed_eager_launches: int = 0
    pipe_a_preempt_yields: int = 0
    green_ctx_active: int = 0
    green_ctx_p0_sms: int = 0
    green_ctx_backfill_sms: int = 0


@dataclass(frozen=True)
class GdnCacheMetricsSnapshot:
    evacuated_total: float = 0.0
    restored_total: float = 0.0
    live: int = 0
    evicted_total: float = 0.0
    pinned_bytes: float = 0.0
    vram_gdn_bytes: float = 0.0
    host_ple_bytes: float = 0.0


@dataclass(frozen=True)
class GdnCacheCaseMetrics:
    evacuated: int = 0
    restored: int = 0
    live: int = 0
    evicted: int = 0
    pinned_bytes: int = 0
    vram_gdn_mib: float | None = None
    host_ple_mib: float | None = None


@dataclass(frozen=True)
class ServeBenchConfig:
    url: str | None = None
    warp_bin: Path | None = None
    model_path: Path | None = None
    extra_model_paths: tuple[Path, ...] = ()
    coexist_model_id: str | None = None
    bind: str = "127.0.0.1"
    port: int = 8080
    api_key: str | None = None
    server_pid: int | None = None
    server_args: tuple[str, ...] = ()
    speculative: str | None = None
    kv_codec: str | None = None
    ple_placement: str | None = None
    moe_vram_budget: str | None = None
    startup_timeout_s: float = 180.0
    model_id: str | None = None
    cases: tuple[str, ...] | None = None
    include_vision: bool | None = None
    include_dflash2: bool | None = None
    warmup: int = 1
    passes: int = 5
    max_tokens: int = 128
    timeout_s: float = 120.0
    build_dir: Path = REPO_ROOT / "build"
    probe_bin: Path | None = None
    no_probe: bool = False
    no_nvml: bool = False
    device_index: int = 0
    build_type: str = "Release"
    active_weight_bytes: int | None = None
    l2_baseline_path: Path | None = None
    strict_overhead: bool = False
    output_path: Path | None = None


@dataclass
class _RunContext:
    client: KeepAliveHttpClient
    monitor: NvmlMonitor
    model_id: str
    server_pid: int | None
    warmup: int
    passes: int
    max_tokens: int
    gddr7_bw_gbs: float
    active_weight_bytes: int | None
    l2_baseline: dict[str, Any] | None
    tier: str | None = None
    vram_usable_mib: float = 0.0
    sm_count: int = 0
    coexist_chat_model_id: str = DEFAULT_L2_MODEL_ID
    coexist_classify_model_id: str = PPLX_DECIDER_MODEL_ID
    coexist_model_override: str | None = None
    coexist_models: tuple[str, ...] = ()
    nonce_counter: int = 1
    extra_body: dict[str, Any] = field(default_factory=dict)
    qwen4_tg_b1_dflash2_tok_s_p50: float | None = None

    def next_nonce(self) -> int:
        val = self.nonce_counter
        self.nonce_counter += 1
        return val


def _percentile(sorted_vals: list[float], p: float) -> float:
    pos = p * float(len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - float(lo)
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def compute_stats(samples: list[float]) -> BenchStats:
    """Compute min/p50/p95/p99/IQR using the same linear interpolation as src/bench/bench_core.cpp."""
    if not samples:
        raise ValueError("compute_stats requires at least one sample")
    if not all(math.isfinite(val) for val in samples):
        raise ValueError("compute_stats requires finite samples")
    sorted_vals = sorted(samples)
    p25 = _percentile(sorted_vals, 0.25)
    p75 = _percentile(sorted_vals, 0.75)
    return BenchStats(
        p50=_percentile(sorted_vals, 0.50),
        p95=_percentile(sorted_vals, 0.95),
        p99=_percentile(sorted_vals, 0.99),
        min=sorted_vals[0],
        iqr=p75 - p25,
    )


def is_embedding_gemma2_model(model_id: str | None) -> bool:
    """Return True if model_id refers to embeddinggemma-2 (normalized)."""
    if not model_id:
        return False
    normalized = model_id.strip().lower()
    return normalized in (EMBEDDING_GEMMA2_MODEL_ID, "embeddinggemma-2") or normalized.startswith("embeddinggemma-2:")


def _default_embgemma2_cases(
    *,
    has_extra_models: bool,
    coexist_models: tuple[str, ...],
) -> tuple[str, ...]:
    cases = list(L3_EMBGEMMA2_VALID_CASES)
    if coexist_models:
        if any(mid == DEFAULT_L2_MODEL_ID for mid in coexist_models):
            cases.append(L3_EMBGEMMA2_COEXIST_12B_CASE)
        if any(mid == GEMMA4_26B_MODEL_ID for mid in coexist_models):
            cases.append(L3_EMBGEMMA2_COEXIST_26B_CASE)
        if any(mid == PPLX_DECIDER_MODEL_ID for mid in coexist_models):
            cases.append(L3_EMBGEMMA2_HYBRID_RERANK_CASE)
        if len(cases) == len(L3_EMBGEMMA2_VALID_CASES) and has_extra_models:
            cases.append(L3_EMBGEMMA2_COEXIST_12B_CASE)
    elif has_extra_models:
        cases.append(L3_EMBGEMMA2_COEXIST_12B_CASE)
    return tuple(cases)


def _default_qwen4_cases(
    *,
    has_extra_models: bool,
    coexist_models: tuple[str, ...],
    include_vision: bool,
    include_dflash2: bool = False,
) -> tuple[str, ...]:
    has_embed = has_extra_models or any(is_embedding_gemma2_model(mid) for mid in coexist_models)
    cases = list(L3_QWEN4_TEXT_CASES)
    if include_dflash2:
        cases.extend(L3_QWEN4_DFLASH2_TEXT_CASES)
    if include_vision:
        cases.extend(L3_QWEN4_VISION_CASES)
    if has_embed:
        cases.append(L3_QWEN4_COEXIST_65K_CASE)
        if include_dflash2:
            cases.append(L3_QWEN4_COEXIST_DFLASH2_CASE)
    return tuple(cases)


def _default_gemma4_26b_cases(*, speculative: str | None, include_vision: bool) -> tuple[str, ...]:
    text_cases = L3_GEMMA4_26B_NON_MTP_CASES if speculative == "disabled" else L3_GEMMA4_26B_TEXT_CASES
    return (*text_cases, *L3_GEMMA4_26B_VISION_CASES) if include_vision else text_cases


def default_l3_cases(  # noqa: PLR0913
    model_id: str | None,
    *,
    has_extra_models: bool = False,
    coexist_models: tuple[str, ...] = (),
    speculative: str | None = None,
    include_vision: bool = True,
    include_dflash2: bool = False,
) -> tuple[str, ...]:
    """Return the default L3 case list for a target model."""
    if is_embedding_gemma2_model(model_id):
        return _default_embgemma2_cases(has_extra_models=has_extra_models, coexist_models=coexist_models)
    if model_id == PPLX_DECIDER_MODEL_ID:
        return L3_PPLX_ALL_CASES if has_extra_models else L3_PPLX_VALID_CASES
    if model_id == QWEN4_35B_MODEL_ID:
        return _default_qwen4_cases(
            has_extra_models=has_extra_models,
            coexist_models=coexist_models,
            include_vision=include_vision,
            include_dflash2=include_dflash2 or speculative == "enabled",
        )
    if model_id == GEMMA4_26B_MODEL_ID:
        return _default_gemma4_26b_cases(speculative=speculative, include_vision=include_vision)
    gemma12b_text: tuple[str, ...] = (
        L3_GEMMA4_12B_TEXT_ALL_CASES if speculative in ("enabled", "suffix_only") else L3_VALID_CASES
    )
    if model_id == DEFAULT_L2_MODEL_ID and include_vision:
        return (*gemma12b_text, *L3_GEMMA4_12B_MULTIMODAL_CASES)
    return gemma12b_text


def _valid_cases_for_model(model_id: str | None) -> tuple[str, ...]:
    if is_embedding_gemma2_model(model_id):
        return L3_EMBGEMMA2_ALL_CASES
    if model_id == PPLX_DECIDER_MODEL_ID:
        return L3_PPLX_ALL_CASES
    if model_id == QWEN4_35B_MODEL_ID:
        return L3_QWEN4_ALL_CASES
    if model_id == GEMMA4_26B_MODEL_ID:
        return L3_GEMMA4_26B_ALL_CASES
    return L3_GEMMA4_12B_ALL_CASES


def _split_raw_cases(csv: str) -> tuple[str, ...]:
    tokens = [raw.strip() for raw in csv.split(",")]
    if not tokens or any(not tok for tok in tokens):
        raise ValueError("--cases must not contain empty entries")
    return tuple(tokens)


def parse_l3_case_filter(  # noqa: PLR0913
    csv: str | None,
    *,
    model_id: str | None = None,
    has_extra_models: bool = False,
    speculative: str | None = None,
    include_vision: bool = True,
    include_dflash2: bool = False,
) -> tuple[str, ...]:
    """Validate and normalize a comma-separated L3 case filter."""
    valid_cases = _valid_cases_for_model(model_id)
    if not csv:
        return default_l3_cases(
            model_id,
            has_extra_models=has_extra_models,
            speculative=speculative,
            include_vision=include_vision,
            include_dflash2=include_dflash2,
        )
    seen: set[str] = set()
    for token in _split_raw_cases(csv):
        if token not in valid_cases:
            valid = ", ".join(valid_cases)
            raise ValueError(f"unsupported --cases entry {token!r} (expected subset of: {valid})")
        seen.add(token)
    return tuple(case for case in valid_cases if case in seen)


def compute_pplx_short_classify_sla_ms(
    *,
    tier: str | None,
    vram_usable_mib: float,
    sm_count: int,
    gddr7_bw_gbs: float,
) -> float:
    """Compute tier- and bandwidth-grounded P0-System1 short-prompt classify SLA (ms)."""
    if tier in _PPLX_32G_PLUS_TIERS or (tier is None and vram_usable_mib >= _PPLX_32G_VRAM_THRESHOLD_MIB):
        return _PPLX_SHORT_SLA_32G_MS
    if (math.isfinite(gddr7_bw_gbs) and gddr7_bw_gbs >= _PPLX_HIGH_BW_THRESHOLD_GBS) or (
        gddr7_bw_gbs <= 0.0 and sm_count >= _PPLX_HIGH_SM_THRESHOLD
    ):
        return _PPLX_SHORT_SLA_HIGH_BW_MS
    return _PPLX_SHORT_SLA_5060TI_MS


def compute_classify_mbu_pct(
    latency_p50_ms: float,
    gddr7_bw_gbs: float,
    active_weight_bytes: int,
) -> float | None:
    """Compute single-pass classify MBU% matching warp::compute_l2_classify_mbu_pct."""
    if (
        not math.isfinite(latency_p50_ms)
        or latency_p50_ms <= 0.0
        or not math.isfinite(gddr7_bw_gbs)
        or gddr7_bw_gbs <= 0.0
        or active_weight_bytes <= 0
    ):
        return None
    achieved_bw_gbs = float(active_weight_bytes) / (latency_p50_ms * 1e6)
    return (achieved_bw_gbs / gddr7_bw_gbs) * 100.0


def default_cold_word_budget(target_tokens: int) -> int:
    """Initial conservative word budget leaving headroom for chat template and framing tokens."""
    return max(8, target_tokens - _COLD_PROMPT_OVERHEAD_RESERVE)


def make_cold_prompt(
    target_tokens: int,
    *,
    nonce: int,
    suffix: str = "",
    word_budget: int | None = None,
) -> str:
    """Build a deterministic ~target_tokens prompt with a unique leading nonce to defeat prefix caching."""
    header = f"Benchmark run {nonce:06d} input sequence:"
    budget = max(1, word_budget) if word_budget is not None else default_cold_word_budget(target_tokens)
    n_words = len(_PROMPT_WORDS)
    stride = 7 + (nonce % 11) * 2
    offset = (nonce * 13) % n_words
    words = [_PROMPT_WORDS[(offset + i * stride) % n_words] for i in range(budget)]
    body = " ".join(words)
    tail = suffix or "Summarize the first three tokens."
    return f"{header} {body}. {tail}"


def _adjust_cold_word_budget(
    word_budget: int,
    observed_tokens: int,
    target_tokens: int,
    prev_sample: tuple[int, int] | None,
) -> int:
    if prev_sample is not None:
        prev_words, prev_tokens = prev_sample
        dw = word_budget - prev_words
        dt = observed_tokens - prev_tokens
        if abs(dw) >= _COLD_SLOPE_MIN_WORD_DELTA and dt * dw > 0:
            tok_per_word = dt / dw
            return max(1, round(word_budget + (target_tokens - observed_tokens) / tok_per_word))
    tok_per_word_est = observed_tokens / max(1, word_budget)
    if abs(tok_per_word_est - 1.0) > _COLD_UNIT_RATE_TOLERANCE:
        return max(1, (word_budget * target_tokens) // observed_tokens)
    return max(1, word_budget + (target_tokens - observed_tokens))


async def calibrate_cold_word_budget(
    send_prompt: Callable[[str], Awaitable[StreamMetrics]],
    *,
    target_tokens: int,
    warmup: int,
    next_nonce: Callable[[], int],
) -> int:
    """Run prefill warmup requests and self-calibrate word_budget to hit exact target_tokens."""
    word_budget = default_cold_word_budget(target_tokens)
    prev_sample: tuple[int, int] | None = None
    if target_tokens > _COLD_PROBE_MAX_WORDS:
        probe_words = min(_COLD_PROBE_MAX_WORDS, max(_COLD_PROBE_MIN_WORDS, target_tokens // _COLD_PROBE_DIVISOR))
        probe_prompt = make_cold_prompt(target_tokens, nonce=next_nonce(), word_budget=probe_words)
        probe_metrics = await send_prompt(probe_prompt)
        if probe_metrics.prompt_tokens > 0:
            word_budget = max(1, (probe_words * target_tokens) // probe_metrics.prompt_tokens)
            prev_sample = (probe_words, probe_metrics.prompt_tokens)
    needs_recheck = False
    for _ in range(warmup):
        prompt = make_cold_prompt(target_tokens, nonce=next_nonce(), word_budget=word_budget)
        metrics = await send_prompt(prompt)
        if metrics.prompt_tokens > 0 and metrics.prompt_tokens != target_tokens:
            next_budget = _adjust_cold_word_budget(word_budget, metrics.prompt_tokens, target_tokens, prev_sample)
            prev_sample = (word_budget, metrics.prompt_tokens)
            word_budget = next_budget
            needs_recheck = True
        else:
            needs_recheck = False
    if needs_recheck:
        prompt = make_cold_prompt(target_tokens, nonce=next_nonce(), word_budget=word_budget)
        metrics = await send_prompt(prompt)
        if metrics.prompt_tokens > 0 and metrics.prompt_tokens != target_tokens:
            word_budget = _adjust_cold_word_budget(word_budget, metrics.prompt_tokens, target_tokens, prev_sample)
    return word_budget


def make_decode_prompt(*, nonce: int, slot: int, prompt_tokens: int = 128) -> str:
    """Build a deterministic ~128-token prompt eliciting continuous prose without early EOS."""
    instruction = (
        f"Session {nonce:06d} stream {slot}. Write a detailed, uninterrupted technical monograph covering "
        "distributed consensus protocols, log-structured storage engines, GPU memory hierarchies, "
        "and optimizing compiler passes. Continue writing thorough paragraphs without summarizing or stopping early."
    )
    pad_words = max(16, prompt_tokens - 52)
    n_words = len(_PROMPT_WORDS)
    offset = (nonce * 17 + slot * 29) % n_words
    context = " ".join(_PROMPT_WORDS[(offset + i * 5) % n_words] for i in range(pad_words))
    return f"{instruction}\nReference terms: {context}."


def make_prose_corpus_prompt(*, nonce: int, slot: int) -> str:
    """Return a deterministic realistic technical prose prompt for speculative decode benchmarking."""
    body = _PROSE_CORPUS_PROMPTS[(nonce + slot) % len(_PROSE_CORPUS_PROMPTS)]
    return f"Technical review request #{nonce:06d} (stream {slot}). {body}"


def make_code_corpus_prompt(*, nonce: int, slot: int) -> str:
    """Return a deterministic realistic Python/C++ code prompt for speculative decode benchmarking."""
    body = _CODE_CORPUS_PROMPTS[(nonce + slot) % len(_CODE_CORPUS_PROMPTS)]
    return f"Engineering task #{nonce:06d} (stream {slot}). {body}"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _build_png_band_row(width: int, band: int, seed: int) -> bytes:
    row = bytearray(1 + width * _PNG_RGB_CHANNELS)
    r_base = (band * 17 + seed * 31) & 0xFF
    g_base = (band * 29 + seed * 13) & 0xFF
    b_base = (band * 43 + seed * 7) & 0xFF
    for x in range(width):
        pos = 1 + x * _PNG_RGB_CHANNELS
        block = (x // _PNG_BAND_HEIGHT) & 1
        row[pos] = (r_base + (x * 255) // width) & 0xFF
        row[pos + 1] = (g_base ^ (0x55 if block else 0xAA)) & 0xFF
        row[pos + 2] = (b_base + ((x * 3) & 0xFF)) & 0xFF
    return bytes(row)


def make_deterministic_png_bytes(width: int, height: int, *, seed: int = 0) -> bytes:
    """Generate a deterministic 8-bit RGB PNG in memory using only Python stdlib (zlib + struct)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"PNG dimensions must be positive, got {width}x{height}")
    ihdr = struct.pack(">IIBBBBB", width, height, _PNG_BIT_DEPTH, _PNG_COLOR_RGB, 0, 0, 0)
    bands = [_build_png_band_row(width, band, seed) for band in range(_PNG_BAND_COUNT)]
    first_row = bytearray(bands[0])
    seed_bytes = struct.pack(">I", seed & 0xFFFFFFFF)
    for idx in range(min(len(seed_bytes), width * _PNG_RGB_CHANNELS)):
        first_row[1 + idx] ^= seed_bytes[idx]
    rows = [bytes(first_row), *(bands[(y // _PNG_BAND_HEIGHT) % _PNG_BAND_COUNT] for y in range(1, height))]
    idat = zlib.compress(b"".join(rows), level=1)
    return _PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def make_deterministic_png_data_uri(width: int, height: int, *, seed: int = 0) -> str:
    """Return a deterministic inline data:image/png;base64,... URI."""
    encoded = base64.b64encode(make_deterministic_png_bytes(width, height, seed=seed)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def make_deterministic_wav_bytes(
    duration_s: float = _WAV_DEFAULT_DURATION_S,
    *,
    sample_rate: int = _WAV_SAMPLE_RATE,
    seed: int = 0,
) -> bytes:
    """Generate a deterministic 16-bit mono PCM WAV in memory using only Python stdlib."""
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"WAV duration_s must be finite and positive, got {duration_s}")
    if sample_rate <= 0:
        raise ValueError(f"WAV sample_rate must be positive, got {sample_rate}")
    total_samples = max(1, round(duration_s * float(sample_rate)))
    period = min(total_samples, _WAV_PERIOD_SAMPLES)
    freq = _WAV_BASE_FREQ_HZ + float(seed % _WAV_FREQ_MOD) * _WAV_FREQ_STEP_HZ
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / float(sample_rate)

    base_block = array.array(
        "h",
        (
            round(
                _WAV_INT16_MAX
                * (
                    _WAV_PRIMARY_AMP * math.sin(two_pi * freq * float(i) * inv_sr)
                    + _WAV_HARMONIC_AMP * math.sin(two_pi * (2.0 * freq) * float(i) * inv_sr)
                )
            )
            for i in range(period)
        ),
    )
    if sys.byteorder != "little":
        base_block.byteswap()
    block_bytes = base_block.tobytes()
    full_repeats, rem_samples = divmod(total_samples, period)
    pcm = bytearray(block_bytes * full_repeats)
    if rem_samples:
        pcm.extend(block_bytes[: rem_samples * _WAV_BYTES_PER_SAMPLE])

    seed_mix = (seed * 0x9E3779B1) & 0xFFFFFFFF
    for idx in range(min(_WAV_SEED_SAMPLES, total_samples)):
        off = idx * _WAV_BYTES_PER_SAMPLE
        sample = struct.unpack_from("<h", pcm, off)[0]
        delta = ((seed_mix >> (idx * 8)) & 0x7F) - 64
        clamped = max(-_WAV_INT16_MAX, min(_WAV_INT16_MAX, sample + delta))
        struct.pack_into("<h", pcm, off, clamped)

    data_size = len(pcm)
    byte_rate = sample_rate * _WAV_CHANNELS * _WAV_BYTES_PER_SAMPLE
    block_align = _WAV_CHANNELS * _WAV_BYTES_PER_SAMPLE
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        _WAV_RIFF_HEADER_OVERHEAD + data_size,
        b"WAVE",
        b"fmt ",
        _WAV_FMT_CHUNK_SIZE,
        _WAV_PCM_FORMAT,
        _WAV_CHANNELS,
        sample_rate,
        byte_rate,
        block_align,
        _WAV_BITS_PER_SAMPLE,
        b"data",
        data_size,
    )
    return header + bytes(pcm)


def make_deterministic_wav_base64(
    duration_s: float = _WAV_DEFAULT_DURATION_S,
    *,
    sample_rate: int = _WAV_SAMPLE_RATE,
    seed: int = 0,
) -> str:
    """Return a deterministic raw Base64-encoded 16-bit mono PCM WAV payload."""
    return base64.b64encode(make_deterministic_wav_bytes(duration_s, sample_rate=sample_rate, seed=seed)).decode(
        "ascii"
    )


def _count_post_start_decode_tokens(item: StreamMetrics, t_dec_start: int) -> float:
    post_deltas = sum(1 for ts in item.token_ts_ns[1:] if ts > t_dec_start)
    if post_deltas == 0:
        return 0.0
    if item.completion_tokens > 0 and item.emitted_deltas > 1 and item.emitted_deltas != item.completion_tokens:
        return float(post_deltas) * float(item.completion_tokens - 1) / float(item.emitted_deltas - 1)
    return float(post_deltas)


def _effective_completion_tokens(item: StreamMetrics) -> int:
    return item.completion_tokens if item.completion_tokens > 0 else item.emitted_deltas


def _collect_valid_decode_items(
    metrics_list: list[StreamMetrics],
) -> tuple[list[tuple[StreamMetrics, int]], list[int]]:
    valid_items: list[tuple[StreamMetrics, int]] = []
    first_ns_vals: list[int] = []
    for item in metrics_list:
        if item.first_token_ns > 0:
            first_ns_vals.append(item.first_token_ns)
        toks = _effective_completion_tokens(item)
        if toks >= _MIN_DECODE_TOKENS and item.first_token_ns > 0 and item.last_token_ns > item.first_token_ns:
            valid_items.append((item, toks))
    return valid_items, first_ns_vals


def _compute_post_stagger_tok_s(
    valid_items: list[tuple[StreamMetrics, int]],
    first_ns_vals: list[int],
    last_ns_vals: list[int],
) -> float | None:
    if not all(item.token_ts_ns for item, _ in valid_items):
        return None
    t_dec_start = max(first_ns_vals)
    t_dec_end = max(last_ns_vals)
    if t_dec_end <= t_dec_start:
        return None
    post_tokens = sum(_count_post_start_decode_tokens(item, t_dec_start) for item, _ in valid_items)
    if post_tokens <= 0.0:
        return None
    decode_sec = max((t_dec_end - t_dec_start) / 1e9, _MIN_OVERHEAD_BASE)
    return post_tokens / decode_sec


def compute_batch_decode_tok_s(metrics_list: list[StreamMetrics]) -> float:
    """Compute aggregate decode tok/s across B concurrent streams excluding prefill TTFT and B>1 stagger."""
    if not metrics_list:
        return 0.0
    valid_items, first_ns_vals = _collect_valid_decode_items(metrics_list)
    if not valid_items:
        total_tokens = sum(_effective_completion_tokens(item) for item in metrics_list)
        max_e2e_sec = max(max(item.e2e_ms for item in metrics_list) / 1e3, _MIN_OVERHEAD_BASE)
        return float(total_tokens) / max_e2e_sec

    last_ns_vals = [item.last_token_ns for item, _ in valid_items]
    if len(metrics_list) > 1:
        stagger_free = _compute_post_stagger_tok_s(valid_items, first_ns_vals, last_ns_vals)
        if stagger_free is not None:
            return stagger_free

    total_decode_tokens = sum(toks - 1 for _, toks in valid_items)
    valid_first_ns = [item.first_token_ns for item, _ in valid_items]
    decode_sec = max((max(last_ns_vals) - min(valid_first_ns)) / 1e9, _MIN_OVERHEAD_BASE)
    return float(total_decode_tokens) / decode_sec


def collect_batch_decode_itl_ms(metrics_list: list[StreamMetrics]) -> list[float]:
    """Collect per-stream decode ITL samples (ms), skipping B>1 intervals straddling prefill stagger."""
    if len(metrics_list) <= 1:
        return [itl for item in metrics_list for itl in item.itl_ms_list]

    first_ns_vals = [item.first_token_ns for item in metrics_list if item.first_token_ns > 0]
    if not first_ns_vals or not any(item.token_ts_ns for item in metrics_list):
        return [itl for item in metrics_list for itl in item.itl_ms_list]

    t_dec_start = max(first_ns_vals)
    samples: list[float] = []
    for item in metrics_list:
        ts = item.token_ts_ns
        if len(ts) < _MIN_DECODE_TOKENS:
            continue
        samples.extend(
            max(0.0, (ts[idx] - ts[idx - 1]) / 1e6) for idx in range(1, len(ts)) if ts[idx - 1] >= t_dec_start
        )
    return samples


def compute_decode_mbu_pct(
    tok_s_total: float,
    gddr7_bw_gbs: float,
    active_weight_bytes: int,
    active_kv_bytes_per_seq: int,
    batch_size: int,
) -> float | None:
    """Compute decode MBU% matching warp::compute_l2_decode_mbu_pct in src/bench/bench_core.cpp."""
    if (
        not math.isfinite(tok_s_total)
        or tok_s_total <= 0.0
        or not math.isfinite(gddr7_bw_gbs)
        or gddr7_bw_gbs <= 0.0
        or batch_size <= 0
        or (active_weight_bytes <= 0 and active_kv_bytes_per_seq <= 0)
    ):
        return None
    step_bytes = float(active_weight_bytes) + float(batch_size) * float(active_kv_bytes_per_seq)
    steps_per_sec = tok_s_total / float(batch_size)
    achieved_bw_gbs = (steps_per_sec * step_bytes) / 1e9
    return (achieved_bw_gbs / gddr7_bw_gbs) * 100.0


def _read_single_pid_vm_hwm_kib(pid: int, proc_root: Path) -> int:
    try:
        text = (proc_root / str(pid) / "status").read_text(encoding="utf-8")
    except OSError:
        return 0
    for line in text.splitlines():
        match = _VMHWM_RE.match(line.strip())
        if match:
            return int(match.group(1))
    return 0


def read_proc_vm_hwm_mib(pid: int | None, *, proc_root: Path = Path("/proc")) -> float:
    """Sum Linux /proc/<pid>/status VmHWM (peak RSS) in MiB across ``pid``'s process tree."""
    if pid is None or pid <= 0:
        return 0.0
    members = collect_process_tree_pids(pid, proc_root)
    total_kib = sum(_read_single_pid_vm_hwm_kib(member, proc_root) for member in members)
    return float(total_kib) / 1024.0


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract numeric Prometheus metric values keyed by metric name."""
    values: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_METRIC_RE.match(line)
        if not match:
            continue
        try:
            val = float(match.group(2))
        except ValueError:
            continue
        if math.isfinite(val):
            name = match.group(1)
            values[name] = max(values.get(name, 0.0), val)
    return values


def _parse_prometheus_model_line(line: str, prefix: str, model_id: str) -> float | None:
    if not line or line.startswith("#") or not line.startswith(prefix):
        return None
    brace_end = line.find("}")
    label_match = _PROM_MODEL_LABEL_RE.search(line[len(prefix) : brace_end]) if brace_end != -1 else None
    if not label_match:
        return None
    parsed_model = label_match.group(1).replace('\\"', '"').replace("\\\\", "\\")
    if parsed_model != model_id:
        return None
    rest = line[brace_end + 1 :].strip().split(None, 1)
    if not rest:
        return None
    try:
        val = float(rest[0])
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_prometheus_model_metric(text: str, metric_name: str, model_id: str) -> float | None:
    """Extract a numeric Prometheus metric matching metric_name and label model=<model_id>."""
    prefix = f"{metric_name}{{"
    for raw_line in text.splitlines():
        val = _parse_prometheus_model_line(raw_line.strip(), prefix, model_id)
        if val is not None:
            return val
    return None


async def scrape_prometheus_text(client: KeepAliveHttpClient) -> str:
    """Fetch raw GET /metrics text (empty string if unavailable)."""
    try:
        status, text = await client.get_text("/metrics")
    except (OSError, ValueError):
        return ""
    return text if status == _HTTP_OK else ""


async def scrape_prometheus_metrics(client: KeepAliveHttpClient) -> dict[str, float]:
    """Fetch GET /metrics and return parsed numeric gauges (empty dict if unavailable)."""
    text = await scrape_prometheus_text(client)
    return parse_prometheus_metrics(text) if text else {}


def _find_metric_by_suffix(metrics: dict[str, float], *suffixes: str) -> float | None:
    for suffix in suffixes:
        for name, val in metrics.items():
            if name == suffix or name.endswith(f"_{suffix}"):
                return val
    return None


def _extract_metric_by_suffix(metrics: dict[str, float], suffix: str) -> float:
    val = _find_metric_by_suffix(metrics, suffix)
    return val if val is not None else 0.0


def _pick_model_or_engine_metric(
    prom_text: str,
    prom: dict[str, float],
    *,
    model_metric: str,
    engine_metric: str | None,
    model_id: str | None,
) -> float:
    if model_id:
        labeled = parse_prometheus_model_metric(prom_text, model_metric, model_id)
        if labeled is not None:
            return labeled
    if model_metric in prom:
        return prom[model_metric]
    if engine_metric is not None and engine_metric in prom:
        return prom[engine_metric]
    return 0.0


def parse_phase16_metrics(prom_text: str, *, model_id: str | None = None) -> Phase16MetricsSnapshot:
    """Parse Phase 16 speculative and MoE Prometheus counters/gauges from GET /metrics text."""
    if not prom_text:
        return Phase16MetricsSnapshot()
    prom = parse_prometheus_metrics(prom_text)
    decode_steps = _find_metric_by_suffix(prom, "decode_steps", "decode_steps_total") or 0.0
    vram_moe_bytes = _pick_model_or_engine_metric(
        prom_text,
        prom,
        model_metric="warp_model_vram_moe_bytes",
        engine_metric="warp_engine_vram_moe_bytes",
        model_id=model_id,
    )
    vram_weights_bytes = _pick_model_or_engine_metric(
        prom_text,
        prom,
        model_metric="warp_model_vram_weights_bytes",
        engine_metric="warp_engine_vram_weights_bytes",
        model_id=model_id,
    )
    if vram_weights_bytes <= 0.0:
        vram_weights_bytes = _extract_metric_by_suffix(prom, "vram_weights_bytes")
    return Phase16MetricsSnapshot(
        decode_steps=decode_steps,
        spec_draft_tokens=prom.get("warp_engine_spec_draft_tokens_total", 0.0),
        spec_accepted_tokens=prom.get("warp_engine_spec_accepted_tokens_total", 0.0),
        spec_verify_steps=prom.get("warp_engine_spec_verify_steps_total", 0.0),
        spec_suffix_hits=prom.get("warp_engine_spec_suffix_hits_total", 0.0),
        spec_drafter_time_us=prom.get("warp_engine_spec_drafter_time_us_total", 0.0),
        moe_gpu_time_us=prom.get("warp_engine_moe_gpu_time_us_total", 0.0),
        moe_cpu_time_us=prom.get("warp_engine_moe_cpu_time_us_total", 0.0),
        moe_cold_experts=prom.get("warp_engine_moe_cold_experts_total", 0.0),
        vram_moe_bytes=vram_moe_bytes,
        moe_hot_experts=_pick_model_or_engine_metric(
            prom_text,
            prom,
            model_metric="warp_model_moe_hot_experts",
            engine_metric=None,
            model_id=model_id,
        ),
        moe_total_experts=_pick_model_or_engine_metric(
            prom_text,
            prom,
            model_metric="warp_model_moe_total_experts",
            engine_metric=None,
            model_id=model_id,
        ),
        pinned_ram_peak_bytes=_extract_metric_by_suffix(prom, "pinned_ram_peak_bytes"),
        vram_weights_bytes=vram_weights_bytes,
    )


def compute_phase16_metrics_delta(
    before: Phase16MetricsSnapshot,
    after: Phase16MetricsSnapshot,
) -> Phase16CaseMetrics:
    """Compute per-case speculative and MoE telemetry deltas between before/after /metrics scrapes."""
    decode_steps = max(0, round(after.decode_steps - before.decode_steps))
    draft_d = max(0.0, after.spec_draft_tokens - before.spec_draft_tokens)
    accepted_d = max(0.0, after.spec_accepted_tokens - before.spec_accepted_tokens)
    verify_d = max(0.0, after.spec_verify_steps - before.spec_verify_steps)
    suffix_d = max(0.0, after.spec_suffix_hits - before.spec_suffix_hits)
    drafter_us_d = max(0.0, after.spec_drafter_time_us - before.spec_drafter_time_us)
    moe_gpu_us_d = max(0.0, after.moe_gpu_time_us - before.moe_gpu_time_us)
    moe_cpu_us_d = max(0.0, after.moe_cpu_time_us - before.moe_cpu_time_us)
    moe_cold_d = max(0, round(after.moe_cold_experts - before.moe_cold_experts))

    tau = (1.0 + (accepted_d / verify_d)) if verify_d > 0.0 else None
    accept_rate = (accepted_d / draft_d) if draft_d > 0.0 else None
    drafter_ms = ((drafter_us_d / 1000.0) / verify_d) if verify_d > 0.0 else None

    moe_total_us = moe_gpu_us_d + moe_cpu_us_d
    moe_gpu_pct = ((moe_gpu_us_d / moe_total_us) * 100.0) if moe_total_us > 0.0 else None
    moe_cpu_pct = ((moe_cpu_us_d / moe_total_us) * 100.0) if moe_total_us > 0.0 else None
    vram_moe_mib = (after.vram_moe_bytes / _BYTES_PER_MIB) if after.vram_moe_bytes > 0.0 else None
    moe_hot = round(after.moe_hot_experts) if after.moe_total_experts > 0.0 else None
    moe_total = round(after.moe_total_experts) if after.moe_total_experts > 0.0 else None

    return Phase16CaseMetrics(
        decode_steps=decode_steps,
        spec_draft_tokens=round(draft_d),
        spec_accepted_tokens=round(accepted_d),
        spec_verify_steps=round(verify_d),
        spec_suffix_hits=round(suffix_d),
        spec_drafter_time_us=drafter_us_d,
        tokens_per_verify_step=tau,
        spec_acceptance_rate=accept_rate,
        drafter_ms_per_step=drafter_ms,
        moe_gpu_time_us=moe_gpu_us_d,
        moe_cpu_time_us=moe_cpu_us_d,
        moe_cold_experts=moe_cold_d,
        moe_gpu_pct=moe_gpu_pct,
        moe_cpu_pct=moe_cpu_pct,
        vram_moe_mib=vram_moe_mib,
        moe_hot_experts=moe_hot,
        moe_total_experts=moe_total,
    )


def _has_phase16_metrics(delta: Phase16CaseMetrics) -> bool:
    return (
        any(
            val is not None
            for val in (
                delta.tokens_per_verify_step,
                delta.spec_acceptance_rate,
                delta.moe_gpu_pct,
                delta.vram_moe_mib,
                delta.moe_total_experts,
            )
        )
        or delta.moe_cold_experts > 0
    )


def build_phase16_case_extras(
    delta: Phase16CaseMetrics,
    *,
    vram_peak_mib: float,
    rss_peak_mib: float,
    vm_lck_peak_mib: float = 0.0,
    force_include: bool = False,
) -> dict[str, int | float] | None:
    """Build optional L3 case 'extras' dictionary with speculative, MoE, and RAM/VRAM metrics."""
    if not force_include and not _has_phase16_metrics(delta) and vm_lck_peak_mib <= 0.0:
        return None
    extras: dict[str, int | float] = {
        "rss_peak_mib": rss_peak_mib,
        "vram_peak_mib": vram_peak_mib,
    }
    if vm_lck_peak_mib > 0.0:
        extras["vm_lck_peak_mib"] = vm_lck_peak_mib
    if delta.tokens_per_verify_step is not None:
        extras["tokens_per_verify_step"] = delta.tokens_per_verify_step
        extras["spec_draft_tokens"] = delta.spec_draft_tokens
        extras["spec_accepted_tokens"] = delta.spec_accepted_tokens
        extras["spec_verify_steps"] = delta.spec_verify_steps
        extras["spec_suffix_hits"] = delta.spec_suffix_hits
    if delta.spec_acceptance_rate is not None:
        extras["spec_acceptance_rate"] = delta.spec_acceptance_rate
    if delta.drafter_ms_per_step is not None:
        extras["drafter_ms_per_step"] = delta.drafter_ms_per_step
    if delta.moe_gpu_pct is not None and delta.moe_cpu_pct is not None:
        extras["moe_gpu_pct"] = delta.moe_gpu_pct
        extras["moe_cpu_pct"] = delta.moe_cpu_pct
    if delta.moe_cold_experts > 0 or delta.moe_total_experts is not None:
        extras["moe_cold_experts"] = delta.moe_cold_experts
    if delta.vram_moe_mib is not None:
        extras["vram_moe_mib"] = delta.vram_moe_mib
    if delta.moe_hot_experts is not None and delta.moe_total_experts is not None:
        extras["moe_hot_experts"] = delta.moe_hot_experts
        extras["moe_total_experts"] = delta.moe_total_experts
    return extras


async def scrape_phase16_metrics(client: KeepAliveHttpClient, *, model_id: str | None = None) -> Phase16MetricsSnapshot:
    """Fetch GET /metrics and parse Phase 16 speculative and MoE counters/gauges."""
    return parse_phase16_metrics(await scrape_prometheus_text(client), model_id=model_id)


def parse_pipe_b_metrics(prom_text: str) -> PipeBMetricsSnapshot:
    """Parse all 8 Phase 20 Pipeline B and Green Context Prometheus metrics from GET /metrics."""
    if not prom_text:
        return PipeBMetricsSnapshot()
    prom = parse_prometheus_metrics(prom_text)
    return PipeBMetricsSnapshot(
        embed_requests_total=prom.get("warp_embed_requests_total", 0.0),
        embed_items_total=prom.get("warp_embed_items_total", 0.0),
        embed_graph_launches_total=prom.get("warp_embed_graph_launches_total", 0.0),
        embed_eager_launches_total=prom.get("warp_embed_eager_launches_total", 0.0),
        pipe_a_preempt_yields_total=prom.get("warp_pipe_a_preempt_yields_total", 0.0),
        green_ctx_active=round(prom.get("warp_green_ctx_active", 0.0)),
        green_ctx_p0_sms=round(prom.get("warp_green_ctx_p0_sms", 0.0)),
        green_ctx_backfill_sms=round(prom.get("warp_green_ctx_backfill_sms", 0.0)),
        pinned_ram_peak_bytes=_extract_metric_by_suffix(prom, "pinned_ram_peak_bytes"),
    )


def compute_pipe_b_metrics_delta(
    before: PipeBMetricsSnapshot,
    after: PipeBMetricsSnapshot,
) -> PipeBCaseMetrics:
    """Compute per-case Pipeline B counter deltas and Green Context gauge snapshot."""
    return PipeBCaseMetrics(
        embed_requests=max(0, round(after.embed_requests_total - before.embed_requests_total)),
        embed_items=max(0, round(after.embed_items_total - before.embed_items_total)),
        embed_graph_launches=max(0, round(after.embed_graph_launches_total - before.embed_graph_launches_total)),
        embed_eager_launches=max(0, round(after.embed_eager_launches_total - before.embed_eager_launches_total)),
        pipe_a_preempt_yields=max(0, round(after.pipe_a_preempt_yields_total - before.pipe_a_preempt_yields_total)),
        green_ctx_active=after.green_ctx_active,
        green_ctx_p0_sms=after.green_ctx_p0_sms,
        green_ctx_backfill_sms=after.green_ctx_backfill_sms,
    )


def build_pipe_b_case_extras(
    delta: PipeBCaseMetrics,
    *,
    vram_peak_mib: float,
    rss_peak_mib: float,
    vm_lck_peak_mib: float = 0.0,
    pipe_a_decode_tok_s: float | None = None,
) -> dict[str, int | float]:
    """Build L3 case 'extras' dictionary for Pipeline B embedding, rerank, and coexistence cases."""
    extras: dict[str, int | float] = {
        "embed_eager_launches": delta.embed_eager_launches,
        "embed_graph_launches": delta.embed_graph_launches,
        "embed_items": delta.embed_items,
        "embed_requests": delta.embed_requests,
        "green_ctx_active": delta.green_ctx_active,
        "pipe_a_preempt_yields": delta.pipe_a_preempt_yields,
        "rss_peak_mib": rss_peak_mib,
        "vram_peak_mib": vram_peak_mib,
    }
    if delta.green_ctx_p0_sms > 0:
        extras["green_ctx_p0_sms"] = delta.green_ctx_p0_sms
    if delta.green_ctx_backfill_sms > 0:
        extras["green_ctx_backfill_sms"] = delta.green_ctx_backfill_sms
    if vm_lck_peak_mib > 0.0:
        extras["vm_lck_peak_mib"] = vm_lck_peak_mib
    if pipe_a_decode_tok_s is not None:
        extras["pipe_a_decode_tok_s"] = pipe_a_decode_tok_s
    return extras


def parse_gdn_cache_metrics(prom_text: str, *, model_id: str | None = None) -> GdnCacheMetricsSnapshot:
    """Parse the 5 GDN/PLE Prefix Cache snapshot Prometheus metrics plus GDN/PLE gauges."""
    if not prom_text:
        return GdnCacheMetricsSnapshot()
    prom = parse_prometheus_metrics(prom_text)
    vram_gdn_bytes = _pick_model_or_engine_metric(
        prom_text,
        prom,
        model_metric="warp_model_vram_gdn_bytes",
        engine_metric="warp_engine_vram_gdn_bytes",
        model_id=model_id,
    )
    host_ple_bytes = _pick_model_or_engine_metric(
        prom_text,
        prom,
        model_metric="warp_model_host_ple_bytes",
        engine_metric="warp_engine_host_ple_bytes",
        model_id=model_id,
    )
    return GdnCacheMetricsSnapshot(
        evacuated_total=_extract_metric_by_suffix(prom, "gdn_snapshots_evacuated_total"),
        restored_total=_extract_metric_by_suffix(prom, "gdn_snapshots_restored_total"),
        live=round(_extract_metric_by_suffix(prom, "gdn_snapshots_live")),
        evicted_total=_extract_metric_by_suffix(prom, "gdn_snapshots_evicted_total"),
        pinned_bytes=_extract_metric_by_suffix(prom, "gdn_snapshots_pinned_bytes"),
        vram_gdn_bytes=vram_gdn_bytes,
        host_ple_bytes=host_ple_bytes,
    )


def compute_gdn_cache_metrics_delta(
    before: GdnCacheMetricsSnapshot,
    after: GdnCacheMetricsSnapshot,
) -> GdnCacheCaseMetrics:
    """Compute per-case GDN/PLE Prefix Cache counter deltas and gauge snapshots."""
    return GdnCacheCaseMetrics(
        evacuated=max(0, round(after.evacuated_total - before.evacuated_total)),
        restored=max(0, round(after.restored_total - before.restored_total)),
        live=after.live,
        evicted=max(0, round(after.evicted_total - before.evicted_total)),
        pinned_bytes=max(0, round(after.pinned_bytes)),
        vram_gdn_mib=(after.vram_gdn_bytes / _BYTES_PER_MIB) if after.vram_gdn_bytes > 0.0 else None,
        host_ple_mib=(after.host_ple_bytes / _BYTES_PER_MIB) if after.host_ple_bytes > 0.0 else None,
    )


def merge_gdn_cache_extras(
    extras: dict[str, int | float] | None,
    delta: GdnCacheCaseMetrics,
) -> dict[str, int | float]:
    """Attach the 5 GDN/PLE Prefix Cache counters and optional memory gauges to case extras."""
    merged: dict[str, int | float] = dict(extras) if extras is not None else {}
    merged["gdn_snapshots_evacuated"] = delta.evacuated
    merged["gdn_snapshots_restored"] = delta.restored
    merged["gdn_snapshots_live"] = delta.live
    merged["gdn_snapshots_evicted"] = delta.evicted
    merged["gdn_snapshots_pinned_bytes"] = delta.pinned_bytes
    if delta.vram_gdn_mib is not None:
        merged["vram_gdn_mib"] = delta.vram_gdn_mib
    if delta.host_ple_mib is not None:
        merged["host_ple_mib"] = delta.host_ple_mib
    return merged


def read_warp_header_sha256(warp_path: Path) -> str | None:
    """Read the 32-byte header SHA-256 hex digest from a .warp v1 file."""
    with warp_path.open("rb") as handle:
        actual_size = os.fstat(handle.fileno()).st_size
        header_bytes = handle.read(WARP_FILE_HEADER_STRUCT.size)
        if len(header_bytes) != WARP_FILE_HEADER_STRUCT.size:
            return None
        magic, version, _, _, section_count, _, file_size, sha256_bytes, _ = WARP_FILE_HEADER_STRUCT.unpack(
            header_bytes
        )
        if (
            magic != WARP_MAGIC
            or version != WARP_VERSION
            or not (1 <= section_count <= WARP_MAX_SECTIONS)
            or actual_size < WARP_HEADER_SIZE
            or file_size != actual_size
        ):
            return None
        return bytes(sha256_bytes).hex()


def _detect_git_sha() -> str:
    # Fixed git command with explicit arguments (no shell).
    proc = subprocess.run(  # noqa: S603
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "unknown"


def run_warp_probe(probe_bin: Path) -> dict[str, Any]:
    """Run warp-probe --skip-benchmarks --json and return the parsed JSON object."""
    # Fixed local binary invocation with explicit argument list (no shell).
    proc = subprocess.run(  # noqa: S603
        [str(probe_bin.resolve()), "--skip-benchmarks", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"warp-probe failed: {detail}")
    data = json.loads(proc.stdout)
    if not isinstance(data, dict):
        raise ValueError("warp-probe JSON output must be an object")
    return data


def _extract_gddr7_bw(doc: dict[str, Any] | None) -> float:
    if not isinstance(doc, dict):
        return 0.0
    roofline = doc.get("prober_roofline")
    if isinstance(roofline, dict):
        bw = roofline.get("gddr7_bw_gbs")
        if isinstance(bw, (int, float)) and not isinstance(bw, bool) and math.isfinite(bw) and bw > 0.0:
            return float(bw)
    return 0.0


def _extract_vram_usable_mib(probe_data: dict[str, Any], base: dict[str, Any]) -> float:
    for key in ("vram_usable_bytes", "vram_free_bytes"):
        raw = probe_data.get(key)
        if isinstance(raw, (int, float)) and raw > 0:
            return float(raw) / _BYTES_PER_MIB
    return float(base.get("vram_usable_mib", 0.0))


def _resolve_model_identity(
    model_path: Path | None,
    model_id: str | None,
    base: dict[str, Any],
) -> tuple[str | None, str | None]:
    resolved_model_id = model_id
    model_sha256: str | None = base.get("model_sha256") if isinstance(base.get("model_sha256"), str) else None
    if model_path is not None and model_path.is_file():
        if not resolved_model_id:
            resolved_model_id = read_warp_model_id(model_path)
        header_sha = read_warp_header_sha256(model_path)
        if header_sha is not None:
            model_sha256 = header_sha
    if not resolved_model_id and isinstance(base.get("model_id"), str) and base["model_id"]:
        resolved_model_id = base["model_id"]
    return resolved_model_id, model_sha256


def _load_probe_data(config: ServeBenchConfig) -> dict[str, Any]:
    if config.no_probe:
        return {}
    candidate = config.probe_bin if config.probe_bin is not None else config.build_dir / "warp-probe"
    if candidate.is_file():
        return run_warp_probe(candidate)
    if config.probe_bin is not None:
        raise FileNotFoundError(f"warp-probe binary not found: {config.probe_bin}")
    return {}


def _pick_str_meta(probe_data: dict[str, Any], base: dict[str, Any], key: str) -> str:
    return str(probe_data.get(key) or base.get(key) or "unknown")


def resolve_run_metadata(
    config: ServeBenchConfig,
    l2_baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble full bench_result.v1.json root metadata from warp-probe, L2 baseline, and .warp header."""
    probe_data = _load_probe_data(config)
    base = l2_baseline or {}
    roofline = probe_data.get("prober_roofline")
    if _extract_gddr7_bw(probe_data) <= 0.0 and _extract_gddr7_bw(base) > 0.0:
        roofline = base["prober_roofline"]

    resolved_model_id, model_sha256 = _resolve_model_identity(config.model_path, config.model_id, base)
    pci_bus_id = probe_data.get("pci_bus_id")
    tier = probe_data.get("tier")
    return {
        "schema_version": 1,
        "git_sha": _detect_git_sha(),
        "build_type": config.build_type,
        "cuda_version": _pick_str_meta(probe_data, base, "cuda_version"),
        "driver_version": _pick_str_meta(probe_data, base, "driver_version"),
        "gpu_name": _pick_str_meta(probe_data, base, "gpu_name"),
        "gpu_slug": _pick_str_meta(probe_data, base, "gpu_slug"),
        "sm_count": int(probe_data.get("sm_count") or base.get("sm_count") or 0),
        "vram_usable_mib": _extract_vram_usable_mib(probe_data, base),
        "cpu_model": _pick_str_meta(probe_data, base, "cpu_model"),
        "cpu_isa": _pick_str_meta(probe_data, base, "cpu_isa"),
        "prober_roofline": roofline if isinstance(roofline, dict) else None,
        "pci_bus_id": pci_bus_id if isinstance(pci_bus_id, str) else None,
        "tier": tier if isinstance(tier, str) else None,
        "model_id": resolved_model_id,
        "model_sha256": model_sha256,
    }


def _split_health_url(base_url: str, health_url: str | None) -> tuple[str, str]:
    if not health_url:
        return base_url, "/health"
    if health_url.startswith("/"):
        return base_url, health_url
    parsed = urlsplit(health_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path or "/health"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    return origin, path


def _read_stderr_tail(stderr_file: IO[bytes] | None, *, max_bytes: int = _STDERR_TAIL_BYTES) -> str:
    if stderr_file is None:
        return ""
    try:
        stderr_file.flush()
        stderr_file.seek(0, os.SEEK_END)
        size = stderr_file.tell()
        stderr_file.seek(max(0, size - max_bytes), os.SEEK_SET)
        raw = stderr_file.read(max_bytes)
    except (OSError, ValueError):
        return ""
    return raw.decode("utf-8", errors="replace").strip()


async def wait_for_health(  # noqa: PLR0913
    base_url: str,
    *,
    health_url: str | None = None,
    api_key: str | None = None,
    proc: subprocess.Popen[bytes] | None = None,
    stderr_file: IO[bytes] | None = None,
    timeout_s: float = 180.0,
    poll_interval_s: float = 0.25,
) -> None:
    """Poll health endpoint until HTTP 200 and (if JSON exposes 'loaded') loaded is True."""
    origin, path = _split_health_url(base_url, health_url)
    deadline = time.monotonic() + timeout_s
    last_error = "no response yet"
    async with KeepAliveHttpClient(origin, api_key=api_key, timeout_s=min(5.0, timeout_s)) as client:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                tail = _read_stderr_tail(stderr_file)
                detail = f"\nstderr tail:\n{tail}" if tail else ""
                raise RuntimeError(f"server exited prematurely with code {proc.returncode}{detail}")
            try:
                status, body = await client.get_text(path)
                if status == _HTTP_OK:
                    if _health_body_is_ready(body):
                        return
                    last_error = f"HTTP 200 but server still loading: {body.strip()[:120]}"
                else:
                    last_error = f"HTTP {status}: {body.strip()[:120]}"
            except (OSError, ValueError) as exc:
                last_error = str(exc)
            await asyncio.sleep(poll_interval_s)
    raise TimeoutError(f"server at {origin}{path} did not become healthy within {timeout_s:.1f}s ({last_error})")


def _health_body_is_ready(body: str) -> bool:
    stripped = body.strip()
    if not stripped.startswith("{"):
        return True
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return True
    if isinstance(obj, dict) and "loaded" in obj:
        return obj["loaded"] is True
    return True


def _signal_process_group(proc: subprocess.Popen[bytes], sig: signal.Signals) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(sig)


def _wait_for_process_group_exit(pgid: int, deadline: float) -> bool:
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        time.sleep(min(0.05, remaining))


def terminate_process(proc: subprocess.Popen[bytes], *, timeout_s: float = 15.0) -> None:
    """Send SIGTERM to the process group and wait cleanly, falling back to SIGKILL on timeout."""
    deadline = time.monotonic() + timeout_s
    if proc.poll() is None:
        _signal_process_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _signal_process_group(proc, signal.SIGKILL)
            proc.wait(timeout=5.0)
            return
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)

    if not _wait_for_process_group_exit(proc.pid, deadline):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


def _launch_warp_server(
    config: ServeBenchConfig,
    *,
    stderr_file: IO[bytes],
) -> tuple[subprocess.Popen[bytes], str]:
    if config.warp_bin is None or config.model_path is None:
        raise ValueError("--warp-bin requires --model-path")
    cmd = [
        str(config.warp_bin.resolve()),
        "serve",
        "--bind",
        config.bind,
        "--port",
        str(config.port),
        "--model",
        str(config.model_path.resolve()),
    ]
    for extra_path in config.extra_model_paths:
        cmd.extend(["--model", str(extra_path.resolve())])
    if config.api_key:
        cmd.extend(["--api-key", config.api_key])
    if config.speculative is not None:
        cmd.extend(["--speculative", config.speculative])
    if config.kv_codec is not None:
        cmd.extend(["--kv-codec", config.kv_codec])
    if config.ple_placement is not None:
        cmd.extend(["--ple-placement", config.ple_placement])
    if config.moe_vram_budget is not None:
        cmd.extend(["--moe-vram-budget", config.moe_vram_budget])
    cmd.extend(config.server_args)
    # Explicit local binary invocation with validated arguments (no shell).
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
        start_new_session=True,
    )
    url = f"http://{config.bind}:{config.port}"
    return proc, url


async def _detect_model_ids_from_server(client: KeepAliveHttpClient) -> list[str]:
    try:
        status, data = await client.get_json("/v1/models")
    except (OSError, ValueError):
        return []
    if status != _HTTP_OK or not isinstance(data, dict):
        return []
    items = data.get("data")
    if not isinstance(items, list):
        return []
    return [item["id"] for item in items if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]]


async def _detect_model_id_from_server(client: KeepAliveHttpClient) -> str | None:
    ids = await _detect_model_ids_from_server(client)
    return ids[0] if ids else None


async def _resolve_coexist_chat_model_id(
    client: KeepAliveHttpClient,
    extra_model_paths: tuple[Path, ...],
    primary_model_id: str,
) -> str:
    for extra_path in extra_model_paths:
        if extra_path.is_file():
            try:
                detected = read_warp_model_id(extra_path)
            except (OSError, ValueError):
                detected = None
            if detected and detected != primary_model_id:
                return detected
    for mid in await _detect_model_ids_from_server(client):
        if mid != primary_model_id:
            return mid
    return DEFAULT_L2_MODEL_ID


def _make_l3_case(  # noqa: PLR0913
    *,
    case_id: str,
    metric: str,
    unit: str,
    direction: str,
    stats: BenchStats,
    poll: PollSummary,
    nvml_available: bool,
    pinned_ram_peak_mib: float,
    rss_peak_mib: float,
    mbu_pct: float | None = None,
    sla_limit: float | None = None,
    extras: dict[str, int | float] | None = None,
) -> dict[str, Any]:
    case: dict[str, Any] = {
        "ddr_bw_pct": None,
        "direction": direction,
        "id": case_id,
        "iqr": stats.iqr,
        "level": "L3",
        "mbu_pct": mbu_pct,
        "metric": metric,
        "mfu_pct": None,
        "min": stats.min,
        "p50": stats.p50,
        "p95": stats.p95,
        "p99": stats.p99,
        "pinned_ram_peak_mib": pinned_ram_peak_mib,
        "rss_peak_mib": rss_peak_mib,
        "sla_limit": sla_limit,
        "suite": "serve",
        "telemetry": poll.telemetry.to_dict() if nvml_available else None,
        "unit": unit,
        "vram_peak_mib": poll.vram_peak_mib,
    }
    if extras:
        case["extras"] = extras
    return case


@dataclass(frozen=True)
class _MbuQuery:
    l2_case_id: str
    tok_s_p50: float
    batch_size: int
    prompt_tokens: int
    gen_tokens: int


@dataclass(frozen=True)
class _DecodeCaseSpec:
    key: str
    batch_size: int
    default_gen_tokens: int = _DEFAULT_GEN_TOKENS
    corpus: str = "default"
    is_mtp: bool = False


_CHAT_PREFILL_CASES: dict[str, int] = {
    "pp512": 512,
    "pp4096": 4096,
    "pp32768": 32768,
}

_CHAT_DECODE_CASES: dict[str, _DecodeCaseSpec] = {
    "tg128_b1": _DecodeCaseSpec(key="tg128_b1", batch_size=1),
    "tg128_b2": _DecodeCaseSpec(key="tg128_b2", batch_size=2),
    "tg128_b4": _DecodeCaseSpec(key="tg128_b4", batch_size=4),
    "tg256_b1_prose_mtp": _DecodeCaseSpec(
        key="tg256_b1_prose_mtp",
        batch_size=1,
        default_gen_tokens=_SPEC_GEN_TOKENS,
        corpus="prose",
        is_mtp=True,
    ),
    "tg256_b1_code_mtp": _DecodeCaseSpec(
        key="tg256_b1_code_mtp",
        batch_size=1,
        default_gen_tokens=_SPEC_GEN_TOKENS,
        corpus="code",
        is_mtp=True,
    ),
    "tg256_b2_prose_mtp": _DecodeCaseSpec(
        key="tg256_b2_prose_mtp",
        batch_size=2,
        default_gen_tokens=_SPEC_GEN_TOKENS,
        corpus="prose",
        is_mtp=True,
    ),
    "tg256_b2_code_mtp": _DecodeCaseSpec(
        key="tg256_b2_code_mtp",
        batch_size=2,
        default_gen_tokens=_SPEC_GEN_TOKENS,
        corpus="code",
        is_mtp=True,
    ),
    "tg256_b4_prose_mtp": _DecodeCaseSpec(
        key="tg256_b4_prose_mtp",
        batch_size=4,
        default_gen_tokens=_SPEC_GEN_TOKENS,
        corpus="prose",
        is_mtp=True,
    ),
    "tg256_b4_code_mtp": _DecodeCaseSpec(
        key="tg256_b4_code_mtp",
        batch_size=4,
        default_gen_tokens=_SPEC_GEN_TOKENS,
        corpus="code",
        is_mtp=True,
    ),
}

_CHAT_LLG_CASES = frozenset(
    {
        "tg128_b1_llg_json",
        "tg128_b1_llg_tools",
        "tg128_b1_llg_json_mtp",
        "tg128_b1_llg_tools_mtp",
    }
)


@dataclass(frozen=True)
class _MultimodalCaseSpec:
    key: str
    case_id: str
    metric: str
    prompt: str
    image_count: int = 0
    image_size: int = _VISION_IMAGE_SIZE
    audio_duration_s: float = 0.0
    audio_sample_rate: int = _WAV_SAMPLE_RATE
    default_gen_tokens: int = _VISION_GEN_TOKENS


_CHAT_MULTIMODAL_CASES: dict[str, _MultimodalCaseSpec] = {
    "vision_single_img": _MultimodalCaseSpec(
        key="vision_single_img",
        case_id="l3_vision_single_img_ttft",
        metric="vision_ttft",
        image_count=1,
        prompt="Describe the main colors and geometric pattern visible in this image in one concise sentence.",
    ),
    "vision_multi_img": _MultimodalCaseSpec(
        key="vision_multi_img",
        case_id="l3_vision_multi_img_ttft",
        metric="vision_ttft",
        image_count=2,
        prompt="Compare the colors and geometric patterns between the first and second images in one concise sentence.",
    ),
    "audio_30s_wav": _MultimodalCaseSpec(
        key="audio_30s_wav",
        case_id="l3_audio_30s_wav_ttft",
        metric="audio_ttft",
        audio_duration_s=_WAV_DEFAULT_DURATION_S,
        prompt="Describe the acoustic tones and cadence heard in this audio clip in one concise sentence.",
    ),
    "trimodal_img_audio": _MultimodalCaseSpec(
        key="trimodal_img_audio",
        case_id="l3_trimodal_img_audio_ttft",
        metric="trimodal_ttft",
        image_count=1,
        audio_duration_s=_WAV_DEFAULT_DURATION_S,
        prompt=(
            "Briefly summarize both what is shown in the image and what is heard in the audio clip in one "
            "concise sentence."
        ),
    ),
}


_KNOWN_ACTIVE_WEIGHT_BYTES: dict[str, int] = {
    GEMMA4_26B_MODEL_ID: GEMMA4_26B_ACTIVE_WEIGHT_BYTES,
    DEFAULT_L2_MODEL_ID: GEMMA4_12B_ACTIVE_WEIGHT_BYTES,
    QWEN4_35B_MODEL_ID: QWEN4_35B_ACTIVE_WEIGHT_BYTES,
}


def _resolve_active_weight_bytes(ctx: _RunContext, metrics_text: str) -> int:
    if ctx.active_weight_bytes is not None:
        return ctx.active_weight_bytes
    if ctx.model_id in _KNOWN_ACTIVE_WEIGHT_BYTES:
        return _KNOWN_ACTIVE_WEIGHT_BYTES[ctx.model_id]
    if not metrics_text:
        return 0
    labeled = parse_prometheus_model_metric(metrics_text, "warp_model_vram_weights_bytes", ctx.model_id)
    if labeled is not None and labeled > 0.0:
        return int(labeled)
    engine_weights = parse_prometheus_metrics(metrics_text).get("warp_engine_vram_weights_bytes", 0.0)
    return int(engine_weights) if engine_weights > 0.0 else 0


def _resolve_kv_bytes_per_seq(model_id: str, avg_ctx: int) -> int:
    if model_id == DEFAULT_L2_MODEL_ID:
        return avg_ctx * GEMMA4_12B_KV_BYTES_PER_TOKEN
    if model_id == GEMMA4_26B_MODEL_ID:
        swa_tokens = min(avg_ctx, GEMMA4_SWA_WINDOW)
        return swa_tokens * GEMMA4_26B_SWA_KV_BYTES_PER_TOKEN + avg_ctx * GEMMA4_26B_GLOBAL_KV_BYTES_PER_TOKEN
    if model_id == QWEN4_35B_MODEL_ID:
        qsa_tokens = min(avg_ctx, QWEN4_35B_QSA_INDEXER_BUDGET)
        return qsa_tokens * QWEN4_35B_QSA_KV_BYTES_PER_TOKEN + avg_ctx * QWEN4_35B_QSA_INDEXER_K_BYTES_PER_TOKEN
    return 0


def _compute_model_mbu(
    ctx: _RunContext,
    query: _MbuQuery,
    metrics_text: str,
) -> float | None:
    if ctx.gddr7_bw_gbs <= 0.0 or query.tok_s_p50 <= 0.0 or query.batch_size <= 0:
        return None
    weight_bytes = _resolve_active_weight_bytes(ctx, metrics_text)
    if weight_bytes <= 0:
        return None
    avg_ctx = max(1, query.prompt_tokens + (query.gen_tokens // 2))
    kv_per_seq = _resolve_kv_bytes_per_seq(ctx.model_id, avg_ctx)
    return compute_decode_mbu_pct(query.tok_s_p50, ctx.gddr7_bw_gbs, weight_bytes, kv_per_seq, query.batch_size)


def _baseline_step_tok_s(base_case: dict[str, Any], base_p50: float) -> float:
    base_extras = base_case.get("extras")
    if not isinstance(base_extras, dict):
        return base_p50
    base_tau = base_extras.get("tokens_per_verify_step")
    if isinstance(base_tau, (int, float)) and not isinstance(base_tau, bool) and base_tau > 1.0:
        return base_p50 / float(base_tau)
    return base_p50


def _scale_baseline_case_mbu(
    base_case: dict[str, Any],
    *,
    base_bw: float,
    tok_s_p50: float,
    gddr7_bw_gbs: float,
) -> float | None:
    base_mbu = base_case.get("mbu_pct")
    base_p50 = base_case.get("p50")
    if not (isinstance(base_mbu, (int, float)) and isinstance(base_p50, (int, float))):
        return None
    if base_mbu <= 0.0 or base_p50 <= 0.0:
        return None
    base_step_tok_s = _baseline_step_tok_s(base_case, float(base_p50))
    return float(base_mbu) * (tok_s_p50 / base_step_tok_s) * (base_bw / gddr7_bw_gbs)


def _scale_l2_baseline_mbu(
    l2_baseline: dict[str, Any],
    query: _MbuQuery,
    gddr7_bw_gbs: float,
) -> float | None:
    base_bw = _extract_gddr7_bw(l2_baseline)
    if base_bw <= 0.0:
        return None
    for base_case in l2_baseline.get("cases", ()):
        if not isinstance(base_case, dict) or base_case.get("id") != query.l2_case_id:
            continue
        scaled = _scale_baseline_case_mbu(
            base_case,
            base_bw=base_bw,
            tok_s_p50=query.tok_s_p50,
            gddr7_bw_gbs=gddr7_bw_gbs,
        )
        if scaled is not None:
            return scaled
    return None


def _resolve_case_mbu(
    ctx: _RunContext,
    query: _MbuQuery,
    metrics_text: str,
) -> float | None:
    if ctx.gddr7_bw_gbs <= 0.0 or query.tok_s_p50 <= 0.0:
        return None
    if ctx.l2_baseline is not None:
        scaled = _scale_l2_baseline_mbu(ctx.l2_baseline, query, ctx.gddr7_bw_gbs)
        if scaled is not None:
            return scaled
    return _compute_model_mbu(ctx, query, metrics_text)


def _base_chat_payload(ctx: _RunContext, messages: list[dict[str, Any]], *, max_tokens: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "temperature": 0.0,
        "enable_thinking": False,
        "stream_options": {"include_usage": True},
    }
    if ctx.extra_body:
        payload.update(ctx.extra_body)
    payload["model"] = ctx.model_id
    payload["messages"] = messages
    payload["max_tokens"] = max_tokens
    payload["stream"] = True
    return payload


def _build_corpus_prompt(corpus: str, *, nonce: int, slot: int) -> str:
    if corpus == "prose":
        return make_prose_corpus_prompt(nonce=nonce, slot=slot)
    if corpus == "code":
        return make_code_corpus_prompt(nonce=nonce, slot=slot)
    return make_decode_prompt(nonce=nonce, slot=slot)


async def _run_prefill_case(ctx: _RunContext, prompt_len: int) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)

    async def send_prefill(prompt: str) -> StreamMetrics:
        return await ctx.client.stream_chat_completion(
            _base_chat_payload(ctx, [{"role": "user", "content": prompt}], max_tokens=1)
        )

    word_budget = await calibrate_cold_word_budget(
        send_prefill,
        target_tokens=prompt_len,
        warmup=ctx.warmup,
        next_nonce=ctx.next_nonce,
    )

    p16_before = await scrape_phase16_metrics(ctx.client, model_id=ctx.model_id)
    tok_s_samples: list[float] = []
    ttft_samples: list[float] = []
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            prompt = make_cold_prompt(prompt_len, nonce=ctx.next_nonce(), word_budget=word_budget)
            metrics = await send_prefill(prompt)
            prompt_toks = metrics.prompt_tokens if metrics.prompt_tokens > 0 else prompt_len
            ttft_sec = max(metrics.ttft_ms / 1e3, _MIN_OVERHEAD_BASE)
            ttft_samples.append(metrics.ttft_ms)
            tok_s_samples.append(float(prompt_toks) / ttft_sec)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    p16_after = await scrape_phase16_metrics(ctx.client, model_id=ctx.model_id)
    delta = compute_phase16_metrics_delta(p16_before, p16_after)
    pinned_mib = p16_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    extras = build_phase16_case_extras(
        delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
        force_include=ctx.model_id == GEMMA4_26B_MODEL_ID,
    )
    return [
        _make_l3_case(
            case_id=f"l3_pp{prompt_len}_tok_s",
            metric="prefill_throughput",
            unit=_UNIT_TOK_S,
            direction="higher_is_better",
            stats=compute_stats(tok_s_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        ),
        _make_l3_case(
            case_id=f"l3_pp{prompt_len}_ttft_ms",
            metric="ttft",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(ttft_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        ),
    ]


async def _run_decode_case(ctx: _RunContext, spec: _DecodeCaseSpec) -> list[dict[str, Any]]:
    await ctx.client.prewarm(spec.batch_size)
    gen_tokens = spec.default_gen_tokens if ctx.max_tokens == _DEFAULT_GEN_TOKENS else ctx.max_tokens

    async def run_once() -> list[StreamMetrics]:
        nonce = ctx.next_nonce()
        payloads = [
            _base_chat_payload(
                ctx,
                [{"role": "user", "content": _build_corpus_prompt(spec.corpus, nonce=nonce, slot=slot)}],
                max_tokens=gen_tokens,
            )
            for slot in range(spec.batch_size)
        ]
        return list(await asyncio.gather(*(ctx.client.stream_chat_completion(p) for p in payloads)))

    for _ in range(ctx.warmup):
        await run_once()

    p16_before = await scrape_phase16_metrics(ctx.client, model_id=ctx.model_id)
    tok_s_samples: list[float] = []
    itl_samples: list[float] = []
    prompt_tokens_observed = 128
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            batch_metrics = await run_once()
            tok_s_samples.append(compute_batch_decode_tok_s(batch_metrics))
            for item in batch_metrics:
                if item.prompt_tokens > 0:
                    prompt_tokens_observed = item.prompt_tokens
            itl_samples.extend(collect_batch_decode_itl_ms(batch_metrics))
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    if not itl_samples:
        itl_samples = [0.0]

    prom_text = await scrape_prometheus_text(ctx.client)
    p16_after = parse_phase16_metrics(prom_text, model_id=ctx.model_id)
    delta = compute_phase16_metrics_delta(p16_before, p16_after)
    pinned_mib = p16_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    tok_s_stats = compute_stats(tok_s_samples)
    itl_stats = compute_stats(itl_samples)
    mbu_tok_s = (
        tok_s_stats.p50 / delta.tokens_per_verify_step
        if delta.tokens_per_verify_step is not None and delta.tokens_per_verify_step > 1.0
        else tok_s_stats.p50
    )
    mbu_pct = _resolve_case_mbu(
        ctx,
        _MbuQuery(
            l2_case_id=f"l2_{spec.key}_tok_s",
            tok_s_p50=mbu_tok_s,
            batch_size=spec.batch_size,
            prompt_tokens=prompt_tokens_observed,
            gen_tokens=gen_tokens,
        ),
        prom_text,
    )
    extras = build_phase16_case_extras(
        delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
        force_include=spec.is_mtp or ctx.model_id == GEMMA4_26B_MODEL_ID,
    )
    return [
        _make_l3_case(
            case_id=f"l3_{spec.key}_tok_s",
            metric="decode_throughput",
            unit=_UNIT_TOK_S,
            direction="higher_is_better",
            stats=tok_s_stats,
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            mbu_pct=mbu_pct,
            extras=extras,
        ),
        _make_l3_case(
            case_id=f"l3_{spec.key}_itl_ms",
            metric="itl",
            unit="ms",
            direction="lower_is_better",
            stats=itl_stats,
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        ),
    ]


def _build_llg_payload(ctx: _RunContext, case_key: str, nonce: int) -> dict[str, Any]:
    if case_key in ("tg128_b1_llg_json", "tg128_b1_llg_json_mtp"):
        payload = _base_chat_payload(
            ctx,
            [{"role": "user", "content": f"Request {nonce:06d}. {_LLG_JSON_PROMPT}"}],
            max_tokens=ctx.max_tokens,
        )
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "city_catalog", "strict": True, "schema": _LLG_JSON_SCHEMA},
        }
        return payload
    payload = _base_chat_payload(
        ctx,
        [{"role": "user", "content": f"Request {nonce:06d}. {_LLG_TOOLS_PROMPT}"}],
        max_tokens=ctx.max_tokens,
    )
    payload["tools"] = _LLG_TOOLS_DEFS
    payload["tool_choice"] = "required"
    payload["parallel_tool_calls"] = True
    return payload


def _compute_pass_steps_per_sec(
    before_steps: float | None,
    after_steps: float | None,
    metrics: StreamMetrics,
) -> float | None:
    if before_steps is None or after_steps is None:
        return None
    delta_steps = after_steps - before_steps
    if delta_steps <= 0.0:
        return None
    if metrics.first_token_ns > 0 and metrics.last_token_ns > metrics.first_token_ns:
        dec_sec = (metrics.last_token_ns - metrics.first_token_ns) / 1e9
    else:
        dec_sec = metrics.e2e_ms / 1e3
    return delta_steps / max(dec_sec, _MIN_OVERHEAD_BASE)


async def _run_llg_case(ctx: _RunContext, case_key: str) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)

    for _ in range(ctx.warmup):
        await ctx.client.stream_chat_completion(_build_llg_payload(ctx, case_key, ctx.next_nonce()))

    p16_before = await scrape_phase16_metrics(ctx.client, model_id=ctx.model_id)
    tok_s_samples: list[float] = []
    steps_per_sec_samples: list[float] = []
    itl_samples: list[float] = []
    prompt_tokens_observed = 128
    gen_tokens_observed = ctx.max_tokens
    prom_text = ""
    prom: dict[str, float] = {}
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            prom_before = await scrape_prometheus_metrics(ctx.client)
            before_steps = _find_metric_by_suffix(prom_before, "decode_steps", "decode_steps_total")
            metrics = await ctx.client.stream_chat_completion(_build_llg_payload(ctx, case_key, ctx.next_nonce()))
            prom_text = await scrape_prometheus_text(ctx.client)
            prom = parse_prometheus_metrics(prom_text) if prom_text else {}
            after_steps = _find_metric_by_suffix(prom, "decode_steps", "decode_steps_total")
            if metrics.prompt_tokens > 0:
                prompt_tokens_observed = metrics.prompt_tokens
            emitted_gen = metrics.completion_tokens if metrics.completion_tokens > 0 else metrics.emitted_deltas
            if emitted_gen > 0:
                gen_tokens_observed = emitted_gen
            tok_s_samples.append(compute_batch_decode_tok_s([metrics]))
            itl_samples.extend(metrics.itl_ms_list)
            step_rate = _compute_pass_steps_per_sec(before_steps, after_steps, metrics)
            if step_rate is not None:
                steps_per_sec_samples.append(step_rate)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    if not itl_samples:
        itl_samples = [0.0]

    p16_after = parse_phase16_metrics(prom_text, model_id=ctx.model_id)
    delta = compute_phase16_metrics_delta(p16_before, p16_after)
    pinned_mib = p16_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    tok_s_stats = compute_stats(tok_s_samples)
    itl_stats = compute_stats(itl_samples)
    mbu_pct: float | None = None
    if steps_per_sec_samples:
        steps_stats = compute_stats(steps_per_sec_samples)
        mbu_pct = _compute_model_mbu(
            ctx,
            _MbuQuery(
                l2_case_id=f"l2_{case_key}_tok_s",
                tok_s_p50=steps_stats.p50,
                batch_size=1,
                prompt_tokens=prompt_tokens_observed,
                gen_tokens=gen_tokens_observed,
            ),
            prom_text,
        )
    extras = build_phase16_case_extras(
        delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
        force_include=case_key.endswith("_mtp") or ctx.model_id == GEMMA4_26B_MODEL_ID,
    )
    return [
        _make_l3_case(
            case_id=f"l3_{case_key}_tok_s",
            metric="decode_throughput",
            unit=_UNIT_TOK_S,
            direction="higher_is_better",
            stats=tok_s_stats,
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            mbu_pct=mbu_pct,
            extras=extras,
        ),
        _make_l3_case(
            case_id=f"l3_{case_key}_itl_ms",
            metric="itl",
            unit="ms",
            direction="lower_is_better",
            stats=itl_stats,
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        ),
    ]


def _build_multimodal_payload(
    ctx: _RunContext,
    spec: _MultimodalCaseSpec,
    nonce: int,
    gen_tokens: int,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {
            "type": "image_url",
            "image_url": {
                "url": make_deterministic_png_data_uri(
                    spec.image_size,
                    spec.image_size,
                    seed=nonce * 16 + idx,
                )
            },
        }
        for idx in range(spec.image_count)
    ]
    if spec.audio_duration_s > 0.0:
        content.append(
            {
                "type": "input_audio",
                "input_audio": {
                    "data": make_deterministic_wav_base64(
                        spec.audio_duration_s,
                        sample_rate=spec.audio_sample_rate,
                        seed=nonce * 16 + 7,
                    ),
                    "format": "wav",
                },
            }
        )
    prefix = "Visual query" if spec.audio_duration_s <= 0.0 else "Multimodal query"
    content.append({"type": "text", "text": f"{prefix} #{nonce:06d}. {spec.prompt}"})
    return _base_chat_payload(
        ctx,
        [{"role": "user", "content": content}],
        max_tokens=gen_tokens,
    )


_MULTIMODAL_MODEL_MIB_METRICS: tuple[tuple[str, str], ...] = (
    ("warp_model_vram_vision_bytes", "vram_vision_mib"),
    ("warp_model_pinned_vision_bytes", "pinned_vision_mib"),
    ("warp_model_vram_audio_bytes", "vram_audio_mib"),
    ("warp_model_pinned_audio_bytes", "pinned_audio_mib"),
)


def _collect_multimodal_model_mib(prom_text: str, model_id: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for prom_metric, field_name in _MULTIMODAL_MODEL_MIB_METRICS:
        value = parse_prometheus_model_metric(prom_text, prom_metric, model_id)
        if value is not None and value > 0.0:
            out[field_name] = value / _BYTES_PER_MIB
    return out


def _merge_multimodal_telemetry_extras(
    extras: dict[str, int | float] | None,
    prom_before_text: str,
    prom_after_text: str,
    *,
    model_id: str,
    passes: int,
) -> dict[str, int | float] | None:
    if not prom_after_text:
        return extras
    before = parse_prometheus_metrics(prom_before_text) if prom_before_text else {}
    after = parse_prometheus_metrics(prom_after_text)
    merged: dict[str, int | float] = dict(extras) if extras is not None else {}

    encode_us_d = max(
        0.0,
        after.get("warp_engine_vision_encode_time_us_total", 0.0)
        - before.get("warp_engine_vision_encode_time_us_total", 0.0),
    )
    if encode_us_d > 0.0:
        merged["vision_encode_ms_per_req"] = (encode_us_d / 1000.0) / float(passes)

    audio_us_d = max(
        0.0,
        after.get("warp_engine_audio_encode_time_us_total", 0.0)
        - before.get("warp_engine_audio_encode_time_us_total", 0.0),
    )
    if audio_us_d > 0.0:
        merged["audio_encode_ms_per_req"] = (audio_us_d / 1000.0) / float(passes)

    borrow_count_d = max(
        0,
        round(after.get("warp_engine_encoder_borrow_count", 0.0) - before.get("warp_engine_encoder_borrow_count", 0.0)),
    )
    if borrow_count_d > 0:
        merged["encoder_borrow_count"] = borrow_count_d

    borrow_us_d = max(
        0.0,
        after.get("warp_engine_encoder_borrow_time_us_total", 0.0)
        - before.get("warp_engine_encoder_borrow_time_us_total", 0.0),
    )
    if borrow_us_d > 0.0:
        merged["encoder_borrow_ms"] = borrow_us_d / 1000.0

    merged.update(_collect_multimodal_model_mib(prom_after_text, model_id))
    return merged or None


async def _measure_payload_ttfts(
    ctx: _RunContext,
    pass_payloads: Sequence[dict[str, Any]],
) -> tuple[list[float], PollSummary, HostRamPollSummary]:
    ttft_samples: list[float] = []
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for payload in pass_payloads:
            metrics = await ctx.client.stream_chat_completion(payload)
            ttft_samples.append(metrics.ttft_ms)
        return ttft_samples, poller.stop(), ram_poller.stop()


async def _run_multimodal_case(ctx: _RunContext, spec: _MultimodalCaseSpec) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    gen_tokens = spec.default_gen_tokens if ctx.max_tokens == _DEFAULT_GEN_TOKENS else ctx.max_tokens

    for _ in range(ctx.warmup):
        await ctx.client.stream_chat_completion(_build_multimodal_payload(ctx, spec, ctx.next_nonce(), gen_tokens))

    # Pre-encode PNG/WAV payloads before polling so client generation never perturbs TTFT or RSS/VRAM sampling.
    pass_payloads = [_build_multimodal_payload(ctx, spec, ctx.next_nonce(), gen_tokens) for _ in range(ctx.passes)]
    prom_before_text = await scrape_prometheus_text(ctx.client)
    p16_before = parse_phase16_metrics(prom_before_text, model_id=ctx.model_id)
    ttft_samples, poll, ram_poll = await _measure_payload_ttfts(ctx, pass_payloads)

    prom_after_text = await scrape_prometheus_text(ctx.client)
    p16_after = parse_phase16_metrics(prom_after_text, model_id=ctx.model_id)
    delta = compute_phase16_metrics_delta(p16_before, p16_after)
    pinned_mib = p16_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    extras = build_phase16_case_extras(
        delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
        force_include=True,
    )
    extras = _merge_multimodal_telemetry_extras(
        extras,
        prom_before_text,
        prom_after_text,
        model_id=ctx.model_id,
        passes=ctx.passes,
    )
    return [
        _make_l3_case(
            case_id=spec.case_id,
            metric=spec.metric,
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(ttft_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        )
    ]


def _format_cases_lines(cases: list[Any], comma: str) -> list[str]:
    if not cases:
        return [f'  "cases": []{comma}']
    body = ",\n".join(
        f"    {json.dumps(case, sort_keys=True, separators=(',', ':'), allow_nan=False)}" for case in cases
    )
    return ['  "cases": [', body, f"  ]{comma}"]


def _format_root_entry(doc: dict[str, Any], key: str, comma: str) -> list[str]:
    if key == "cases":
        return _format_cases_lines(doc["cases"], comma)
    dumped = json.dumps(doc[key], indent=2, sort_keys=True, allow_nan=False)
    indented = dumped.replace("\n", "\n  ")
    return [f"  {json.dumps(key)}: {indented}{comma}"]


def format_bench_result_json(doc: dict[str, Any]) -> str:
    """Serialize bench_result.v1.json with sorted root keys and compact 1-line-per-case array."""
    sorted_keys = sorted(doc.keys())
    last_idx = len(sorted_keys) - 1
    lines = ["{"]
    for idx, key in enumerate(sorted_keys):
        comma = "," if idx < last_idx else ""
        lines.extend(_format_root_entry(doc, key, comma))
    lines.append("}")
    return "\n".join(lines) + "\n"


def _evaluate_overhead_row(
    l3_id: str,
    suffix: str,
    l2_case: dict[str, Any],
    l3_case: dict[str, Any],
) -> tuple[str, str | None]:
    l2_p50 = float(l2_case["p50"])
    l3_p50 = float(l3_case["p50"])
    unit = str(l3_case["unit"])
    direction = str(l3_case["direction"])
    gate = "-"
    status = "INFO"
    violation: str | None = None

    if suffix in (
        "tg128_b1_tok_s",
        "tg128_b2_tok_s",
        "tg128_b4_tok_s",
        "qwen4_tg_b1_tok_s",
        "qwen4_tg_b1_dflash2_tok_s",
    ):
        pct_change = ((l3_p50 - l2_p50) / max(l2_p50, _MIN_OVERHEAD_BASE)) * 100.0
        delta_str = f"{pct_change:+.2f}%"
        raw_l2_ex = l2_case.get("extras")
        raw_l3_ex = l3_case.get("extras")
        l2_ex: dict[str, Any] = raw_l2_ex if isinstance(raw_l2_ex, dict) else {}
        l3_ex: dict[str, Any] = raw_l3_ex if isinstance(raw_l3_ex, dict) else {}
        l2_hot = l2_ex.get("moe_hot_experts")
        l3_hot = l3_ex.get("moe_hot_experts")
        co_loaded_reduced_moe = (
            suffix == "qwen4_tg_b1_dflash2_tok_s"
            and isinstance(l2_hot, (int, float))
            and isinstance(l3_hot, (int, float))
            and l3_hot < l2_hot
        )
        if co_loaded_reduced_moe:
            gate = "INFO (co-loaded VA_MoE)"
            status = "INFO"
        else:
            gate = f"> -{L3_DECODE_OVERHEAD_LIMIT_PCT:.1f}%"
            if -pct_change >= L3_DECODE_OVERHEAD_LIMIT_PCT:
                status = "FAIL"
                violation = (
                    f"{l3_id}: decode overhead {-pct_change:.2f}% >= {L3_DECODE_OVERHEAD_LIMIT_PCT:.1f}% "
                    f"(L2={l2_p50:.2f}, L3={l3_p50:.2f} {unit})"
                )
            else:
                status = "PASS"
    elif suffix == "pp512_ttft_ms":
        diff_ms = l3_p50 - l2_p50
        delta_str = f"{diff_ms:+.3f} ms"
        gate = f"< +{L3_TTFT_OVERHEAD_LIMIT_MS:.1f} ms"
        if diff_ms >= L3_TTFT_OVERHEAD_LIMIT_MS:
            status = "FAIL"
            violation = (
                f"{l3_id}: TTFT overhead {diff_ms:+.3f} ms >= +{L3_TTFT_OVERHEAD_LIMIT_MS:.1f} ms "
                f"(L2={l2_p50:.3f}, L3={l3_p50:.3f} ms)"
            )
        else:
            status = "PASS"
    elif direction == "higher_is_better":
        pct_change = ((l3_p50 - l2_p50) / max(l2_p50, _MIN_OVERHEAD_BASE)) * 100.0
        delta_str = f"{pct_change:+.2f}%"
    else:
        delta_str = f"{l3_p50 - l2_p50:+.3f} {unit}"

    row = f"| {l3_id} | {l3_case['metric']} ({unit}) | {l2_p50:.3f} | {l3_p50:.3f} | {delta_str} | {gate} | {status} |"
    return row, violation


_L3_TO_L2_OVERHEAD_ALIASES: dict[str, str] = {
    "l3_embed_text_b1_s32_float_ms": "l2_embed_text_b1_s32_ms",
    "l3_embed_text_b1_s32_b64_ms": "l2_embed_text_b1_s32_ms",
    "l3_embed_image_single_ms": "l2_embed_image_1img_ms",
    "l3_embed_trimodal_ms": "l2_embed_trimodal_e2e_ms",
    "l3_qwen4_tg_b1_tok_s": "l2_tg128_b1_prose_tok_s",
    "l3_qwen4_tg_b1_dflash2_tok_s": "l2_tg256_b1_code_dflash2_tok_s",
    "l3_qwen4_prefix_cached_ttft_ms": "l2_pp4096_cached_ttft_ms",
    "l3_qwen4_vision_4096_ttft_ms": "l2_vision_4096_ttft_ms",
}


def render_l3_vs_l2_overhead(l2_doc: dict[str, Any], l3_doc: dict[str, Any]) -> tuple[str, list[str]]:
    """Compare L3 serving results against L2 C-ABI baseline and check Rust host overhead gates."""
    l2_by_id = {c["id"]: c for c in l2_doc.get("cases", ()) if isinstance(c, dict) and isinstance(c.get("id"), str)}
    rows: list[str] = [
        "### L3 vs L2 Rust Host Overhead",
        "",
        "| Case | Metric | L2 p50 | L3 p50 | Delta | Gate | Status |",
        "| :--- | :--- | ---: | ---: | ---: | :---: | :---: |",
    ]
    violations: list[str] = []

    for l3_case in l3_doc.get("cases", ()):
        if not isinstance(l3_case, dict):
            continue
        l3_id = str(l3_case["id"])
        suffix = l3_id.removeprefix("l3_")
        l2_key = _L3_TO_L2_OVERHEAD_ALIASES.get(l3_id, f"l2_{suffix}")
        l2_case = l2_by_id.get(l2_key)
        if l2_case is None:
            continue
        row, violation = _evaluate_overhead_row(l3_id, suffix, l2_case, l3_case)
        rows.append(row)
        if violation is not None:
            violations.append(violation)

    rows.append("")
    if violations:
        rows.append(f"Overhead Gate: FAIL ({len(violations)} violation(s))")
        rows.extend(f"- {item}" for item in violations)
    else:
        rows.append("Overhead Gate: PASS")
    return "\n".join(rows), violations


def _validate_serve_cases(config: ServeBenchConfig) -> None:
    if config.cases is None:
        return
    if not config.cases or any(not tok.strip() for tok in config.cases):
        raise ValueError("--cases must not contain empty entries")
    if config.warp_bin is None or config.extra_model_paths:
        return
    coexist_requiring_extra = (
        L3_PPLX_COEXIST_CASE,
        *L3_EMBGEMMA2_EXTRA_CASES,
        L3_QWEN4_COEXIST_65K_CASE,
        L3_QWEN4_COEXIST_DFLASH2_CASE,
    )
    for case_name in config.cases:
        if case_name in coexist_requiring_extra:
            raise ValueError(f"--cases {case_name!r} with --warp-bin requires --extra-model-path")


def _validate_serve_flags(config: ServeBenchConfig) -> None:
    if config.speculative is not None and config.speculative not in SPECULATIVE_MODES:
        valid = ", ".join(SPECULATIVE_MODES)
        raise ValueError(f"unsupported --speculative {config.speculative!r} (expected one of: {valid})")
    if config.kv_codec is not None and config.kv_codec not in KV_CODEC_MODES:
        valid = ", ".join(KV_CODEC_MODES)
        raise ValueError(f"unsupported --kv-codec {config.kv_codec!r} (expected one of: {valid})")
    if config.ple_placement is not None and config.ple_placement not in PLE_PLACEMENT_MODES:
        valid = ", ".join(PLE_PLACEMENT_MODES)
        raise ValueError(f"unsupported --ple-placement {config.ple_placement!r} (expected one of: {valid})")
    if config.moe_vram_budget is not None and not _BYTE_SIZE_RE.fullmatch(config.moe_vram_budget.strip()):
        raise ValueError(
            f"invalid --moe-vram-budget {config.moe_vram_budget!r} (expected integer bytes or KiB/MiB/GiB)"
        )
    _validate_serve_cases(config)


def _validate_serve_config(config: ServeBenchConfig) -> None:
    if config.url is None and config.warp_bin is None:
        raise ValueError("specify either --url or --warp-bin + --model-path")
    if config.url is not None and config.warp_bin is not None:
        raise ValueError("cannot specify both --url and --warp-bin")
    if config.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if config.passes < 1:
        raise ValueError("--passes must be >= 1")
    if config.max_tokens < 1:
        raise ValueError("--max-tokens must be >= 1")
    _validate_serve_flags(config)


def build_classify_short_noul_payload(model_id: str) -> dict[str, Any]:
    """Build a short P0-System1 /v1/classify noul request payload."""
    return {
        "model": model_id,
        "mode": "separate",
        "state": "What is the current share price of NVIDIA right now?",
        "questions": {
            "needs_web": {
                "type": "noul",
                "instructions": "Does this query require live external data?",
            }
        },
    }


def _build_classify_short_noul_payload(model_id: str) -> dict[str, Any]:
    return build_classify_short_noul_payload(model_id)


def _build_classify_choice_4_payload(model_id: str) -> dict[str, Any]:
    return {
        "model": model_id,
        "mode": "separate",
        "state": "Compute the eigenvalues of a 4x4 symmetric tridiagonal matrix in Python.",
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Select the best execution route.",
                "criteria": {
                    "local": "Answer directly from parametric knowledge",
                    "search": "Fetch fresh web results first",
                    "reason": "Multi-step mathematical derivation",
                    "code": "Run Python code to compute the result",
                },
            }
        },
    }


def _build_classify_opts_255_payload(model_id: str) -> dict[str, Any]:
    return {
        "model": model_id,
        "mode": "separate",
        "state": (
            "A team is profiling warp-level FP8 and NVFP4 GEMM tensor core throughput on NVIDIA Blackwell "
            "sm_120 using cuBLASLt and custom PTX epilogues."
        ),
        "questions": {
            "topic_255": {
                "type": "choice",
                "instructions": "Pick the single best matching fine-grained topic tag.",
                "criteria": {
                    f"tag_{i:03d}": (
                        "GPU tensor-core GEMM and CUDA kernel optimization"
                        if i == _PPLX_OPTS_255_TARGET_INDEX
                        else f"Fine-grained catalog category {i:03d}"
                    )
                    for i in range(_PPLX_OPTS_255_COUNT)
                },
            }
        },
    }


def _build_classify_multi_payload(model_id: str, *, mode: str) -> dict[str, Any]:
    n_words = len(_PROMPT_WORDS)
    body = " ".join(_PROMPT_WORDS[(i * 7 + 3) % n_words] for i in range(_PPLX_MULTI_STATE_WORDS))
    state = (
        "Incident #9021: API gateway p99 latency rose from 22 ms to 410 ms after deploying "
        "TLS session ticket rotation; 1.8% of /v1/classify requests returned HTTP 502. "
        f"Trace summary: {body}."
    )
    questions: dict[str, Any] = {
        "severity": {
            "type": "choice",
            "instructions": "Classify incident severity.",
            "criteria": {
                "sev1": "Full service outage affecting all users",
                "sev2": "Partial degradation or elevated 5xx errors",
                "sev3": "Minor non-customer-facing regression",
                "sev4": "Informational alert with no user impact",
            },
        },
        "complexity": {
            "type": "score",
            "instructions": "Score debugging complexity from 0 to 4.",
            "criteria": [
                "Trivial configuration typo",
                "Single-service log inspection",
                "Cross-component networking or TLS diagnosis",
                "Deep kernel or distributed consensus debugging",
                "Novel hardware or silicon errata investigation",
            ],
        },
        "rollback": {
            "type": "noul",
            "instructions": "Should the recent deployment be rolled back immediately?",
        },
        "customer_impact": {
            "type": "noul",
            "instructions": "Are external customers directly impacted by HTTP 502 errors?",
        },
        "owner_team": {
            "type": "choice",
            "instructions": "Route incident to the primary owning team.",
            "criteria": {
                "edge": "API gateway and TLS termination",
                "runtime": "Inference engine and GPU scheduling",
                "storage": "Model registry and disk I/O",
                "security": "Authentication and key management",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "Rate response urgency from 0 to 3.",
            "criteria": ["Backlog", "Next business day", "Same day", "Page on-call immediately"],
        },
        "needs_postmortem": {
            "type": "noul",
            "instructions": "Does this incident require a formal postmortem review?",
        },
        "root_cause_area": {
            "type": "choice",
            "instructions": "Identify the most likely root cause subsystem.",
            "criteria": {
                "tls": "TLS handshake or session ticket rotation",
                "gpu": "CUDA kernel or VRAM allocation",
                "dns": "Service discovery or DNS resolution",
                "client": "Malformed caller payload",
            },
        },
    }
    return {
        "model": model_id,
        "mode": mode,
        "state": state,
        "questions": questions,
    }


@dataclass(frozen=True)
class _ClassifyCaseSpec:
    key: str
    payload: dict[str, Any]
    rate_suffix: str
    rate_metric: str
    rate_unit: str
    rate_numerator: float = 1.0
    is_short: bool = False
    report_mbu: bool = False
    has_short_sla: bool = False


async def _send_classify(client: KeepAliveHttpClient, payload: dict[str, Any]) -> float:
    elapsed_ms, status_code, body = await client.post_json("/v1/classify", payload)
    if status_code != _HTTP_OK:
        detail = body if isinstance(body, str) else json.dumps(body)
        raise HttpStatusError(status_code, detail)
    if not isinstance(body, dict):
        raise ValueError("/v1/classify response must be a JSON object")
    return elapsed_ms


def _scale_mbu_from_l2_baseline(
    l2_baseline: dict[str, Any],
    l2_case_id: str,
    latency_p50_ms: float,
    gddr7_bw_gbs: float,
) -> float | None:
    base_bw = _extract_gddr7_bw(l2_baseline)
    if base_bw <= 0.0:
        return None
    for base_case in l2_baseline.get("cases", ()):
        if not isinstance(base_case, dict) or base_case.get("id") != l2_case_id:
            continue
        base_mbu = base_case.get("mbu_pct")
        base_p50 = base_case.get("p50")
        if (
            isinstance(base_mbu, (int, float))
            and isinstance(base_p50, (int, float))
            and base_mbu > 0.0
            and base_p50 > 0.0
        ):
            return float(base_mbu) * (float(base_p50) / latency_p50_ms) * (base_bw / gddr7_bw_gbs)
    return None


def _resolve_classify_mbu(
    ctx: _RunContext,
    l2_case_id: str,
    latency_p50_ms: float,
    metrics_text: str,
) -> float | None:
    if ctx.gddr7_bw_gbs <= 0.0 or latency_p50_ms <= 0.0:
        return None
    if ctx.active_weight_bytes is not None:
        return compute_classify_mbu_pct(latency_p50_ms, ctx.gddr7_bw_gbs, ctx.active_weight_bytes)
    if ctx.l2_baseline is not None:
        scaled = _scale_mbu_from_l2_baseline(ctx.l2_baseline, l2_case_id, latency_p50_ms, ctx.gddr7_bw_gbs)
        if scaled is not None:
            return scaled
    labeled_weights = parse_prometheus_model_metric(metrics_text, "warp_model_vram_weights_bytes", ctx.model_id)
    weight_bytes = (
        int(labeled_weights)
        if labeled_weights is not None and labeled_weights > 0.0
        else PPLX_DECIDER_ACTIVE_WEIGHT_BYTES
    )
    return compute_classify_mbu_pct(latency_p50_ms, ctx.gddr7_bw_gbs, weight_bytes)


async def _run_classify_case(ctx: _RunContext, spec: _ClassifyCaseSpec) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    for _ in range(ctx.warmup):
        await _send_classify(ctx.client, spec.payload)

    effective_passes = (
        max(ctx.passes, _PPLX_MIN_SHORT_PASSES)
        if spec.is_short and ctx.passes >= _PPLX_DEFAULT_PASSES_THRESHOLD
        else ctx.passes
    )
    lat_samples: list[float] = []
    rate_samples: list[float] = []
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(effective_passes):
            elapsed_ms = await _send_classify(ctx.client, spec.payload)
            lat_samples.append(elapsed_ms)
            rate_samples.append((spec.rate_numerator * 1000.0) / max(elapsed_ms, _MIN_OVERHEAD_BASE))
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    prom_text = await scrape_prometheus_text(ctx.client)
    prom = parse_prometheus_metrics(prom_text) if prom_text else {}
    pinned_mib = _extract_metric_by_suffix(prom, "pinned_ram_peak_bytes") / _BYTES_PER_MIB
    rss_mib = ram_poll.rss_peak_mib
    lat_stats = compute_stats(lat_samples)
    sla_limit = (
        compute_pplx_short_classify_sla_ms(
            tier=ctx.tier,
            vram_usable_mib=ctx.vram_usable_mib,
            sm_count=ctx.sm_count,
            gddr7_bw_gbs=ctx.gddr7_bw_gbs,
        )
        if spec.has_short_sla
        else None
    )
    mbu_pct = (
        _resolve_classify_mbu(ctx, f"l2_{spec.key}_latency_ms", lat_stats.p50, prom_text) if spec.report_mbu else None
    )
    return [
        _make_l3_case(
            case_id=f"l3_{spec.key}_latency_ms",
            metric="classify_latency",
            unit="ms",
            direction="lower_is_better",
            stats=lat_stats,
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=rss_mib,
            mbu_pct=mbu_pct,
            sla_limit=sla_limit,
        ),
        _make_l3_case(
            case_id=f"l3_{spec.key}_{spec.rate_suffix}",
            metric=spec.rate_metric,
            unit=spec.rate_unit,
            direction="higher_is_better",
            stats=compute_stats(rate_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=rss_mib,
        ),
    ]


async def _run_coexist_12b_pplx_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(2)
    cls_payload = _build_classify_short_noul_payload(ctx.model_id)

    async def run_once() -> float:
        nonce = ctx.next_nonce()
        chat_payload: dict[str, Any] = {
            "model": ctx.coexist_chat_model_id,
            "messages": [{"role": "user", "content": make_decode_prompt(nonce=nonce, slot=0)}],
            "max_tokens": ctx.max_tokens,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        first_token_event = asyncio.Event()
        chat_task = asyncio.create_task(
            ctx.client.stream_chat_completion(chat_payload, first_token_event=first_token_event)
        )
        first_token_waiter = asyncio.create_task(first_token_event.wait())
        try:
            await asyncio.wait(
                (chat_task, first_token_waiter),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not first_token_waiter.done():
                first_token_waiter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await first_token_waiter
            if chat_task.done():
                await chat_task
            elapsed_ms = await _send_classify(ctx.client, cls_payload)
            if not chat_task.done():
                await chat_task
        except BaseException:
            first_token_waiter.cancel()
            chat_task.cancel()
            with contextlib.suppress(BaseException):
                await first_token_waiter
            with contextlib.suppress(BaseException):
                await chat_task
            raise
        return elapsed_ms

    for _ in range(ctx.warmup):
        await run_once()

    lat_samples: list[float] = []
    rate_samples: list[float] = []
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            elapsed_ms = await run_once()
            lat_samples.append(elapsed_ms)
            rate_samples.append(1000.0 / max(elapsed_ms, _MIN_OVERHEAD_BASE))
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    prom = await scrape_prometheus_metrics(ctx.client)
    pinned_mib = _extract_metric_by_suffix(prom, "pinned_ram_peak_bytes") / _BYTES_PER_MIB
    rss_mib = ram_poll.rss_peak_mib
    return [
        _make_l3_case(
            case_id="l3_coexist_12b_pplx_latency_ms",
            metric="classify_coexist_latency",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(lat_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=rss_mib,
        ),
        _make_l3_case(
            case_id="l3_coexist_12b_pplx_req_s",
            metric="classify_coexist_throughput",
            unit=_UNIT_REQ_S,
            direction="higher_is_better",
            stats=compute_stats(rate_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=rss_mib,
        ),
    ]


async def _execute_pplx_l3_cases(ctx: _RunContext, case_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    spec_map: dict[str, _ClassifyCaseSpec] = {
        "classify_short_noul": _ClassifyCaseSpec(
            key="classify_short_noul",
            payload=_build_classify_short_noul_payload(ctx.model_id),
            rate_suffix="req_s",
            rate_metric="classify_throughput",
            rate_unit=_UNIT_REQ_S,
            is_short=True,
            report_mbu=True,
            has_short_sla=True,
        ),
        "classify_choice_4": _ClassifyCaseSpec(
            key="classify_choice_4",
            payload=_build_classify_choice_4_payload(ctx.model_id),
            rate_suffix="req_s",
            rate_metric="classify_throughput",
            rate_unit=_UNIT_REQ_S,
            is_short=True,
        ),
        "classify_opts_255": _ClassifyCaseSpec(
            key="classify_opts_255",
            payload=_build_classify_opts_255_payload(ctx.model_id),
            rate_suffix="req_s",
            rate_metric="classify_throughput",
            rate_unit=_UNIT_REQ_S,
        ),
        "classify_multi_sep": _ClassifyCaseSpec(
            key="classify_multi_sep",
            payload=_build_classify_multi_payload(ctx.model_id, mode="separate"),
            rate_suffix="q_s",
            rate_metric="classify_question_throughput",
            rate_unit=_UNIT_Q_S,
            rate_numerator=float(_PPLX_MULTI_QUESTION_COUNT),
        ),
        "classify_multi_iso": _ClassifyCaseSpec(
            key="classify_multi_iso",
            payload=_build_classify_multi_payload(ctx.model_id, mode="isolated"),
            rate_suffix="q_s",
            rate_metric="classify_question_throughput",
            rate_unit=_UNIT_Q_S,
            rate_numerator=float(_PPLX_MULTI_QUESTION_COUNT),
        ),
    }
    cases_out: list[dict[str, Any]] = []
    for case_key in case_keys:
        if case_key in spec_map:
            cases_out.extend(await _run_classify_case(ctx, spec_map[case_key]))
        elif case_key == L3_PPLX_COEXIST_CASE:
            cases_out.extend(await _run_coexist_12b_pplx_case(ctx))
    return cases_out


def _make_embed_text(*, words_count: int, nonce: int, item_idx: int = 0) -> str:
    n_words = len(_PROMPT_WORDS)
    stride = 5 + ((nonce + item_idx) % 7)
    offset = (nonce * 11 + item_idx * 17) % n_words
    body = " ".join(_PROMPT_WORDS[(offset + i * stride) % n_words] for i in range(words_count))
    return f"Embed item {nonce:06d}-{item_idx:02d}: {body}."


def build_embed_short_text_payload(
    model_id: str,
    *,
    encoding_format: str = "base64",
    dimensions: int = _EMBGEMMA2_DEFAULT_DIM,
    nonce: int = 1,
) -> dict[str, Any]:
    """Build a B=1 ~32-token POST /v1/embeddings payload."""
    return {
        "model": model_id,
        "input": _make_embed_text(words_count=_EMBGEMMA2_SHORT_WORDS, nonce=nonce),
        "encoding_format": encoding_format,
        "dimensions": dimensions,
    }


def build_embed_batch_text_payload(
    model_id: str,
    *,
    batch_size: int = _EMBGEMMA2_B64_BATCH,
    encoding_format: str = "base64",
    dimensions: int = _EMBGEMMA2_DEFAULT_DIM,
    nonce: int = 1,
) -> dict[str, Any]:
    """Build a batched ~64-token-per-item POST /v1/embeddings payload."""
    return {
        "model": model_id,
        "input": [
            _make_embed_text(words_count=_EMBGEMMA2_BATCH_WORDS, nonce=nonce, item_idx=idx) for idx in range(batch_size)
        ],
        "encoding_format": encoding_format,
        "dimensions": dimensions,
    }


def build_embed_image_payload(
    model_id: str,
    *,
    image_size: int = _VISION_IMAGE_SIZE,
    encoding_format: str = "base64",
    dimensions: int = _EMBGEMMA2_DEFAULT_DIM,
    seed: int = 1,
) -> dict[str, Any]:
    """Build a single-image multimodal POST /v1/embeddings payload."""
    return {
        "model": model_id,
        "input": {
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": make_deterministic_png_data_uri(image_size, image_size, seed=seed)},
                }
            ]
        },
        "encoding_format": encoding_format,
        "dimensions": dimensions,
    }


def build_embed_audio_payload(
    model_id: str,
    *,
    duration_s: float = _WAV_DEFAULT_DURATION_S,
    encoding_format: str = "base64",
    dimensions: int = _EMBGEMMA2_DEFAULT_DIM,
    seed: int = 1,
) -> dict[str, Any]:
    """Build a single-audio multimodal POST /v1/embeddings payload."""
    return {
        "model": model_id,
        "input": {
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": make_deterministic_wav_base64(duration_s, sample_rate=_WAV_SAMPLE_RATE, seed=seed),
                        "format": "wav",
                    },
                }
            ]
        },
        "encoding_format": encoding_format,
        "dimensions": dimensions,
    }


def build_embed_trimodal_payload(
    model_id: str,
    *,
    audio_duration_s: float = _EMBGEMMA2_TRIMODAL_AUDIO_S,
    encoding_format: str = "base64",
    dimensions: int = _EMBGEMMA2_DEFAULT_DIM,
    seed: int = 1,
) -> dict[str, Any]:
    """Build an interleaved text + PNG + WAV trimodal POST /v1/embeddings payload."""
    return {
        "model": model_id,
        "input": {
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Trimodal embedding query #{seed:06d}: describe visual scene geometry and acoustic tone."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": make_deterministic_png_data_uri(_VISION_IMAGE_SIZE, _VISION_IMAGE_SIZE, seed=seed)
                    },
                },
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": make_deterministic_wav_base64(
                            audio_duration_s, sample_rate=_WAV_SAMPLE_RATE, seed=seed
                        ),
                        "format": "wav",
                    },
                },
            ]
        },
        "encoding_format": encoding_format,
        "dimensions": dimensions,
    }


def build_rerank_payload(
    model_id: str,
    *,
    mode: str,
    dimensions: int = _EMBGEMMA2_RERANK_DIM,
    top_n: int | None = None,
    cross_encoder_model: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic 16-document POST /v1/rerank request payload."""
    docs = [_RERANK_DOCUMENTS[idx % len(_RERANK_DOCUMENTS)] for idx in range(_EMBGEMMA2_RERANK_DOC_COUNT)]
    payload: dict[str, Any] = {
        "model": model_id,
        "query": _RERANK_QUERY,
        "documents": docs,
        "mode": mode,
        "dimensions": dimensions,
        "return_documents": False,
    }
    if top_n is not None:
        payload["top_n"] = top_n
        if mode == "hybrid":
            payload["pre_filter_k"] = min(_EMBGEMMA2_RERANK_DOC_COUNT, top_n * _EMBGEMMA2_HYBRID_OVERFETCH_FACTOR)
    if cross_encoder_model is not None:
        payload["cross_encoder_model"] = cross_encoder_model
    return payload


async def _send_embeddings(
    client: KeepAliveHttpClient,
    payload: dict[str, Any],
    *,
    expected_count: int,
) -> float:
    elapsed_ms, status_code, body = await client.post_json("/v1/embeddings", payload)
    if status_code != _HTTP_OK:
        detail = body if isinstance(body, str) else json.dumps(body)
        raise HttpStatusError(status_code, detail)
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise ValueError("/v1/embeddings response must be a JSON object with a 'data' list")
    if len(body["data"]) != expected_count:
        raise ValueError(f"/v1/embeddings returned {len(body['data'])} items, expected {expected_count}")
    return elapsed_ms


async def _send_rerank(client: KeepAliveHttpClient, payload: dict[str, Any]) -> float:
    elapsed_ms, status_code, body = await client.post_json("/v1/rerank", payload)
    if status_code != _HTTP_OK:
        detail = body if isinstance(body, str) else json.dumps(body)
        raise HttpStatusError(status_code, detail)
    if not isinstance(body, dict) or not isinstance(body.get("results"), list):
        raise ValueError("/v1/rerank response must be a JSON object with a 'results' list")
    return elapsed_ms


def _compute_slot_decode_tok_s(slot_metrics: list[StreamMetrics]) -> float:
    total_dec_toks = 0.0
    total_dec_sec = 0.0
    for item in slot_metrics:
        toks = _effective_completion_tokens(item)
        if toks >= _MIN_DECODE_TOKENS and item.first_token_ns > 0 and item.last_token_ns > item.first_token_ns:
            total_dec_toks += float(toks - 1)
            total_dec_sec += (item.last_token_ns - item.first_token_ns) / 1e9
    if total_dec_toks > 0.0 and total_dec_sec > 0.0:
        return total_dec_toks / total_dec_sec
    if not slot_metrics:
        return 0.0
    rates = [compute_batch_decode_tok_s([item]) for item in slot_metrics]
    return sum(rates) / float(len(rates))


def compute_saturation_decode_tok_s(slot_results: list[list[StreamMetrics]]) -> float:
    """Compute aggregate Pipeline A decode tok/s across B concurrent sequential saturation workers."""
    return sum(_compute_slot_decode_tok_s(slot_metrics) for slot_metrics in slot_results)


@dataclass(frozen=True)
class _EmbedLatencySpec:
    case_id: str
    metric: str
    make_payload: Callable[[int], dict[str, Any]]
    sla_limit: float | None = None
    is_short: bool = False


async def _run_embed_latency_case(ctx: _RunContext, spec: _EmbedLatencySpec) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    effective_passes = (
        max(ctx.passes, _PPLX_MIN_SHORT_PASSES)
        if spec.is_short and ctx.passes >= _PPLX_DEFAULT_PASSES_THRESHOLD
        else ctx.passes
    )
    for _ in range(ctx.warmup):
        await _send_embeddings(ctx.client, spec.make_payload(ctx.next_nonce()), expected_count=1)

    pass_payloads = [spec.make_payload(ctx.next_nonce()) for _ in range(effective_passes)]
    prom_before_text = await scrape_prometheus_text(ctx.client)
    pb_before = parse_pipe_b_metrics(prom_before_text)

    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        lat_samples = [await _send_embeddings(ctx.client, payload, expected_count=1) for payload in pass_payloads]
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    prom_after_text = await scrape_prometheus_text(ctx.client)
    pb_after = parse_pipe_b_metrics(prom_after_text)
    delta = compute_pipe_b_metrics_delta(pb_before, pb_after)
    pinned_mib = pb_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    extras = build_pipe_b_case_extras(
        delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
    )
    merged_extras = _merge_multimodal_telemetry_extras(
        extras,
        prom_before_text,
        prom_after_text,
        model_id=ctx.model_id,
        passes=effective_passes,
    )
    return [
        _make_l3_case(
            case_id=spec.case_id,
            metric=spec.metric,
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(lat_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            sla_limit=spec.sla_limit,
            extras=merged_extras,
        )
    ]


async def _run_embed_batch_throughput_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    for _ in range(ctx.warmup):
        warmup_payload = build_embed_batch_text_payload(ctx.model_id, nonce=ctx.next_nonce())
        await _send_embeddings(ctx.client, warmup_payload, expected_count=_EMBGEMMA2_B64_BATCH)

    pass_payloads = [build_embed_batch_text_payload(ctx.model_id, nonce=ctx.next_nonce()) for _ in range(ctx.passes)]
    prom_before_text = await scrape_prometheus_text(ctx.client)
    pb_before = parse_pipe_b_metrics(prom_before_text)

    emb_s_samples: list[float] = []
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for payload in pass_payloads:
            elapsed_ms = await _send_embeddings(ctx.client, payload, expected_count=_EMBGEMMA2_B64_BATCH)
            emb_s_samples.append((float(_EMBGEMMA2_B64_BATCH) * 1000.0) / max(elapsed_ms, _MIN_OVERHEAD_BASE))
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    prom_after_text = await scrape_prometheus_text(ctx.client)
    pb_after = parse_pipe_b_metrics(prom_after_text)
    delta = compute_pipe_b_metrics_delta(pb_before, pb_after)
    pinned_mib = pb_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    extras = build_pipe_b_case_extras(
        delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
    )
    return [
        _make_l3_case(
            case_id="l3_embed_text_b64_s64_emb_s",
            metric="embed_throughput",
            unit=_UNIT_EMB_S,
            direction="higher_is_better",
            stats=compute_stats(emb_s_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        )
    ]


async def _run_rerank_case(ctx: _RunContext, *, hybrid: bool) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    if hybrid:
        case_id = "l3_rerank_hybrid_16_ms"
        metric = "rerank_hybrid_latency"
        payload = build_rerank_payload(
            ctx.model_id,
            mode="hybrid",
            dimensions=_EMBGEMMA2_RERANK_DIM,
            top_n=_EMBGEMMA2_HYBRID_TOP_N,
            cross_encoder_model=ctx.coexist_classify_model_id,
        )
    else:
        case_id = "l3_rerank_dense_16_ms"
        metric = "rerank_dense_latency"
        payload = build_rerank_payload(
            ctx.model_id,
            mode="dense",
            dimensions=_EMBGEMMA2_RERANK_DIM,
        )

    for _ in range(ctx.warmup):
        await _send_rerank(ctx.client, payload)

    prom_before_text = await scrape_prometheus_text(ctx.client)
    pb_before = parse_pipe_b_metrics(prom_before_text)

    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        lat_samples = [await _send_rerank(ctx.client, payload) for _ in range(ctx.passes)]
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    prom_after_text = await scrape_prometheus_text(ctx.client)
    pb_after = parse_pipe_b_metrics(prom_after_text)
    delta = compute_pipe_b_metrics_delta(pb_before, pb_after)
    pinned_mib = pb_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    lat_stats = compute_stats(lat_samples)
    extras = build_pipe_b_case_extras(
        delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
    )
    extras["rerank_docs_s"] = (float(_EMBGEMMA2_RERANK_DOC_COUNT) * 1000.0) / max(lat_stats.p50, _MIN_OVERHEAD_BASE)
    return [
        _make_l3_case(
            case_id=case_id,
            metric=metric,
            unit="ms",
            direction="lower_is_better",
            stats=lat_stats,
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        )
    ]


async def _run_background_chat_saturation(
    ctx: _RunContext,
    *,
    chat_model_id: str,
    first_token_event: asyncio.Event,
    stop_event: asyncio.Event,
) -> list[StreamMetrics]:
    completed: list[StreamMetrics] = []
    while not stop_event.is_set():
        payload: dict[str, Any] = {
            "model": chat_model_id,
            "messages": [{"role": "user", "content": make_decode_prompt(nonce=ctx.next_nonce(), slot=0)}],
            "max_tokens": ctx.max_tokens,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        metrics = await ctx.client.stream_chat_completion(
            payload,
            first_token_event=first_token_event if not first_token_event.is_set() else None,
        )
        completed.append(metrics)
        if not first_token_event.is_set():
            first_token_event.set()
        await asyncio.sleep(0)
    return completed


async def _await_first_token_or_worker_failure(
    chat_task: asyncio.Task[list[StreamMetrics]],
    first_token_event: asyncio.Event,
) -> None:
    waiter = asyncio.create_task(first_token_event.wait())
    try:
        await asyncio.wait((chat_task, waiter), return_when=asyncio.FIRST_COMPLETED)
    finally:
        if not waiter.done():
            waiter.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await waiter
    if chat_task.done():
        await chat_task


async def _run_coexist_embgemma2_case(
    ctx: _RunContext,
    *,
    case_id: str,
    chat_model_id: str,
) -> list[dict[str, Any]]:
    await ctx.client.prewarm(2)
    effective_passes = (
        max(ctx.passes, _QWEN4_DFLASH2_COEXIST_MIN_PROBES)
        if ctx.passes >= _PPLX_DEFAULT_PASSES_THRESHOLD
        else ctx.passes
    )
    for _ in range(ctx.warmup):
        warmup_payload = build_embed_short_text_payload(ctx.model_id, encoding_format="base64", nonce=ctx.next_nonce())
        await _send_embeddings(ctx.client, warmup_payload, expected_count=1)

    pass_payloads = [
        build_embed_short_text_payload(ctx.model_id, encoding_format="base64", nonce=ctx.next_nonce())
        for _ in range(effective_passes)
    ]
    prom_before_text = await scrape_prometheus_text(ctx.client)
    pb_before = parse_pipe_b_metrics(prom_before_text)

    first_token_event = asyncio.Event()
    stop_event = asyncio.Event()
    chat_task = asyncio.create_task(
        _run_background_chat_saturation(
            ctx,
            chat_model_id=chat_model_id,
            first_token_event=first_token_event,
            stop_event=stop_event,
        )
    )

    lat_samples: list[float] = []
    try:
        await _await_first_token_or_worker_failure(chat_task, first_token_event)
        with (
            VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
            HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
        ):
            for payload in pass_payloads:
                if chat_task.done():
                    await chat_task
                lat_samples.append(await _send_embeddings(ctx.client, payload, expected_count=1))
            poll = poller.stop()
            ram_poll = ram_poller.stop()
        stop_event.set()
        chat_metrics = await chat_task
    except BaseException:
        stop_event.set()
        chat_task.cancel()
        with contextlib.suppress(BaseException):
            await chat_task
        raise

    prom_after_text = await scrape_prometheus_text(ctx.client)
    pb_after = parse_pipe_b_metrics(prom_after_text)
    delta = compute_pipe_b_metrics_delta(pb_before, pb_after)
    pinned_mib = pb_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    pipe_a_decode_tok_s = compute_saturation_decode_tok_s([chat_metrics])
    extras = build_pipe_b_case_extras(
        delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
        pipe_a_decode_tok_s=pipe_a_decode_tok_s,
    )
    return [
        _make_l3_case(
            case_id=case_id,
            metric="embed_coexist_latency",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(lat_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            sla_limit=_EMBGEMMA2_P0_ULTRA_SLA_MS,
            extras=extras,
        )
    ]


def _matches_chat_family(model_id: str, default_chat_model: str) -> bool:
    lower = model_id.lower()
    if "26b" in default_chat_model.lower():
        return "26b" in lower
    if "12b" in default_chat_model.lower():
        return "12b" in lower
    return model_id == default_chat_model


def _resolve_embgemma2_coexist_chat_id(
    ctx: _RunContext,
    *,
    default_chat_model: str,
    both_chat_coexist: bool = False,
) -> str:
    override = ctx.coexist_model_override
    if (
        override
        and override != ctx.coexist_classify_model_id
        and not is_embedding_gemma2_model(override)
        and (not both_chat_coexist or _matches_chat_family(override, default_chat_model))
    ):
        return override
    if default_chat_model in ctx.coexist_models:
        return default_chat_model
    chat_candidates = [
        mid
        for mid in ctx.coexist_models
        if not is_embedding_gemma2_model(mid) and mid != ctx.coexist_classify_model_id and "pplx" not in mid.lower()
    ]
    for mid in chat_candidates:
        if _matches_chat_family(mid, default_chat_model):
            return mid
    if not both_chat_coexist and chat_candidates:
        return chat_candidates[0]
    return default_chat_model


def _resolve_coexist_classify_model_id(
    config: ServeBenchConfig,
    effective_cases: tuple[str, ...],
    coexist_models: tuple[str, ...],
) -> str:
    override = config.coexist_model_id
    has_chat_coexist = any(
        case in effective_cases
        for case in (L3_PPLX_COEXIST_CASE, L3_EMBGEMMA2_COEXIST_12B_CASE, L3_EMBGEMMA2_COEXIST_26B_CASE)
    )
    if (
        override
        and not is_embedding_gemma2_model(override)
        and (
            "pplx" in override.lower() or (L3_EMBGEMMA2_HYBRID_RERANK_CASE in effective_cases and not has_chat_coexist)
        )
    ):
        return override
    for mid in coexist_models:
        if "pplx" in mid.lower():
            return mid
    if L3_EMBGEMMA2_HYBRID_RERANK_CASE in effective_cases and not has_chat_coexist:
        for mid in coexist_models:
            if not is_embedding_gemma2_model(mid):
                return mid
    return PPLX_DECIDER_MODEL_ID


async def _execute_embgemma2_l3_cases(ctx: _RunContext, case_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    latency_specs: dict[str, _EmbedLatencySpec] = {
        "embed_text_b1_s32_float": _EmbedLatencySpec(
            case_id="l3_embed_text_b1_s32_float_ms",
            metric="embed_latency",
            make_payload=lambda n: build_embed_short_text_payload(ctx.model_id, encoding_format="float", nonce=n),
            sla_limit=_EMBGEMMA2_P0_ULTRA_SLA_MS,
            is_short=True,
        ),
        "embed_text_b1_s32_b64": _EmbedLatencySpec(
            case_id="l3_embed_text_b1_s32_b64_ms",
            metric="embed_latency",
            make_payload=lambda n: build_embed_short_text_payload(ctx.model_id, encoding_format="base64", nonce=n),
            sla_limit=_EMBGEMMA2_P0_ULTRA_SLA_MS,
            is_short=True,
        ),
        "embed_image_single": _EmbedLatencySpec(
            case_id="l3_embed_image_single_ms",
            metric="embed_image_latency",
            make_payload=lambda n: build_embed_image_payload(ctx.model_id, seed=n),
        ),
        "embed_audio_30s": _EmbedLatencySpec(
            case_id="l3_embed_audio_30s_ms",
            metric="embed_audio_latency",
            make_payload=lambda n: build_embed_audio_payload(ctx.model_id, seed=n),
        ),
        "embed_trimodal": _EmbedLatencySpec(
            case_id="l3_embed_trimodal_ms",
            metric="embed_trimodal_latency",
            make_payload=lambda n: build_embed_trimodal_payload(ctx.model_id, seed=n),
        ),
    }
    both_chat_coexist = L3_EMBGEMMA2_COEXIST_12B_CASE in case_keys and L3_EMBGEMMA2_COEXIST_26B_CASE in case_keys
    cases_out: list[dict[str, Any]] = []
    for case_key in case_keys:
        if case_key in latency_specs:
            cases_out.extend(await _run_embed_latency_case(ctx, latency_specs[case_key]))
        elif case_key == "embed_text_b64_s64":
            cases_out.extend(await _run_embed_batch_throughput_case(ctx))
        elif case_key == "rerank_dense_16":
            cases_out.extend(await _run_rerank_case(ctx, hybrid=False))
        elif case_key == L3_EMBGEMMA2_HYBRID_RERANK_CASE:
            cases_out.extend(await _run_rerank_case(ctx, hybrid=True))
        elif case_key == L3_EMBGEMMA2_COEXIST_12B_CASE:
            chat_id = _resolve_embgemma2_coexist_chat_id(
                ctx, default_chat_model=DEFAULT_L2_MODEL_ID, both_chat_coexist=both_chat_coexist
            )
            cases_out.extend(
                await _run_coexist_embgemma2_case(ctx, case_id="l3_coexist_12b_embgemma2_ms", chat_model_id=chat_id)
            )
        elif case_key == L3_EMBGEMMA2_COEXIST_26B_CASE:
            chat_id = _resolve_embgemma2_coexist_chat_id(
                ctx, default_chat_model=GEMMA4_26B_MODEL_ID, both_chat_coexist=both_chat_coexist
            )
            cases_out.extend(
                await _run_coexist_embgemma2_case(ctx, case_id="l3_coexist_26b_embgemma2_ms", chat_model_id=chat_id)
            )
    return cases_out


def _make_qwen4_shared_prefix() -> str:
    n_words = len(_PROMPT_WORDS)
    body = " ".join(_PROMPT_WORDS[(i * 11 + 5) % n_words] for i in range(_QWEN4_PREFIX_CACHE_WORDS))
    return f"Shared Qwen4 engineering context dossier: {body}."


def _build_qwen4_image_payload(
    ctx: _RunContext,
    *,
    image_size: int,
    seed: int,
    nonce: int,
    max_tokens: int,
) -> dict[str, Any]:
    return _base_chat_payload(
        ctx,
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": make_deterministic_png_data_uri(image_size, image_size, seed=seed)},
                    },
                    {
                        "type": "text",
                        "text": (
                            f"Qwen4 visual query #{nonce:06d}. "
                            "Describe the main colors and geometric pattern in one concise sentence."
                        ),
                    },
                ],
            }
        ],
        max_tokens=max_tokens,
    )


def _resolve_qwen4_coexist_embed_id(ctx: _RunContext) -> str:
    if ctx.coexist_model_override and is_embedding_gemma2_model(ctx.coexist_model_override):
        return ctx.coexist_model_override
    for mid in ctx.coexist_models:
        if is_embedding_gemma2_model(mid):
            return mid
    return EMBEDDING_GEMMA2_MODEL_ID


async def _collect_qwen4_case_extras(
    ctx: _RunContext,
    prom_before_text: str,
    poll: PollSummary,
    ram_poll: HostRamPollSummary,
    *,
    multimodal_passes: int | None = None,
) -> tuple[str, float, dict[str, int | float], Phase16CaseMetrics]:
    prom_after_text = await scrape_prometheus_text(ctx.client)
    p16_before = parse_phase16_metrics(prom_before_text, model_id=ctx.model_id)
    p16_after = parse_phase16_metrics(prom_after_text, model_id=ctx.model_id)
    gdn_before = parse_gdn_cache_metrics(prom_before_text, model_id=ctx.model_id)
    gdn_after = parse_gdn_cache_metrics(prom_after_text, model_id=ctx.model_id)
    p16_delta = compute_phase16_metrics_delta(p16_before, p16_after)
    gdn_delta = compute_gdn_cache_metrics_delta(gdn_before, gdn_after)
    pinned_mib = p16_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    base_extras = build_phase16_case_extras(
        p16_delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
        force_include=True,
    )
    if multimodal_passes is not None:
        base_extras = _merge_multimodal_telemetry_extras(
            base_extras,
            prom_before_text,
            prom_after_text,
            model_id=ctx.model_id,
            passes=multimodal_passes,
        )
    extras = merge_gdn_cache_extras(base_extras, gdn_delta)
    return prom_after_text, pinned_mib, extras, p16_delta


async def _run_qwen4_ttft_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)

    async def send_prefill(prompt: str) -> StreamMetrics:
        return await ctx.client.stream_chat_completion(
            _base_chat_payload(ctx, [{"role": "user", "content": prompt}], max_tokens=1)
        )

    word_budget = await calibrate_cold_word_budget(
        send_prefill,
        target_tokens=_QWEN4_TTFT_TARGET_TOKENS,
        warmup=ctx.warmup,
        next_nonce=ctx.next_nonce,
    )
    prom_before_text = await scrape_prometheus_text(ctx.client)

    ttft_samples: list[float] = []
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            prompt = make_cold_prompt(_QWEN4_TTFT_TARGET_TOKENS, nonce=ctx.next_nonce(), word_budget=word_budget)
            metrics = await send_prefill(prompt)
            ttft_samples.append(metrics.ttft_ms)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    _, pinned_mib, extras, _ = await _collect_qwen4_case_extras(ctx, prom_before_text, poll, ram_poll)
    return [
        _make_l3_case(
            case_id="l3_qwen4_ttft_p50_ms",
            metric="ttft",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(ttft_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        )
    ]


async def _run_qwen4_tg_b1_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    gen_tokens = ctx.max_tokens

    async def run_once() -> StreamMetrics:
        payload = _base_chat_payload(
            ctx,
            [{"role": "user", "content": make_decode_prompt(nonce=ctx.next_nonce(), slot=0)}],
            max_tokens=gen_tokens,
        )
        return await ctx.client.stream_chat_completion(payload)

    for _ in range(ctx.warmup):
        await run_once()

    prom_before_text = await scrape_prometheus_text(ctx.client)

    tok_s_samples: list[float] = []
    itl_samples: list[float] = []
    prompt_tokens_observed = 128
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            metrics = await run_once()
            tok_s_samples.append(compute_batch_decode_tok_s([metrics]))
            if metrics.prompt_tokens > 0:
                prompt_tokens_observed = metrics.prompt_tokens
            itl_samples.extend(metrics.itl_ms_list)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    prom_after_text, pinned_mib, extras, p16_delta = await _collect_qwen4_case_extras(
        ctx, prom_before_text, poll, ram_poll
    )
    tok_s_stats = compute_stats(tok_s_samples)
    mbu_tok_s = (
        tok_s_stats.p50 / p16_delta.tokens_per_verify_step
        if p16_delta.spec_verify_steps > 0
        and p16_delta.tokens_per_verify_step is not None
        and p16_delta.tokens_per_verify_step > 1.0
        else tok_s_stats.p50
    )
    mbu_pct = _resolve_case_mbu(
        ctx,
        _MbuQuery(
            l2_case_id="l2_tg512_b1_tok_s",
            tok_s_p50=mbu_tok_s,
            batch_size=1,
            prompt_tokens=prompt_tokens_observed,
            gen_tokens=gen_tokens,
        ),
        prom_after_text,
    )
    if itl_samples:
        extras["itl_p50_ms"] = compute_stats(itl_samples).p50
    return [
        _make_l3_case(
            case_id="l3_qwen4_tg_b1_tok_s",
            metric="decode_throughput",
            unit=_UNIT_TOK_S,
            direction="higher_is_better",
            stats=tok_s_stats,
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            mbu_pct=mbu_pct,
            extras=extras,
        )
    ]


async def _run_qwen4_prefix_cached_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    shared_prefix = _make_qwen4_shared_prefix()

    async def send_turn(turn_idx: int) -> StreamMetrics:
        prompt = f"{shared_prefix} Turn {turn_idx:06d}: state the main subsystem name in one word."
        return await ctx.client.stream_chat_completion(
            _base_chat_payload(ctx, [{"role": "user", "content": prompt}], max_tokens=1)
        )

    # Prime the hybrid 4-plane (KV + GDN + QSA + PLE) Prefix Cache once.
    await send_turn(0)
    for _ in range(ctx.warmup):
        await send_turn(ctx.next_nonce())

    prom_before_text = await scrape_prometheus_text(ctx.client)

    ttft_samples: list[float] = []
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            metrics = await send_turn(ctx.next_nonce())
            ttft_samples.append(metrics.ttft_ms)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    _, pinned_mib, extras, _ = await _collect_qwen4_case_extras(ctx, prom_before_text, poll, ram_poll)
    return [
        _make_l3_case(
            case_id="l3_qwen4_prefix_cached_ttft_ms",
            metric="ttft_cached",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(ttft_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        )
    ]


async def _run_qwen4_tools_xml_sse_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    for _ in range(ctx.warmup):
        await ctx.client.stream_chat_completion(_build_llg_payload(ctx, "tg128_b1_llg_tools", ctx.next_nonce()))

    prom_before_text = await scrape_prometheus_text(ctx.client)

    e2e_samples: list[float] = []
    ttft_samples: list[float] = []
    tok_s_samples: list[float] = []
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            metrics = await ctx.client.stream_chat_completion(
                _build_llg_payload(ctx, "tg128_b1_llg_tools", ctx.next_nonce())
            )
            e2e_samples.append(metrics.e2e_ms)
            ttft_samples.append(metrics.ttft_ms)
            tok_s_samples.append(compute_batch_decode_tok_s([metrics]))
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    _, pinned_mib, extras, _ = await _collect_qwen4_case_extras(ctx, prom_before_text, poll, ram_poll)
    extras["ttft_p50_ms"] = compute_stats(ttft_samples).p50
    extras["decode_tok_s_p50"] = compute_stats(tok_s_samples).p50
    return [
        _make_l3_case(
            case_id="l3_qwen4_tools_xml_sse_ms",
            metric="tools_xml_sse_latency",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(e2e_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        )
    ]


async def _run_qwen4_vision_4096_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    gen_tokens = _VISION_GEN_TOKENS if ctx.max_tokens == _DEFAULT_GEN_TOKENS else ctx.max_tokens
    for _ in range(ctx.warmup):
        nonce = ctx.next_nonce()
        payload = _build_qwen4_image_payload(
            ctx, image_size=_QWEN4_4K_IMAGE_SIZE, seed=nonce, nonce=nonce, max_tokens=gen_tokens
        )
        await ctx.client.stream_chat_completion(payload)

    pass_nonces = [ctx.next_nonce() for _ in range(ctx.passes)]
    pass_payloads = [
        _build_qwen4_image_payload(
            ctx,
            image_size=_QWEN4_4K_IMAGE_SIZE,
            seed=nonce,
            nonce=nonce,
            max_tokens=gen_tokens,
        )
        for nonce in pass_nonces
    ]
    prom_before_text = await scrape_prometheus_text(ctx.client)
    ttft_samples, poll, ram_poll = await _measure_payload_ttfts(ctx, pass_payloads)
    _, pinned_mib, merged, _ = await _collect_qwen4_case_extras(
        ctx,
        prom_before_text,
        poll,
        ram_poll,
        multimodal_passes=ctx.passes,
    )
    merged["patches"] = _QWEN4_4K_PATCHES
    merged["image_size"] = _QWEN4_4K_IMAGE_SIZE
    return [
        _make_l3_case(
            case_id="l3_qwen4_vision_4096_ttft_ms",
            metric="vision_ttft",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(ttft_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=merged,
        )
    ]


async def _run_background_qwen4_65k_vit(
    ctx: _RunContext,
    *,
    image_data_uri: str,
    started_event: asyncio.Event,
) -> StreamMetrics:
    try:
        nonce = ctx.next_nonce()
        payload = _base_chat_payload(
            ctx,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_data_uri}},
                        {
                            "type": "text",
                            "text": f"Ultra-high-res visual query #{nonce:06d}. Name the dominant color.",
                        },
                    ],
                }
            ],
            max_tokens=1,
        )
    finally:
        started_event.set()
    return await ctx.client.stream_chat_completion(payload)


async def _wait_for_qwen4_vit_gpu_entry(
    ctx: _RunContext,
    *,
    embed_model_id: str,
    vit_task: asyncio.Task[StreamMetrics],
    yields_baseline: float,
) -> None:
    deadline = time.monotonic() + _QWEN4_COEXIST_ENTRY_TIMEOUT_S
    while not vit_task.done():
        probe_payload = build_embed_short_text_payload(embed_model_id, encoding_format="base64", nonce=ctx.next_nonce())
        await _send_embeddings(ctx.client, probe_payload, expected_count=1)
        if vit_task.done():
            break
        poll_pb = parse_pipe_b_metrics(await scrape_prometheus_text(ctx.client))
        if poll_pb.pipe_a_preempt_yields_total > yields_baseline:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return
        await asyncio.sleep(min(_QWEN4_COEXIST_ENTRY_POLL_S, remaining))
    if vit_task.done():
        await vit_task


async def _probe_qwen4_coexist_window(
    ctx: _RunContext,
    *,
    pass_payloads: list[dict[str, Any]],
    vit_task: asyncio.Task[StreamMetrics],
) -> list[float]:
    lat_samples: list[float] = []
    for idx, payload in enumerate(pass_payloads):
        if vit_task.done():
            await vit_task
            break
        lat_samples.append(await _send_embeddings(ctx.client, payload, expected_count=1))
        if idx + 1 < len(pass_payloads) and _QWEN4_COEXIST_PROBE_INTERVAL_S > 0.0 and not vit_task.done():
            await asyncio.sleep(_QWEN4_COEXIST_PROBE_INTERVAL_S)
    return lat_samples


async def _run_coexist_qwen4_65k_vit_embgemma2_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(2)
    embed_model_id = _resolve_qwen4_coexist_embed_id(ctx)
    effective_passes = (
        max(ctx.passes, _QWEN4_COEXIST_MIN_PROBES) if ctx.passes >= _PPLX_DEFAULT_PASSES_THRESHOLD else ctx.passes
    )
    for _ in range(ctx.warmup):
        warmup_payload = build_embed_short_text_payload(
            embed_model_id, encoding_format="base64", nonce=ctx.next_nonce()
        )
        await _send_embeddings(ctx.client, warmup_payload, expected_count=1)

    # Pre-encode the real 4096x4096 (65,536-patch) RGB PNG and embed probes before polling.
    image_65k_uri = make_deterministic_png_data_uri(_QWEN4_65K_IMAGE_SIZE, _QWEN4_65K_IMAGE_SIZE, seed=65536)
    pass_payloads = [
        build_embed_short_text_payload(embed_model_id, encoding_format="base64", nonce=ctx.next_nonce())
        for _ in range(effective_passes)
    ]
    prom_before_text = await scrape_prometheus_text(ctx.client)
    vision_images_before = parse_prometheus_metrics(prom_before_text).get("warp_engine_vision_images_total", 0.0)
    yields_baseline = parse_pipe_b_metrics(prom_before_text).pipe_a_preempt_yields_total
    gdn_before = parse_gdn_cache_metrics(prom_before_text, model_id=ctx.model_id)

    started_event = asyncio.Event()
    vit_task = asyncio.create_task(
        _run_background_qwen4_65k_vit(
            ctx,
            image_data_uri=image_65k_uri,
            started_event=started_event,
        )
    )

    try:
        await started_event.wait()
        await asyncio.sleep(0)
        await _wait_for_qwen4_vit_gpu_entry(
            ctx,
            embed_model_id=embed_model_id,
            vit_task=vit_task,
            yields_baseline=yields_baseline,
        )
        pb_before = parse_pipe_b_metrics(await scrape_prometheus_text(ctx.client))
        with (
            VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
            HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
        ):
            lat_samples = await _probe_qwen4_coexist_window(
                ctx,
                pass_payloads=pass_payloads,
                vit_task=vit_task,
            )
            poll = poller.stop()
            ram_poll = ram_poller.stop()
        await vit_task
    except BaseException:
        vit_task.cancel()
        with contextlib.suppress(BaseException):
            await vit_task
        raise

    if not lat_samples:
        raise RuntimeError(
            "coexist_qwen4_65k_vit_embgemma2: zero /v1/embeddings probes overlapped while QwenViT was actively running"
        )

    prom_after_text = await scrape_prometheus_text(ctx.client)
    vision_images_after = parse_prometheus_metrics(prom_after_text).get("warp_engine_vision_images_total", 0.0)
    vision_images_delta = round(vision_images_after - vision_images_before)
    if vision_images_delta < 1:
        raise RuntimeError(
            "coexist_qwen4_65k_vit_embgemma2: warp_engine_vision_images_total did not increment "
            f"(before={vision_images_before:.0f}, after={vision_images_after:.0f})"
        )

    pb_after = parse_pipe_b_metrics(prom_after_text)
    gdn_after = parse_gdn_cache_metrics(prom_after_text, model_id=ctx.model_id)
    pb_delta = compute_pipe_b_metrics_delta(pb_before, pb_after)
    if pb_after.green_ctx_active == 0 and pb_delta.pipe_a_preempt_yields <= 0:
        raise RuntimeError(
            "coexist_qwen4_65k_vit_embgemma2: zero Pipeline A preemption yields observed during measured probes "
            "(QwenViT did not overlap on GPU)"
        )
    gdn_delta = compute_gdn_cache_metrics_delta(gdn_before, gdn_after)
    pinned_mib = pb_after.pinned_ram_peak_bytes / _BYTES_PER_MIB
    base_extras = build_pipe_b_case_extras(
        pb_delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
    )
    mm_extras = _merge_multimodal_telemetry_extras(
        base_extras,
        prom_before_text,
        prom_after_text,
        model_id=ctx.model_id,
        passes=1,
    )
    merged = merge_gdn_cache_extras(mm_extras, gdn_delta)
    merged["patches"] = _QWEN4_65K_PATCHES
    merged["image_size"] = _QWEN4_65K_IMAGE_SIZE
    merged["qwen4_vit_requests_completed"] = 1
    merged["qwen4_vit_overlapping_probes"] = len(lat_samples)
    merged["qwen4_vit_vision_images"] = vision_images_delta
    return [
        _make_l3_case(
            case_id="l3_coexist_qwen4_65k_vit_embgemma2_ms",
            metric="embed_coexist_qwen4_65k_vit_latency",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(lat_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            sla_limit=_QWEN4_COEXIST_P0_ULTRA_SLA_MS,
            extras=merged,
        )
    ]


def _add_dflash2_spec_aliases(extras: dict[str, int | float]) -> None:
    tau = extras.get("tokens_per_verify_step")
    if tau is not None:
        extras["spec_mean_accepted"] = tau
    accept_rate = extras.get("spec_acceptance_rate")
    if accept_rate is not None:
        extras["spec_accept_rate"] = accept_rate


def _require_dflash2_spec_activity(case_name: str, delta: Phase16CaseMetrics) -> None:
    if delta.spec_verify_steps <= 0 or delta.spec_draft_tokens <= 0:
        raise RuntimeError(
            f"{case_name}: speculative decoding was inactive "
            f"(spec_verify_steps={delta.spec_verify_steps}, spec_draft_tokens={delta.spec_draft_tokens})"
        )


def _lookup_l2_baseline_p50(l2_baseline: dict[str, Any] | None, case_ids: tuple[str, ...]) -> float | None:
    if l2_baseline is None:
        return None
    cases = l2_baseline.get("cases")
    if not isinstance(cases, list):
        return None
    by_id = {c["id"]: c for c in cases if isinstance(c, dict) and isinstance(c.get("id"), str)}
    for case_id in case_ids:
        entry = by_id.get(case_id)
        if entry is None:
            continue
        p50 = entry.get("p50")
        if isinstance(p50, (int, float)) and not isinstance(p50, bool) and math.isfinite(p50) and p50 > 0.0:
            return float(p50)
    return None


def _validate_qwen4_dflash2_tool_stream(metrics: StreamMetrics) -> None:
    if metrics.tool_calls_count < 1:
        raise RuntimeError("tools_xml_sse_dflash2: response emitted zero OpenAI SSE tool_calls deltas")
    if metrics.finish_reason != "tool_calls":
        raise RuntimeError(f"tools_xml_sse_dflash2: expected finish_reason='tool_calls', got {metrics.finish_reason!r}")
    for marker in _QWEN4_RAW_XML_LEAK_MARKERS:
        if marker in metrics.content_text:
            raise RuntimeError(f"tools_xml_sse_dflash2: raw XML marker {marker!r} leaked into SSE delta.content")


def _build_qwen4_dflash2_code_payload(ctx: _RunContext, *, max_tokens: int) -> dict[str, Any]:
    payload = _base_chat_payload(
        ctx,
        [{"role": "user", "content": make_code_corpus_prompt(nonce=ctx.next_nonce(), slot=0)}],
        max_tokens=max_tokens,
    )
    payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


async def _run_qwen4_tg_b1_dflash2_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)
    gen_tokens = _SPEC_GEN_TOKENS if ctx.max_tokens == _DEFAULT_GEN_TOKENS else ctx.max_tokens

    async def run_once() -> StreamMetrics:
        return await ctx.client.stream_chat_completion(_build_qwen4_dflash2_code_payload(ctx, max_tokens=gen_tokens))

    for _ in range(ctx.warmup):
        await run_once()

    prom_before_text = await scrape_prometheus_text(ctx.client)
    tok_s_samples: list[float] = []
    itl_samples: list[float] = []
    prompt_tokens_observed = 128
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            metrics = await run_once()
            tok_s_samples.append(compute_batch_decode_tok_s([metrics]))
            if metrics.prompt_tokens > 0:
                prompt_tokens_observed = metrics.prompt_tokens
            itl_samples.extend(metrics.itl_ms_list)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    prom_after_text, pinned_mib, extras, p16_delta = await _collect_qwen4_case_extras(
        ctx, prom_before_text, poll, ram_poll
    )
    _require_dflash2_spec_activity("tg_b1_dflash2", p16_delta)
    _add_dflash2_spec_aliases(extras)
    tok_s_stats = compute_stats(tok_s_samples)
    ctx.qwen4_tg_b1_dflash2_tok_s_p50 = tok_s_stats.p50
    mbu_tok_s = (
        tok_s_stats.p50 / p16_delta.tokens_per_verify_step
        if p16_delta.tokens_per_verify_step is not None and p16_delta.tokens_per_verify_step > 1.0
        else tok_s_stats.p50
    )
    mbu_pct = _resolve_case_mbu(
        ctx,
        _MbuQuery(
            l2_case_id="l2_tg256_b1_code_dflash2_tok_s",
            tok_s_p50=mbu_tok_s,
            batch_size=1,
            prompt_tokens=prompt_tokens_observed,
            gen_tokens=gen_tokens,
        ),
        prom_after_text,
    )
    if itl_samples:
        itl_stats = compute_stats(itl_samples)
        extras["itl_p50_ms"] = itl_stats.p50
        extras["itl_p95_ms"] = itl_stats.p95
    l2_off_p50 = _lookup_l2_baseline_p50(ctx.l2_baseline, _QWEN4_L2_OFF_BASELINE_IDS)
    if l2_off_p50 is not None:
        extras["speedup_vs_l2_off"] = tok_s_stats.p50 / l2_off_p50
    return [
        _make_l3_case(
            case_id="l3_qwen4_tg_b1_dflash2_tok_s",
            metric="decode_throughput",
            unit=_UNIT_TOK_S,
            direction="higher_is_better",
            stats=tok_s_stats,
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            mbu_pct=mbu_pct,
            extras=extras,
        )
    ]


async def _run_qwen4_tools_xml_sse_dflash2_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(1)

    def make_tool_payload() -> dict[str, Any]:
        payload = _build_llg_payload(ctx, "tg128_b1_llg_tools", ctx.next_nonce())
        payload["max_tokens"] = max(ctx.max_tokens, _SPEC_GEN_TOKENS)
        payload["parallel_tool_calls"] = False
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    for _ in range(ctx.warmup):
        await ctx.client.stream_chat_completion(make_tool_payload())

    prom_before_text = await scrape_prometheus_text(ctx.client)
    e2e_samples: list[float] = []
    ttft_samples: list[float] = []
    tok_s_samples: list[float] = []
    tool_calls_total = 0
    with (
        VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
        HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
    ):
        for _ in range(ctx.passes):
            metrics = await ctx.client.stream_chat_completion(make_tool_payload())
            _validate_qwen4_dflash2_tool_stream(metrics)
            e2e_samples.append(metrics.e2e_ms)
            ttft_samples.append(metrics.ttft_ms)
            tok_s_samples.append(compute_batch_decode_tok_s([metrics]))
            tool_calls_total += metrics.tool_calls_count
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    _, pinned_mib, extras, p16_delta = await _collect_qwen4_case_extras(ctx, prom_before_text, poll, ram_poll)
    _require_dflash2_spec_activity("tools_xml_sse_dflash2", p16_delta)
    _add_dflash2_spec_aliases(extras)
    extras["ttft_p50_ms"] = compute_stats(ttft_samples).p50
    extras["decode_tok_s_p50"] = compute_stats(tok_s_samples).p50
    extras["tool_calls_count"] = tool_calls_total
    return [
        _make_l3_case(
            case_id="l3_qwen4_tools_xml_sse_dflash2_ms",
            metric="tools_xml_sse_dflash2_latency",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(e2e_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            extras=extras,
        )
    ]


async def _measure_qwen4_dflash2_idle_tok_s(ctx: _RunContext, *, gen_tokens: int) -> float:
    if ctx.qwen4_tg_b1_dflash2_tok_s_p50 is not None and ctx.qwen4_tg_b1_dflash2_tok_s_p50 > 0.0:
        return ctx.qwen4_tg_b1_dflash2_tok_s_p50
    idle_passes = max(1, min(ctx.passes, _QWEN4_DFLASH2_IDLE_MAX_PASSES))
    rates: list[float] = []
    for _ in range(idle_passes):
        metrics = await ctx.client.stream_chat_completion(_build_qwen4_dflash2_code_payload(ctx, max_tokens=gen_tokens))
        rates.append(compute_batch_decode_tok_s([metrics]))
    return compute_stats(rates).p50


async def _run_background_qwen4_dflash2_saturation(
    ctx: _RunContext,
    *,
    gen_tokens: int,
    first_token_event: asyncio.Event,
    stop_event: asyncio.Event,
) -> list[StreamMetrics]:
    completed: list[StreamMetrics] = []
    while not stop_event.is_set():
        payload = _build_qwen4_dflash2_code_payload(ctx, max_tokens=gen_tokens)
        metrics = await ctx.client.stream_chat_completion(
            payload,
            first_token_event=first_token_event if not first_token_event.is_set() else None,
        )
        completed.append(metrics)
        if not first_token_event.is_set():
            first_token_event.set()
        await asyncio.sleep(0)
    return completed


async def _send_coexist_dflash2_probe(client: KeepAliveHttpClient, payload: dict[str, Any]) -> float:
    elapsed_ms, status_code, body = await client.post_json("/v1/embeddings", payload)
    if status_code == _HTTP_SERVICE_UNAVAILABLE:
        raise RuntimeError("coexist_dflash2_embgemma2: received HTTP 503 on /v1/embeddings")
    if status_code != _HTTP_OK:
        detail = body if isinstance(body, str) else json.dumps(body)
        raise HttpStatusError(status_code, detail)
    if not isinstance(body, dict) or not isinstance(body.get("data"), list) or len(body["data"]) != 1:
        raise ValueError("/v1/embeddings response must contain exactly 1 embedding item")
    return elapsed_ms


async def _run_coexist_dflash2_embgemma2_case(ctx: _RunContext) -> list[dict[str, Any]]:
    await ctx.client.prewarm(2)
    embed_model_id = _resolve_qwen4_coexist_embed_id(ctx)
    gen_tokens = _SPEC_GEN_TOKENS if ctx.max_tokens == _DEFAULT_GEN_TOKENS else ctx.max_tokens
    effective_passes = (
        max(ctx.passes, _QWEN4_DFLASH2_COEXIST_MIN_PROBES)
        if ctx.passes >= _PPLX_DEFAULT_PASSES_THRESHOLD
        else ctx.passes
    )
    for _ in range(ctx.warmup):
        warmup_payload = build_embed_short_text_payload(
            embed_model_id, encoding_format="base64", nonce=ctx.next_nonce()
        )
        await _send_embeddings(ctx.client, warmup_payload, expected_count=1)
    if ctx.warmup > 0:
        # Warm Pipeline A's VA_MoE hot-expert set after any preceding vision/65K case so
        # decode retention isn't measured on cold post-vision experts against warmed tg_b1_dflash2.
        await ctx.client.stream_chat_completion(_build_qwen4_dflash2_code_payload(ctx, max_tokens=gen_tokens))

    idle_tok_s = await _measure_qwen4_dflash2_idle_tok_s(ctx, gen_tokens=gen_tokens)
    pass_payloads = [
        build_embed_short_text_payload(embed_model_id, encoding_format="base64", nonce=ctx.next_nonce())
        for _ in range(effective_passes)
    ]
    prom_before_text = await scrape_prometheus_text(ctx.client)
    pb_before = parse_pipe_b_metrics(prom_before_text)

    first_token_event = asyncio.Event()
    stop_event = asyncio.Event()
    chat_task = asyncio.create_task(
        _run_background_qwen4_dflash2_saturation(
            ctx,
            gen_tokens=gen_tokens,
            first_token_event=first_token_event,
            stop_event=stop_event,
        )
    )

    lat_samples: list[float] = []
    try:
        await _await_first_token_or_worker_failure(chat_task, first_token_event)
        with (
            VramPeakPoller(ctx.monitor, pid=ctx.server_pid) as poller,
            HostRamPeakPoller(pid=ctx.server_pid) as ram_poller,
        ):
            for payload in pass_payloads:
                if chat_task.done():
                    await chat_task
                lat_samples.append(await _send_coexist_dflash2_probe(ctx.client, payload))
            poll = poller.stop()
            ram_poll = ram_poller.stop()
        stop_event.set()
        chat_metrics = await chat_task
    except BaseException:
        stop_event.set()
        chat_task.cancel()
        with contextlib.suppress(BaseException):
            await chat_task
        raise

    prom_after_text, pinned_mib, qwen_extras, p16_delta = await _collect_qwen4_case_extras(
        ctx, prom_before_text, poll, ram_poll
    )
    _require_dflash2_spec_activity("coexist_dflash2_embgemma2", p16_delta)
    _add_dflash2_spec_aliases(qwen_extras)
    pb_after = parse_pipe_b_metrics(prom_after_text)
    pb_delta = compute_pipe_b_metrics_delta(pb_before, pb_after)
    if pb_after.green_ctx_active <= 0 and pb_delta.pipe_a_preempt_yields <= 0:
        raise RuntimeError(
            "coexist_dflash2_embgemma2: zero Pipeline A preemption yields observed during measured probes "
            "(Pipeline A DFlash 2 did not overlap on GPU)"
        )
    pipe_a_decode_tok_s = compute_saturation_decode_tok_s([chat_metrics])
    pipe_b_extras = build_pipe_b_case_extras(
        pb_delta,
        vram_peak_mib=poll.vram_peak_mib,
        rss_peak_mib=ram_poll.rss_peak_mib,
        vm_lck_peak_mib=ram_poll.vm_lck_peak_mib,
        pipe_a_decode_tok_s=pipe_a_decode_tok_s,
    )
    merged: dict[str, int | float] = {**qwen_extras, **pipe_b_extras, "http_503_count": 0}
    if idle_tok_s > 0.0:
        merged["pipe_a_idle_decode_tok_s"] = idle_tok_s
        merged["decode_retention_pct"] = (pipe_a_decode_tok_s / idle_tok_s) * 100.0
    return [
        _make_l3_case(
            case_id="l3_coexist_dflash2_embgemma2_ms",
            metric="embed_coexist_dflash2_latency",
            unit="ms",
            direction="lower_is_better",
            stats=compute_stats(lat_samples),
            poll=poll,
            nvml_available=ctx.monitor.available,
            pinned_ram_peak_mib=pinned_mib,
            rss_peak_mib=ram_poll.rss_peak_mib,
            sla_limit=_QWEN4_DFLASH2_COEXIST_P0_ULTRA_SLA_MS,
            extras=merged,
        )
    ]


async def _execute_qwen4_l3_cases(ctx: _RunContext, case_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    handlers: dict[str, Callable[[_RunContext], Awaitable[list[dict[str, Any]]]]] = {
        "ttft": _run_qwen4_ttft_case,
        "tg_b1": _run_qwen4_tg_b1_case,
        "tg_b1_dflash2": _run_qwen4_tg_b1_dflash2_case,
        "prefix_cached": _run_qwen4_prefix_cached_case,
        "tools_xml_sse": _run_qwen4_tools_xml_sse_case,
        "tools_xml_sse_dflash2": _run_qwen4_tools_xml_sse_dflash2_case,
        "vision_4096": _run_qwen4_vision_4096_case,
        L3_QWEN4_COEXIST_65K_CASE: _run_coexist_qwen4_65k_vit_embgemma2_case,
        L3_QWEN4_COEXIST_DFLASH2_CASE: _run_coexist_dflash2_embgemma2_case,
    }
    cases_out: list[dict[str, Any]] = []
    for case_key in case_keys:
        if case_key in handlers:
            cases_out.extend(await handlers[case_key](ctx))
    return cases_out


async def _execute_l3_cases(ctx: _RunContext, case_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if ctx.model_id == PPLX_DECIDER_MODEL_ID:
        return await _execute_pplx_l3_cases(ctx, case_keys)
    if is_embedding_gemma2_model(ctx.model_id):
        return await _execute_embgemma2_l3_cases(ctx, case_keys)
    if ctx.model_id == QWEN4_35B_MODEL_ID:
        return await _execute_qwen4_l3_cases(ctx, case_keys)
    cases_out: list[dict[str, Any]] = []
    for case_key in case_keys:
        if case_key in _CHAT_PREFILL_CASES:
            cases_out.extend(await _run_prefill_case(ctx, _CHAT_PREFILL_CASES[case_key]))
        elif case_key in _CHAT_DECODE_CASES:
            cases_out.extend(await _run_decode_case(ctx, _CHAT_DECODE_CASES[case_key]))
        elif case_key in _CHAT_LLG_CASES:
            cases_out.extend(await _run_llg_case(ctx, case_key))
        elif case_key in _CHAT_MULTIMODAL_CASES:
            cases_out.extend(await _run_multimodal_case(ctx, _CHAT_MULTIMODAL_CASES[case_key]))
    return cases_out


_WARP_VISION_MODE_DISABLED = 3


async def _server_supports_vision(client: KeepAliveHttpClient, model_id: str) -> bool:
    prom_text = await scrape_prometheus_text(client)
    if not prom_text:
        return True
    has_vision = parse_prometheus_model_metric(prom_text, "warp_model_has_vision", model_id)
    if has_vision is not None and has_vision <= 0.0:
        return False
    vis_mode = parse_prometheus_model_metric(prom_text, "warp_model_vision_mode", model_id)
    return vis_mode is None or round(vis_mode) != _WARP_VISION_MODE_DISABLED


async def _server_supports_multimodal(client: KeepAliveHttpClient, model_id: str) -> bool:
    prom_text = await scrape_prometheus_text(client)
    if not prom_text:
        return False
    has_vision = parse_prometheus_model_metric(prom_text, "warp_model_has_vision", model_id)
    has_audio = parse_prometheus_model_metric(prom_text, "warp_model_has_audio", model_id)
    if has_vision is None or has_vision <= 0.0 or has_audio is None or has_audio <= 0.0:
        return False
    vis_mode = parse_prometheus_model_metric(prom_text, "warp_model_vision_mode", model_id)
    return vis_mode is None or round(vis_mode) != _WARP_VISION_MODE_DISABLED


def _server_args_disable_dflash2(server_args: tuple[str, ...]) -> bool:
    for idx, arg in enumerate(server_args):
        if arg in ("--speculative=disabled", "--speculative=suffix_only"):
            return True
        if (
            arg == "--speculative"
            and idx + 1 < len(server_args)
            and server_args[idx + 1] in ("disabled", "suffix_only")
        ):
            return True
    return False


def _resolve_include_dflash2(config: ServeBenchConfig, resolved_model: str) -> bool:
    if resolved_model != QWEN4_35B_MODEL_ID:
        return False
    if config.speculative in ("disabled", "suffix_only") or _server_args_disable_dflash2(config.server_args):
        return False
    if config.include_dflash2 is not None:
        return config.include_dflash2
    if config.speculative == "enabled":
        return True
    if config.model_path is not None and config.model_path.is_file():
        return has_warp_section(config.model_path, "drafter/dflash2")
    return False


def _assemble_l3_document(meta: dict[str, Any], cases_out: list[dict[str, Any]]) -> dict[str, Any]:
    combined_reasons = 0
    for case in cases_out:
        telemetry = case.get("telemetry")
        if isinstance(telemetry, dict):
            combined_reasons |= int(telemetry.get("clocks_event_reasons", 0))
    return {
        "schema_version": 1,
        "git_sha": meta["git_sha"],
        "build_type": meta["build_type"],
        "cuda_version": meta["cuda_version"],
        "driver_version": meta["driver_version"],
        "gpu_name": meta["gpu_name"],
        "gpu_slug": meta["gpu_slug"],
        "sm_count": meta["sm_count"],
        "vram_usable_mib": meta["vram_usable_mib"],
        "cpu_model": meta["cpu_model"],
        "cpu_isa": meta["cpu_isa"],
        "prober_roofline": meta["prober_roofline"],
        "throttled": is_throttled(combined_reasons),
        "clocks_event_reasons": combined_reasons,
        "model_id": meta["model_id"],
        "model_sha256": meta["model_sha256"],
        "cases": cases_out,
    }


def _spawn_warp_server(
    config: ServeBenchConfig,
    stack: contextlib.ExitStack,
) -> tuple[subprocess.Popen[bytes], str, IO[bytes]]:
    stderr_file = stack.enter_context(tempfile.TemporaryFile())  # noqa: SIM115
    proc, url = _launch_warp_server(config, stderr_file=stderr_file)
    return proc, url, stderr_file


def _open_l3_monitor(config: ServeBenchConfig, meta: dict[str, Any]) -> NvmlMonitor:
    if config.no_nvml:
        return NvmlMonitor.try_open(library_path="__disabled__")
    return NvmlMonitor.try_open(device_index=config.device_index, pci_bus_id=meta.get("pci_bus_id"))


def _read_extra_model_id(extra_path: Path) -> str | None:
    if not extra_path.is_file():
        return None
    try:
        return read_warp_model_id(extra_path)
    except (OSError, ValueError):
        return None


def _append_unique_coexist_id(found: list[str], candidate: str | None, primary_model_id: str) -> None:
    if candidate and candidate != primary_model_id and candidate not in found:
        found.append(candidate)


async def _detect_coexist_models(
    client: KeepAliveHttpClient,
    config: ServeBenchConfig,
    primary_model_id: str,
) -> tuple[str, ...]:
    found: list[str] = []
    _append_unique_coexist_id(found, config.coexist_model_id, primary_model_id)
    for extra_path in config.extra_model_paths:
        _append_unique_coexist_id(found, _read_extra_model_id(extra_path), primary_model_id)
    if not found and (config.extra_model_paths or config.coexist_model_id):
        for mid in await _detect_model_ids_from_server(client):
            _append_unique_coexist_id(found, mid, primary_model_id)
    return tuple(found)


async def _detect_primary_model_id(
    client: KeepAliveHttpClient,
    config: ServeBenchConfig,
    meta_model_id: str | None,
) -> str:
    if meta_model_id and not is_embedding_gemma2_model(meta_model_id):
        return meta_model_id
    ids = await _detect_model_ids_from_server(client)
    embed_match = next((mid for mid in ids if is_embedding_gemma2_model(mid)), None)
    if meta_model_id:
        return meta_model_id if meta_model_id in ids else (embed_match or meta_model_id)
    if config.cases and all(case in L3_EMBGEMMA2_ALL_CASES for case in config.cases) and embed_match is not None:
        return embed_match
    return ids[0] if ids else DEFAULT_L2_MODEL_ID


async def _resolve_effective_l3_cases(
    client: KeepAliveHttpClient,
    config: ServeBenchConfig,
    resolved_model: str,
    coexist_models: tuple[str, ...],
) -> tuple[str, ...]:
    has_extra = bool(config.extra_model_paths) or bool(config.coexist_model_id)
    if config.cases is not None:
        return parse_l3_case_filter(
            ",".join(config.cases),
            model_id=resolved_model,
            has_extra_models=has_extra,
            speculative=config.speculative,
        )

    if config.include_vision is not None:
        include_vision = config.include_vision
    elif resolved_model in (GEMMA4_26B_MODEL_ID, QWEN4_35B_MODEL_ID):
        include_vision = await _server_supports_vision(client, resolved_model)
    elif resolved_model == DEFAULT_L2_MODEL_ID:
        include_vision = await _server_supports_multimodal(client, resolved_model)
    else:
        include_vision = False

    include_dflash2 = _resolve_include_dflash2(config, resolved_model)
    return default_l3_cases(
        resolved_model,
        has_extra_models=has_extra,
        coexist_models=coexist_models,
        speculative=config.speculative,
        include_vision=include_vision,
        include_dflash2=include_dflash2,
    )


async def run_l3_bench_async(
    config: ServeBenchConfig,
    *,
    monitor: NvmlMonitor | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Execute the L3 benchmark suite against an already-running or auto-launched server."""
    _validate_serve_config(config)
    l2_baseline = load_json(config.l2_baseline_path) if config.l2_baseline_path is not None else None
    meta = resolve_run_metadata(config, l2_baseline)
    if config.cases is not None and meta["model_id"] is not None:
        parse_l3_case_filter(
            ",".join(config.cases),
            model_id=meta["model_id"],
            has_extra_models=bool(config.extra_model_paths) or bool(config.coexist_model_id),
            speculative=config.speculative,
        )

    owned_monitor = monitor is None
    if monitor is None:
        monitor = _open_l3_monitor(config, meta)

    with contextlib.ExitStack() as stack:
        proc: subprocess.Popen[bytes] | None = None
        try:
            if config.warp_bin is not None:
                launched_proc, base_url, stderr_file = await asyncio.to_thread(_spawn_warp_server, config, stack)
                proc = launched_proc
                server_pid: int | None = launched_proc.pid
                await wait_for_health(
                    base_url,
                    api_key=config.api_key,
                    proc=proc,
                    stderr_file=stderr_file,
                    timeout_s=config.startup_timeout_s,
                )
            elif config.url is not None:
                base_url = config.url
                server_pid = config.server_pid
            else:
                raise ValueError("specify either --url or --warp-bin + --model-path")

            async with KeepAliveHttpClient(base_url, api_key=config.api_key, timeout_s=config.timeout_s) as client:
                resolved_model = await _detect_primary_model_id(client, config, meta["model_id"])
                meta["model_id"] = resolved_model
                coexist_models = await _detect_coexist_models(client, config, resolved_model)
                effective_cases = await _resolve_effective_l3_cases(client, config, resolved_model, coexist_models)
                coexist_chat_model = DEFAULT_L2_MODEL_ID
                if L3_PPLX_COEXIST_CASE in effective_cases:
                    coexist_chat_model = config.coexist_model_id or await _resolve_coexist_chat_model_id(
                        client,
                        config.extra_model_paths,
                        resolved_model,
                    )
                coexist_classify_model = _resolve_coexist_classify_model_id(config, effective_cases, coexist_models)
                ctx = _RunContext(
                    client=client,
                    monitor=monitor,
                    model_id=resolved_model,
                    server_pid=server_pid,
                    warmup=config.warmup,
                    passes=config.passes,
                    max_tokens=config.max_tokens,
                    gddr7_bw_gbs=_extract_gddr7_bw(meta),
                    active_weight_bytes=config.active_weight_bytes,
                    l2_baseline=l2_baseline,
                    tier=meta.get("tier"),
                    vram_usable_mib=float(meta["vram_usable_mib"]),
                    sm_count=int(meta["sm_count"]),
                    coexist_chat_model_id=coexist_chat_model,
                    coexist_classify_model_id=coexist_classify_model,
                    coexist_model_override=config.coexist_model_id,
                    coexist_models=coexist_models,
                )
                cases_out = await _execute_l3_cases(ctx, effective_cases)

            return _assemble_l3_document(meta, cases_out), l2_baseline
        finally:
            if proc is not None:
                terminate_process(proc)
            if owned_monitor:
                monitor.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Warp OpenAI /v1/chat/completions SSE serving (L3).")
    parser.add_argument("--url", type=str, default=None, help="Base URL of an already-running server.")
    parser.add_argument("--warp-bin", type=Path, default=None, help="Path to warp binary to auto-launch 'warp serve'.")
    parser.add_argument(
        "--model-path",
        "--warp-file",
        dest="model_path",
        type=Path,
        default=None,
        help="Path to primary .warp model file or directory.",
    )
    parser.add_argument(
        "--extra-model-path",
        "--coexist-file",
        dest="extra_model_path",
        action="append",
        type=Path,
        default=[],
        help="Additional model path passed via repeatable --model to 'warp serve' for multi-model coexistence.",
    )
    parser.add_argument(
        "--coexist-model",
        type=str,
        default=None,
        help="Explicit co-loaded model ID for coexistence or hybrid rerank cases.",
    )
    parser.add_argument("--bind", type=str, default="127.0.0.1", help="Bind address when launching --warp-bin.")
    parser.add_argument("--port", type=int, default=8080, help="Port when launching --warp-bin.")
    parser.add_argument("--api-key", type=str, default=None, help="Optional Bearer API key.")
    parser.add_argument("--server-pid", type=int, default=None, help="Optional PID of external server for RSS/VRAM.")
    parser.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="Extra flag passed verbatim to 'warp serve' (repeatable).",
    )
    parser.add_argument(
        "--speculative",
        type=str,
        choices=SPECULATIVE_MODES,
        default=None,
        help="Speculative mode forwarded to 'warp serve' (auto, enabled, suffix_only, disabled).",
    )
    parser.add_argument(
        "--kv-codec",
        type=str,
        choices=KV_CODEC_MODES,
        default=None,
        help="KV cache codec forwarded to 'warp serve' (auto, bf16, int8, nvfp4_fwht256).",
    )
    parser.add_argument(
        "--ple-placement",
        type=str,
        choices=PLE_PLACEMENT_MODES,
        default=None,
        help="PLE Engram placement forwarded to 'warp serve' (auto, nvme_iouring, host_ram).",
    )
    parser.add_argument(
        "--moe-vram-budget",
        type=str,
        default=None,
        help="MoE VRAM budget forwarded to 'warp serve' (bytes or KiB/MiB/GiB, e.g. 8GiB).",
    )
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="Seconds to wait for /health.")
    parser.add_argument("--model", type=str, default=None, help="Model ID sent in OpenAI/classify/embed requests.")
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        help=(
            f"Comma-separated subset of cases (gemma4:12b: {', '.join(L3_GEMMA4_12B_ALL_CASES)}; "
            f"gemma4:26b: {', '.join(L3_GEMMA4_26B_VALID_CASES)}; "
            f"pplx-decider:4b: {', '.join(L3_PPLX_ALL_CASES)}; "
            f"qwen4:35b-a3b: {', '.join(L3_QWEN4_ALL_CASES)}; "
            f"embeddinggemma-2:latest: {', '.join(L3_EMBGEMMA2_ALL_CASES)})."
        ),
    )
    parser.add_argument(
        "--include-vision",
        action="store_true",
        default=None,
        help=(
            "Explicitly include multimodal cases (enabled automatically on multimodal "
            "gemma4:26b-a4b-it-qat and gemma4:12b-it-qat)."
        ),
    )
    parser.add_argument(
        "--include-dflash2",
        action="store_true",
        default=None,
        help=(
            "Explicitly include Qwen4 DFlash 2 speculative cases "
            "(tg_b1_dflash2, tools_xml_sse_dflash2, and coexist_dflash2_embgemma2 when co-loaded)."
        ),
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup passes per case (default: 1).")
    parser.add_argument("--passes", type=int, default=5, help="Measured passes per case (default: 5).")
    parser.add_argument("--max-tokens", type=int, default=128, help="Decode max_tokens override (default: 128).")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds.")
    parser.add_argument(
        "--build",
        type=Path,
        default=REPO_ROOT / "build",
        help="CMake build dir containing warp-probe.",
    )
    parser.add_argument("--probe-bin", type=Path, default=None, help="Explicit path to warp-probe binary.")
    parser.add_argument("--no-probe", action="store_true", help="Skip invoking warp-probe.")
    parser.add_argument("--no-nvml", action="store_true", help="Disable NVML polling.")
    parser.add_argument("--device", type=int, default=0, help="GPU device index for NVML (default: 0).")
    parser.add_argument("--build-type", type=str, default="Release", help="build_type metadata value.")
    parser.add_argument("--active-weight-bytes", type=int, default=None, help="Override active weight bytes for MBU%%.")
    parser.add_argument(
        "--l2-baseline",
        type=Path,
        default=None,
        help="L2 baseline JSON for roofline & overhead check.",
    )
    parser.add_argument(
        "--strict-overhead",
        action="store_true",
        help="Exit 1 if L3 vs L2 overhead exceeds <2.0%% decode or <1.5 ms TTFT (or throttled).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write bench_result.v1.json to path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        selected_cases = _split_raw_cases(args.cases) if args.cases is not None else None
        config = ServeBenchConfig(
            url=args.url,
            warp_bin=args.warp_bin,
            model_path=args.model_path,
            extra_model_paths=tuple(args.extra_model_path),
            coexist_model_id=args.coexist_model,
            bind=args.bind,
            port=args.port,
            api_key=args.api_key,
            server_pid=args.server_pid,
            server_args=tuple(args.server_arg),
            speculative=args.speculative,
            kv_codec=args.kv_codec,
            ple_placement=args.ple_placement,
            moe_vram_budget=args.moe_vram_budget,
            startup_timeout_s=args.startup_timeout,
            model_id=args.model,
            cases=selected_cases,
            include_vision=args.include_vision,
            include_dflash2=args.include_dflash2,
            warmup=args.warmup,
            passes=args.passes,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
            build_dir=args.build,
            probe_bin=args.probe_bin,
            no_probe=args.no_probe,
            no_nvml=args.no_nvml,
            device_index=args.device,
            build_type=args.build_type,
            active_weight_bytes=args.active_weight_bytes,
            l2_baseline_path=args.l2_baseline,
            strict_overhead=args.strict_overhead,
            output_path=args.output,
        )
        result_doc, l2_baseline = asyncio.run(run_l3_bench_async(config))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    serialized = format_bench_result_json(result_doc)
    if config.output_path is not None:
        config.output_path.parent.mkdir(parents=True, exist_ok=True)
        config.output_path.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")

    if l2_baseline is not None:
        summary_md, violations = render_l3_vs_l2_overhead(l2_baseline, result_doc)
        print(summary_md)
        if config.strict_overhead and (violations or result_doc["throttled"]):
            return 1
    elif config.strict_overhead and result_doc["throttled"]:
        print("error: benchmark run was throttled (throttled=true)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
