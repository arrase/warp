#!/usr/bin/env python3
"""Multi-scenario config-driven OpenAI HTTP/SSE competitive benchmark comparator (`compete_v1`).

Supports reproducible head-to-head comparisons across `warp`, `basalt`, and generic OpenAI HTTP/SSE
serving engines for:

- **Scenario 1 (`--scenario 1`, `--scenario 1 --include-speculative`, `--scenario 1_mtp`):**
  Dense `gemma4:12b-it-qat` (`B = 1, 4`), prefill `512 / 4096 / 32768`, decode `256` tokens on
  standard and realistic prose/code corpora (MTP OFF and MTP + `SuffixDrafter` ON).
- **Scenario 2 (`--scenario 2`):**
  MoE `gemma4:26b-a4b-it-qat` (`scenario_2_moe_26b`) and `qwen4:35b-a3b` (`scenario_2_moe_qwen4_35b`,
  DFlash 2 OFF vs ON against `basalt`), prefill `4096 / 32768`, decode `B = 1, 2` on realistic prose
  & code corpora (`tg256_b1_prose`, `tg256_b1_code`, `tg256_b2_prose`, `tg256_b2_code`), reporting
  `tok/s`, `TTFT`, `ITL p50/p95`, `MBU%`, peak VRAM + Host RAM (`rss_peak_mib`), speculative `tau`,
  `drafter_ms_per_step`, `moe_gpu_pct` / `moe_cpu_pct`, and matched quality gate metadata.
- **Scenario 3 (`--scenario 3`):**
  Long Context (`32K` / `128K`) & Prefix Cache (`scenario_3_long_context_prefix_cache`) for
  `qwen4:35b-a3b` (and `gemma4:12b-it-qat`), measuring cold vs. warm Prefix Cache hit `TTFT`,
  cache speedup, deep-context decode `ITL p50/p95` and `tok/s`, peak VRAM + Host RAM, and KV cache
  footprint with graceful refusal handling on constrained VRAM.
- **Scenario 5 (`--scenario 5`):**
  E2E Multimodal Image + Audio across chat (`mm_chat_vision_single`, `mm_chat_audio_30s`) and
  trimodal embeddings (`mm_embed_trimodal`), gracefully recording `"status": "unsupported"` for
  modalities not supported by a given engine.
- **Scenario 6 (`--scenario 6`):**
  Multi-Model Coexistence & `P0-Ultra` / `P0-System1` under continuous background Pipeline A
  `/v1/chat/completions` saturation (`B=1..2`), measuring `coexist_p0_ultra_embed`,
  `coexist_p0_system1_classify`, `coexist_rerank_hybrid`, HTTP `503` counts, and decode retention%.

Note on **`basalt v0.8.0`** speculative serving:
`basalt serve` requires explicit `--spec N` where `N = K_draft + 1` (for example
`--spec 6 --suffix-draft 3` or `--spec 6 --suffix-draft 0`) to enable its Gemma 4 QAT assistant
drafter; omitting `--spec` silently leaves speculative decoding disabled.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from warp_bench.bench_diff import load_json
from warp_bench.bench_serve import (
    GEMMA4_12B_ACTIVE_WEIGHT_BYTES,
    GEMMA4_26B_ACTIVE_WEIGHT_BYTES,
    GEMMA4_26B_GLOBAL_KV_BYTES_PER_TOKEN,
    GEMMA4_26B_SWA_KV_BYTES_PER_TOKEN,
    GEMMA4_SWA_WINDOW,
    QWEN4_35B_ACTIVE_WEIGHT_BYTES,
    QWEN4_35B_QSA_INDEXER_BUDGET,
    QWEN4_35B_QSA_INDEXER_K_BYTES_PER_TOKEN,
    QWEN4_35B_QSA_KV_BYTES_PER_TOKEN,
    Phase16CaseMetrics,
    Phase16MetricsSnapshot,
    PipeBCaseMetrics,
    PipeBMetricsSnapshot,
    build_classify_short_noul_payload,
    build_embed_short_text_payload,
    build_embed_trimodal_payload,
    build_rerank_payload,
    calibrate_cold_word_budget,
    collect_batch_decode_itl_ms,
    compute_batch_decode_tok_s,
    compute_decode_mbu_pct,
    compute_phase16_metrics_delta,
    compute_pipe_b_metrics_delta,
    compute_saturation_decode_tok_s,
    compute_stats,
    make_code_corpus_prompt,
    make_cold_prompt,
    make_decode_prompt,
    make_deterministic_png_data_uri,
    make_deterministic_wav_base64,
    make_prose_corpus_prompt,
    parse_phase16_metrics,
    parse_pipe_b_metrics,
    parse_prometheus_metrics,
    parse_prometheus_model_metric,
    run_warp_probe,
    terminate_process,
    wait_for_health,
)
from warp_bench.bench_suite import DEFAULT_L2_MODEL_ID, REPO_ROOT
from warp_bench.nvml_helper import (
    HostRamPeakPoller,
    NvmlMonitor,
    VramPeakPoller,
    is_throttled,
    wait_for_clean_vram,
)
from warp_bench.sse_client import HttpStatusError, KeepAliveHttpClient, StreamMetrics

DEFAULT_PREFILL_LENS = (512, 4096, 32768)
DEFAULT_DECODE_TOKENS = 256
DEFAULT_BATCHES = (1, 4)
SCENARIO_2_PREFILL_LENS = (4096, 32768)
SCENARIO_2_BATCHES = (1, 2)
SCENARIO_3_PREFILL_LENS = (32768, 131072)
SCENARIO_3_DECODE_TOKENS = 64
VALID_CORPORA = ("default", "prose", "code")

_GEMMA4_12B_SWA_KV_BYTES_PER_TOKEN = 327_680
_GEMMA4_12B_GLOBAL_KV_BYTES_PER_TOKEN = 8_192
_BYTES_PER_MIB = 1024.0 * 1024.0
_KIB = 1024
_HTTP_OK = 200
_HTTP_BAD_REQUEST = 400
_HTTP_PAYLOAD_TOO_LARGE = 413
_HTTP_UNPROCESSABLE = 422
_HTTP_INTERNAL_SERVER_ERROR = 500
_HTTP_SERVICE_UNAVAILABLE = 503
_SCENARIO_3_REFUSAL_STATUSES = frozenset(
    {_HTTP_BAD_REQUEST, _HTTP_PAYLOAD_TOO_LARGE, _HTTP_UNPROCESSABLE, _HTTP_SERVICE_UNAVAILABLE}
)
_SCENARIO_3_CAPACITY_HINTS = ("capacity", "memory", "vram", "oom", "kv cache", "insufficient")
_SCENARIO_3_WARM_SUFFIX_WORDS = 24
_SCENARIO_3_WARM_WORDS = (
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
)
_MIN_DIVISOR = 1e-12
_PARITY_EXCERPT_CHARS = 120
_PARITY_PROMPT = (
    "Explain in clear, concise technical prose how virtual memory paging maps virtual addresses "
    "to physical pages using page tables and a TLB."
)
_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_MIN_ENGINES_FOR_RATIO = 2
_SCENARIO_5_DECODE_TOKENS = 32
_SCENARIO_5_IMAGE_SIZE = 768
_SCENARIO_5_AUDIO_DURATION_S = 30.0
_SCENARIO_5_AUDIO_SAMPLE_RATE = 48_000
_SCENARIO_6_MIN_SHORT_PASSES = 15
_EMBEDDINGS_PATH = "/v1/embeddings"
_COL_VRAM_MIB = "VRAM (MiB)"
_COL_RAM_MIB = "RAM (MiB)"
_SCENARIO_6_DEFAULT_PASSES_THRESHOLD = 5
_SCENARIO_6_IDLE_MAX_PASSES = 3
_SCENARIO_6_RERANK_DIM = 256
_SCENARIO_6_RERANK_TOP_N = 3
_SCENARIO_2_QWEN4_ID = "scenario_2_moe_qwen4_35b"
_SCENARIO_3_ID = "scenario_3_long_context_prefix_cache"
_SCENARIO_5_ID = "scenario_5_multimodal_e2e"
_SCENARIO_6_ID = "scenario_6_coexistence_p0_ultra"


@dataclass(frozen=True)
class ModelFootprintSpec:
    family: str
    active_weight_bytes_per_token: int
    swa_kv_bytes_per_token: int
    swa_window: int
    global_kv_bytes_per_token: int
    indexer_k_bytes_per_token: int = 0
    indexer_k_window: int = 0

    def kv_bytes_per_seq(self, avg_ctx: int) -> int:
        if self.indexer_k_window > 0:
            selected_tokens = min(avg_ctx, self.indexer_k_window)
            return selected_tokens * self.global_kv_bytes_per_token + avg_ctx * self.indexer_k_bytes_per_token
        swa_tokens = min(avg_ctx, self.swa_window) if self.swa_window > 0 else 0
        return swa_tokens * self.swa_kv_bytes_per_token + avg_ctx * self.global_kv_bytes_per_token

    def kv_storage_bytes_per_seq(self, ctx_len: int) -> int:
        if self.indexer_k_window > 0:
            return ctx_len * (self.global_kv_bytes_per_token + self.indexer_k_bytes_per_token)
        return self.kv_bytes_per_seq(ctx_len)


MODEL_FOOTPRINT_SPECS: dict[str, ModelFootprintSpec] = {
    "gemma4_12b": ModelFootprintSpec(
        family="gemma4_12b",
        active_weight_bytes_per_token=GEMMA4_12B_ACTIVE_WEIGHT_BYTES,
        swa_kv_bytes_per_token=_GEMMA4_12B_SWA_KV_BYTES_PER_TOKEN,
        swa_window=GEMMA4_SWA_WINDOW,
        global_kv_bytes_per_token=_GEMMA4_12B_GLOBAL_KV_BYTES_PER_TOKEN,
    ),
    "gemma4_26b": ModelFootprintSpec(
        family="gemma4_26b",
        active_weight_bytes_per_token=GEMMA4_26B_ACTIVE_WEIGHT_BYTES,
        swa_kv_bytes_per_token=GEMMA4_26B_SWA_KV_BYTES_PER_TOKEN,
        swa_window=GEMMA4_SWA_WINDOW,
        global_kv_bytes_per_token=GEMMA4_26B_GLOBAL_KV_BYTES_PER_TOKEN,
    ),
    "qwen4_35b": ModelFootprintSpec(
        family="qwen4_35b",
        active_weight_bytes_per_token=QWEN4_35B_ACTIVE_WEIGHT_BYTES,
        swa_kv_bytes_per_token=0,
        swa_window=0,
        global_kv_bytes_per_token=QWEN4_35B_QSA_KV_BYTES_PER_TOKEN,
        indexer_k_bytes_per_token=QWEN4_35B_QSA_INDEXER_K_BYTES_PER_TOKEN,
        indexer_k_window=QWEN4_35B_QSA_INDEXER_BUDGET,
    ),
}


@dataclass(frozen=True)
class ScenarioSpec:
    key: str
    scenario_id: str
    title: str
    default_prefill_lens: tuple[int, ...]
    default_decode_tokens: int
    default_batches: tuple[int, ...]
    default_corpora: tuple[str, ...]
    default_model_family: str


SCENARIO_SPECS: dict[str, ScenarioSpec] = {
    "1": ScenarioSpec(
        key="1",
        scenario_id="scenario_1_dense_non_mtp",
        title="Scenario 1 (Dense, Non-MTP)",
        default_prefill_lens=DEFAULT_PREFILL_LENS,
        default_decode_tokens=DEFAULT_DECODE_TOKENS,
        default_batches=DEFAULT_BATCHES,
        default_corpora=("default",),
        default_model_family="gemma4_12b",
    ),
    "1_mtp": ScenarioSpec(
        key="1_mtp",
        scenario_id="scenario_1_dense_mtp",
        title="Scenario 1 (Dense + MTP)",
        default_prefill_lens=DEFAULT_PREFILL_LENS,
        default_decode_tokens=DEFAULT_DECODE_TOKENS,
        default_batches=DEFAULT_BATCHES,
        default_corpora=("prose", "code"),
        default_model_family="gemma4_12b",
    ),
    "2": ScenarioSpec(
        key="2",
        scenario_id="scenario_2_moe_26b",
        title="Scenario 2 (MoE Spilled / Resident)",
        default_prefill_lens=SCENARIO_2_PREFILL_LENS,
        default_decode_tokens=DEFAULT_DECODE_TOKENS,
        default_batches=SCENARIO_2_BATCHES,
        default_corpora=("prose", "code"),
        default_model_family="gemma4_26b",
    ),
    "3": ScenarioSpec(
        key="3",
        scenario_id=_SCENARIO_3_ID,
        title="Scenario 3 (Long Context 32K / 128K & Prefix Cache)",
        default_prefill_lens=SCENARIO_3_PREFILL_LENS,
        default_decode_tokens=SCENARIO_3_DECODE_TOKENS,
        default_batches=(1,),
        default_corpora=("default",),
        default_model_family="qwen4_35b",
    ),
    "5": ScenarioSpec(
        key="5",
        scenario_id=_SCENARIO_5_ID,
        title="Scenario 5 (E2E Multimodal Image + Audio)",
        default_prefill_lens=(),
        default_decode_tokens=_SCENARIO_5_DECODE_TOKENS,
        default_batches=(),
        default_corpora=("default",),
        default_model_family="gemma4_12b",
    ),
    "6": ScenarioSpec(
        key="6",
        scenario_id=_SCENARIO_6_ID,
        title="Scenario 6 (Multi-Model Coexistence & P0-Ultra / P0-System1)",
        default_prefill_lens=(),
        default_decode_tokens=DEFAULT_DECODE_TOKENS,
        default_batches=(1,),
        default_corpora=("default",),
        default_model_family="gemma4_12b",
    ),
}

_SCENARIO_TITLES: dict[str, str] = {
    "scenario_1_dense_non_mtp": "Scenario 1 (Dense, Non-MTP)",
    "scenario_1_dense_mtp": "Scenario 1 (Dense + MTP)",
    "scenario_2_moe_26b": "Scenario 2 (MoE Spilled / Resident)",
    _SCENARIO_2_QWEN4_ID: "Scenario 2 (MoE Qwen4 35B-A3B DFlash 2)",
    _SCENARIO_3_ID: "Scenario 3 (Long Context 32K / 128K & Prefix Cache)",
    _SCENARIO_5_ID: "Scenario 5 (E2E Multimodal Image + Audio)",
    _SCENARIO_6_ID: "Scenario 6 (Multi-Model Coexistence & P0-Ultra / P0-System1)",
}


@dataclass(frozen=True)
class EngineTarget:
    name: str
    model: str
    url: str
    cmd: tuple[str, ...] = ()
    version_cmd: tuple[str, ...] = ()
    health_url: str | None = None
    metrics_url: str | None = None
    scrape_warp_metrics: bool = False
    api_key: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    quant_label: str = ""
    model_family: str | None = None
    active_weight_bytes_per_token: int | None = None
    quality_report_json: str | None = None
    startup_timeout_s: float = 180.0
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    pid: int | None = None
    chat_model: str | None = None
    embed_model: str | None = None
    classify_model: str | None = None
    rerank_model: str | None = None
    embed_url: str | None = None
    classify_url: str | None = None
    multimodal_vision: bool = False
    multimodal_audio: bool = False
    supports_embeddings: bool = False


@dataclass(frozen=True)
class CompeteConfig:
    engines: tuple[EngineTarget, ...]
    scenario: str = "1"
    include_speculative: bool = False
    prefill_lens: tuple[int, ...] | None = None
    decode_tokens: int = DEFAULT_DECODE_TOKENS
    batches: tuple[int, ...] | None = None
    corpora: tuple[str, ...] | None = None
    warmup: int = 1
    passes: int = 5
    timeout_s: float = 300.0
    baseline_engine: str | None = None
    gddr7_bw_gbs: float = 0.0
    model_family: str | None = None
    active_weight_bytes: int | None = None
    device_index: int = 0
    no_nvml: bool = False
    vram_settle_tolerance_mib: float = 256.0
    vram_settle_timeout_s: float = 15.0
    out_dir: Path | None = None
    markdown_out: Path | None = None
    strict: bool = False


@dataclass(frozen=True)
class _ResolvedRunPlan:
    scenario_id: str
    prefill_lens: tuple[int, ...]
    batches: tuple[int, ...]
    corpora: tuple[str, ...]
    default_model_family: str


def infer_model_family(model_name: str) -> str | None:
    """Infer a known MODEL_FOOTPRINT_SPECS family key from a model identifier."""
    lower = model_name.lower()
    if "26b" in lower:
        return "gemma4_26b"
    if "12b" in lower:
        return "gemma4_12b"
    if "qwen4" in lower or "35b" in lower:
        return "qwen4_35b"
    return None


def _is_qwen4_scenario_2(config: CompeteConfig) -> bool:
    if config.model_family is not None:
        return config.model_family == "qwen4_35b"
    return any((target.model_family or infer_model_family(target.model)) == "qwen4_35b" for target in config.engines)


def _resolve_scenario_3_family(config: CompeteConfig, default_family: str) -> str:
    if config.model_family is not None:
        return config.model_family
    for target in config.engines:
        inferred = target.model_family or infer_model_family(target.model)
        if inferred is not None:
            return inferred
    return default_family


def resolve_scenario_plan(config: CompeteConfig) -> _ResolvedRunPlan:
    """Resolve effective scenario ID, prefill lengths, batches, and corpora for a CompeteConfig."""
    if config.scenario not in SCENARIO_SPECS:
        valid = ", ".join(sorted(SCENARIO_SPECS))
        raise ValueError(f"unsupported --scenario {config.scenario!r} (expected one of: {valid})")
    spec = SCENARIO_SPECS[config.scenario]
    scenario_id = spec.scenario_id
    default_corpora = spec.default_corpora
    default_model_family = config.model_family or spec.default_model_family
    if config.scenario == "1" and config.include_speculative:
        scenario_id = "scenario_1_dense_mtp"
        default_corpora = ("default", "prose", "code")
    elif config.scenario == "2" and _is_qwen4_scenario_2(config):
        scenario_id = _SCENARIO_2_QWEN4_ID
        default_model_family = "qwen4_35b"
    elif config.scenario == "3":
        default_model_family = _resolve_scenario_3_family(config, spec.default_model_family)

    corpora = config.corpora if config.corpora is not None else default_corpora
    for corpus in corpora:
        if corpus not in VALID_CORPORA:
            valid_c = ", ".join(VALID_CORPORA)
            raise ValueError(f"unsupported corpus {corpus!r} (expected subset of: {valid_c})")

    return _ResolvedRunPlan(
        scenario_id=scenario_id,
        prefill_lens=config.prefill_lens if config.prefill_lens is not None else spec.default_prefill_lens,
        batches=config.batches if config.batches is not None else spec.default_batches,
        corpora=corpora,
        default_model_family=default_model_family,
    )


def _parse_int_csv(raw: str, name: str) -> tuple[int, ...]:
    stripped = raw.strip()
    if not stripped:
        return ()
    values: list[int] = []
    for part in stripped.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"--{name} must not contain empty entries")
        val = int(token)
        if val <= 0:
            raise ValueError(f"--{name} entries must be > 0, got {val}")
        values.append(val)
    return tuple(values)


def _parse_corpora_csv(raw: str) -> tuple[str, ...]:
    tokens = [part.strip() for part in raw.split(",")]
    if not tokens or any(not tok for tok in tokens):
        raise ValueError("--corpora must not contain empty entries")
    seen: list[str] = []
    for tok in tokens:
        if tok not in VALID_CORPORA:
            valid = ", ".join(VALID_CORPORA)
            raise ValueError(f"unsupported --corpora entry {tok!r} (expected subset of: {valid})")
        if tok not in seen:
            seen.append(tok)
    return tuple(seen)


def _as_str_tuple(raw: object, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) and item for item in raw):
        raise ValueError(f"engine '{field_name}' must be a list of non-empty strings")
    return tuple(raw)


def _parse_optional_pos_int(entry: dict[str, Any], key: str) -> int | None:
    raw = entry.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        raise ValueError(f"engine {entry['name']!r}: '{key}' must be a positive integer")
    val = int(raw)
    if val <= 0:
        raise ValueError(f"engine {entry['name']!r}: '{key}' must be > 0")
    return val


def _parse_optional_bool(entry: dict[str, Any], key: str) -> bool:
    raw = entry.get(key, False)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lower = raw.strip().lower()
        if lower in ("true", "1", "yes"):
            return True
        if lower in ("false", "0", "no"):
            return False
    raise ValueError(f"engine {entry['name']!r}: '{key}' must be a boolean")


def _parse_optional_str(entry: dict[str, Any], key: str) -> str | None:
    val = entry.get(key)
    return val if isinstance(val, str) and val else None


def _parse_str_dict(entry: dict[str, Any], key: str) -> dict[str, str]:
    raw = entry.get(key, {})
    if not isinstance(raw, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw.items()):
        raise ValueError(f"engine {entry['name']!r}: '{key}' must be a string-to-string object")
    return dict(raw)


def _parse_optional_model_family(entry: dict[str, Any]) -> str | None:
    model_family = entry.get("model_family")
    if model_family is None:
        return None
    if not isinstance(model_family, str) or model_family not in MODEL_FOOTPRINT_SPECS:
        valid_fams = ", ".join(sorted(MODEL_FOOTPRINT_SPECS))
        raise ValueError(
            f"engine {entry['name']!r}: unsupported model_family {model_family!r} (expected one of: {valid_fams})"
        )
    return model_family


def _validate_required_str_fields(entry: dict[str, Any], keys: tuple[str, ...]) -> None:
    for required in keys:
        val = entry.get(required)
        if not isinstance(val, str) or not val:
            raise ValueError(f"engine entry missing non-empty string '{required}'")


def _parse_engine_entry(entry: dict[str, Any]) -> EngineTarget:
    _validate_required_str_fields(entry, ("name", "url"))
    chat_model = _parse_optional_str(entry, "chat_model")
    embed_model = _parse_optional_str(entry, "embed_model")
    raw_model = _parse_optional_str(entry, "model") or chat_model or embed_model
    if not raw_model:
        raise ValueError("engine entry missing non-empty string 'model'")
    extra_body = entry.get("extra_body", {})
    if not isinstance(extra_body, dict):
        raise ValueError(f"engine {entry['name']!r}: 'extra_body' must be a JSON object")
    supports_embeddings = (
        _parse_optional_bool(entry, "supports_embeddings")
        if "supports_embeddings" in entry
        else (embed_model is not None)
    )
    return EngineTarget(
        name=entry["name"],
        model=raw_model,
        url=entry["url"],
        cmd=_as_str_tuple(entry.get("cmd"), "cmd"),
        version_cmd=_as_str_tuple(entry.get("version_cmd"), "version_cmd"),
        health_url=_parse_optional_str(entry, "health_url"),
        metrics_url=_parse_optional_str(entry, "metrics_url"),
        scrape_warp_metrics=_parse_optional_bool(entry, "scrape_warp_metrics"),
        api_key=_parse_optional_str(entry, "api_key"),
        extra_body=dict(extra_body),
        quant_label=str(entry.get("quant_label", "")),
        model_family=_parse_optional_model_family(entry),
        active_weight_bytes_per_token=_parse_optional_pos_int(entry, "active_weight_bytes_per_token"),
        quality_report_json=_parse_optional_str(entry, "quality_report_json"),
        startup_timeout_s=float(entry.get("startup_timeout_s", 180.0)),
        cwd=_parse_optional_str(entry, "cwd"),
        env=_parse_str_dict(entry, "env"),
        pid=_parse_optional_pos_int(entry, "pid"),
        chat_model=chat_model,
        embed_model=embed_model,
        classify_model=_parse_optional_str(entry, "classify_model"),
        rerank_model=_parse_optional_str(entry, "rerank_model"),
        embed_url=_parse_optional_str(entry, "embed_url"),
        classify_url=_parse_optional_str(entry, "classify_url"),
        multimodal_vision=_parse_optional_bool(entry, "multimodal_vision"),
        multimodal_audio=_parse_optional_bool(entry, "multimodal_audio"),
        supports_embeddings=supports_embeddings,
    )


def _load_config_payload(config_path: Path) -> tuple[dict[str, Any], tuple[EngineTarget, ...]]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    meta = raw if isinstance(raw, dict) else {}
    entries = raw.get("engines") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{config_path}: expected non-empty engine list or {{'engines': [...]}}")
    targets: list[EngineTarget] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"{config_path}: engine[{idx}] must be a JSON object")
        target = _parse_engine_entry(item)
        if target.name in seen_names:
            raise ValueError(f"{config_path}: duplicate engine name {target.name!r}")
        seen_names.add(target.name)
        targets.append(target)
    return meta, tuple(targets)


def load_engines_from_config(config_path: Path) -> tuple[EngineTarget, ...]:
    """Load EngineTarget entries from a JSON config file (either array or {'engines': [...]})."""
    _, targets = _load_config_payload(config_path)
    return targets


def parse_engine_cli_spec(spec: str) -> EngineTarget:
    """Parse a CLI --engine spec (JSON object or comma-separated key=value pairs)."""
    trimmed = spec.strip()
    if trimmed.startswith("{"):
        parsed = json.loads(trimmed)
        if not isinstance(parsed, dict):
            raise ValueError("--engine JSON must be an object")
        return _parse_engine_entry(parsed)
    kv: dict[str, Any] = {}
    for pair in trimmed.split(","):
        if "=" not in pair:
            raise ValueError(f"invalid --engine segment {pair!r} (expected key=value)")
        key, val = pair.split("=", 1)
        kv[key.strip()] = val.strip()
    return _parse_engine_entry(kv)


def _capture_version(target: EngineTarget) -> str:
    if not target.version_cmd:
        return "unknown"
    # Explicit user-configured engine version argv list (no shell).
    proc = subprocess.run(  # noqa: S603
        list(target.version_cmd),
        capture_output=True,
        text=True,
        check=False,
        timeout=15.0,
    )
    output = (proc.stdout or proc.stderr).strip()
    return output.splitlines()[0] if output else f"exit={proc.returncode}"


def _pick_finite_float(*candidates: object) -> float | None:
    for val in candidates:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    return None


def _load_quality_report(path_str: str | None) -> dict[str, Any] | None:
    if not path_str:
        return None
    doc = load_json(Path(path_str))
    forced = doc.get("forced_score")
    forced_obj = forced if isinstance(forced, dict) else {}
    passed = doc.get("passed") if isinstance(doc.get("passed"), bool) else forced_obj.get("passed")
    return {
        "source": path_str,
        "passed": passed if isinstance(passed, bool) else None,
        "got_ppl": _pick_finite_float(doc.get("got_ppl"), doc.get("ppl"), forced_obj.get("got_ppl")),
        "ref_ppl": _pick_finite_float(doc.get("ref_ppl"), forced_obj.get("ref_ppl")),
        "forced_score_mean_abs_nats": _pick_finite_float(
            forced_obj.get("mean_abs_nats"),
            doc.get("forced_score_agreement"),
            doc.get("forced_score_mean_abs_nats"),
        ),
    }


def _build_request_payload(
    target: EngineTarget,
    prompt: str,
    *,
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "temperature": 0.0,
        "enable_thinking": False,
        "stream_options": {"include_usage": True},
    }
    if target.extra_body:
        payload.update(target.extra_body)
    payload["model"] = target.model
    payload["messages"] = [{"role": "user", "content": prompt}]
    payload["max_tokens"] = max_tokens
    payload["stream"] = True
    return payload


def _build_decode_prompt_for_corpus(corpus: str, *, nonce: int, slot: int) -> str:
    if corpus == "prose":
        return make_prose_corpus_prompt(nonce=nonce, slot=slot)
    if corpus == "code":
        return make_code_corpus_prompt(nonce=nonce, slot=slot)
    return make_decode_prompt(nonce=nonce, slot=slot)


_SERVICE_ENDPOINT_SUFFIXES = (_EMBEDDINGS_PATH, "/v1/classify", "/v1/rerank")


def _split_endpoint_url(base_url: str, endpoint_url: str | None, default_path: str) -> tuple[str, str]:
    if not endpoint_url:
        return base_url, default_path
    if endpoint_url.startswith("/"):
        return base_url, endpoint_url
    parsed = urlsplit(endpoint_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path if parsed.path and parsed.path != "/" else default_path
    if parsed.query:
        path = f"{path}?{parsed.query}"
    return origin, path


def _normalize_service_base_url(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urlsplit(url)
    if not parsed.scheme or not parsed.netloc:
        return url.rstrip("/") or "/"
    path = parsed.path.rstrip("/")
    for suffix in _SERVICE_ENDPOINT_SUFFIXES:
        if path.endswith(suffix):
            path = path.removesuffix(suffix)
            break
    return f"{parsed.scheme}://{parsed.netloc}{path}"


@dataclass(frozen=True)
class _EngineRunEnv:
    client: KeepAliveHttpClient
    monitor: NvmlMonitor
    target: EngineTarget
    config: CompeteConfig
    plan: _ResolvedRunPlan
    pid: int | None


async def _fetch_engine_metrics_text(env: _EngineRunEnv) -> str:
    if not env.target.scrape_warp_metrics and env.target.metrics_url is None:
        return ""
    origin, path = _split_endpoint_url(env.target.url, env.target.metrics_url, "/metrics")
    try:
        if origin == env.target.url:
            status, text = await env.client.get_text(path)
        else:
            async with KeepAliveHttpClient(origin, api_key=env.target.api_key, timeout_s=5.0) as metrics_client:
                status, text = await metrics_client.get_text(path)
    except (OSError, ValueError):
        return ""
    return text if status == _HTTP_OK and text else ""


@dataclass(frozen=True)
class _PrefixKvMetricsSnapshot:
    prefix_cache_hits: float = 0.0
    prefix_cache_hit_tokens: float = 0.0
    prefix_cache_misses: float = 0.0
    vram_kv_bytes: float = 0.0


def _parse_prefix_kv_metrics(prom_text: str, *, model_id: str) -> _PrefixKvMetricsSnapshot:
    prom = parse_prometheus_metrics(prom_text)
    labeled_kv = parse_prometheus_model_metric(prom_text, "warp_model_vram_kv_bytes", model_id)
    vram_kv = labeled_kv if labeled_kv is not None and labeled_kv > 0.0 else prom.get("warp_engine_vram_kv_bytes", 0.0)
    return _PrefixKvMetricsSnapshot(
        prefix_cache_hits=prom.get("warp_engine_prefix_cache_hits", 0.0),
        prefix_cache_hit_tokens=prom.get("warp_engine_prefix_cache_hit_tokens", 0.0),
        prefix_cache_misses=prom.get("warp_engine_prefix_cache_misses", 0.0),
        vram_kv_bytes=vram_kv,
    )


async def _scrape_prefix_kv_metrics(env: _EngineRunEnv) -> _PrefixKvMetricsSnapshot | None:
    text = await _fetch_engine_metrics_text(env)
    return _parse_prefix_kv_metrics(text, model_id=env.target.model) if text else None


async def _scrape_engine_metrics(env: _EngineRunEnv) -> Phase16MetricsSnapshot | None:
    text = await _fetch_engine_metrics_text(env)
    return parse_phase16_metrics(text, model_id=env.target.model) if text else None


async def _scrape_pipe_b_metrics(env: _EngineRunEnv) -> PipeBMetricsSnapshot | None:
    text = await _fetch_engine_metrics_text(env)
    return parse_pipe_b_metrics(text) if text else None


def _resolve_mbu(
    env: _EngineRunEnv,
    *,
    tok_s_p50: float,
    batch_size: int,
    prompt_tokens: int,
    tau: float | None = None,
) -> float | None:
    if env.config.gddr7_bw_gbs <= 0.0 or tok_s_p50 <= 0.0:
        return None
    family = (
        env.target.model_family
        or env.config.model_family
        or infer_model_family(env.target.model)
        or env.plan.default_model_family
    )
    footprint = MODEL_FOOTPRINT_SPECS.get(family)
    weight_bytes = env.target.active_weight_bytes_per_token
    if weight_bytes is None:
        weight_bytes = env.config.active_weight_bytes
    if weight_bytes is None and footprint is not None:
        weight_bytes = footprint.active_weight_bytes_per_token
    if not weight_bytes or weight_bytes <= 0:
        return None
    avg_ctx = max(1, prompt_tokens + (env.config.decode_tokens // 2))
    kv_per_seq = footprint.kv_bytes_per_seq(avg_ctx) if footprint is not None else 0
    effective_step_tok_s = (tok_s_p50 / tau) if (tau is not None and tau > 1.0) else tok_s_p50
    return compute_decode_mbu_pct(effective_step_tok_s, env.config.gddr7_bw_gbs, weight_bytes, kv_per_seq, batch_size)


def _metrics_delta_fields(delta: Phase16CaseMetrics | None) -> dict[str, Any]:
    if delta is None:
        return {
            "mean_accepted_per_step": None,
            "spec_acceptance_rate": None,
            "drafter_ms_per_step": None,
            "moe_gpu_pct": None,
            "moe_cpu_pct": None,
            "moe_cold_experts": None,
            "vram_moe_mib": None,
            "moe_hot_experts": None,
            "moe_total_experts": None,
        }
    return {
        "mean_accepted_per_step": delta.tokens_per_verify_step,
        "spec_acceptance_rate": delta.spec_acceptance_rate,
        "drafter_ms_per_step": delta.drafter_ms_per_step,
        "moe_gpu_pct": delta.moe_gpu_pct,
        "moe_cpu_pct": delta.moe_cpu_pct,
        "moe_cold_experts": delta.moe_cold_experts if delta.moe_cold_experts > 0 else None,
        "vram_moe_mib": delta.vram_moe_mib,
        "moe_hot_experts": delta.moe_hot_experts,
        "moe_total_experts": delta.moe_total_experts,
    }


async def _bench_prefill(
    env: _EngineRunEnv,
    *,
    prompt_len: int,
    nonce_base: int,
) -> dict[str, Any]:
    await env.client.prewarm(1)
    nonce_cursor = nonce_base

    def next_nonce() -> int:
        nonlocal nonce_cursor
        val = nonce_cursor
        nonce_cursor += 1
        return val

    async def send_prefill(prompt: str) -> StreamMetrics:
        return await env.client.stream_chat_completion(_build_request_payload(env.target, prompt, max_tokens=1))

    word_budget = await calibrate_cold_word_budget(
        send_prefill,
        target_tokens=prompt_len,
        warmup=env.config.warmup,
        next_nonce=next_nonce,
    )

    m_before = await _scrape_engine_metrics(env)
    tok_s_samples: list[float] = []
    ttft_samples: list[float] = []
    prompt_tokens_list: list[int] = []
    with (
        VramPeakPoller(env.monitor, pid=env.pid) as poller,
        HostRamPeakPoller(pid=env.pid) as ram_poller,
    ):
        for _ in range(env.config.passes):
            prompt = make_cold_prompt(prompt_len, nonce=next_nonce(), word_budget=word_budget)
            metrics = await send_prefill(prompt)
            actual_prompt = metrics.prompt_tokens if metrics.prompt_tokens > 0 else prompt_len
            prompt_tokens_list.append(actual_prompt)
            ttft_samples.append(metrics.ttft_ms)
            tok_s_samples.append(float(actual_prompt) / max(metrics.ttft_ms / 1e3, _MIN_DIVISOR))
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    m_after = await _scrape_engine_metrics(env)
    delta = compute_phase16_metrics_delta(m_before, m_after) if (m_before and m_after) else None
    tok_stats = compute_stats(tok_s_samples)
    ttft_stats = compute_stats(ttft_samples)
    return {
        "id": f"pp{prompt_len}",
        "kind": "prefill",
        "prompt_len": prompt_len,
        "prompt_tokens_observed": round(compute_stats([float(x) for x in prompt_tokens_list]).p50),
        "tok_s_p50": tok_stats.p50,
        "tok_s_p95": tok_stats.p95,
        "ttft_p50_ms": ttft_stats.p50,
        "ttft_p95_ms": ttft_stats.p95,
        "itl_p50_ms": None,
        "itl_p95_ms": None,
        "mbu_pct": None,
        "vram_peak_mib": poll.vram_peak_mib,
        "rss_peak_mib": ram_poll.rss_peak_mib,
        "vm_lck_peak_mib": ram_poll.vm_lck_peak_mib,
        "clocks_event_reasons": poll.clocks_event_reasons,
        "throttled": is_throttled(poll.clocks_event_reasons),
        "completion_tokens": 1,
        "expected_completion_tokens": 1,
        "token_count_mismatch": False,
        **_metrics_delta_fields(delta),
    }


async def _bench_decode(
    env: _EngineRunEnv,
    *,
    batch_size: int,
    corpus: str,
    nonce_base: int,
) -> dict[str, Any]:
    await env.client.prewarm(batch_size)
    decode_tokens = env.config.decode_tokens

    async def run_once(nonce: int) -> list[StreamMetrics]:
        payloads = [
            _build_request_payload(
                env.target,
                _build_decode_prompt_for_corpus(corpus, nonce=nonce, slot=slot),
                max_tokens=decode_tokens,
            )
            for slot in range(batch_size)
        ]
        return list(await asyncio.gather(*(env.client.stream_chat_completion(p) for p in payloads)))

    for w_idx in range(env.config.warmup):
        await run_once(nonce_base + w_idx)

    m_before = await _scrape_engine_metrics(env)
    tok_s_samples: list[float] = []
    ttft_samples: list[float] = []
    itl_samples: list[float] = []
    completion_counts: list[int] = []
    prompt_tokens_observed = 128

    with (
        VramPeakPoller(env.monitor, pid=env.pid) as poller,
        HostRamPeakPoller(pid=env.pid) as ram_poller,
    ):
        for p_idx in range(env.config.passes):
            batch_metrics = await run_once(nonce_base + env.config.warmup + p_idx)
            tok_s_samples.append(compute_batch_decode_tok_s(batch_metrics))
            itl_samples.extend(collect_batch_decode_itl_ms(batch_metrics))
            for item in batch_metrics:
                if item.prompt_tokens > 0:
                    prompt_tokens_observed = item.prompt_tokens
                ttft_samples.append(item.ttft_ms)
                toks = item.completion_tokens if item.completion_tokens > 0 else item.emitted_deltas
                completion_counts.append(toks)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    m_after = await _scrape_engine_metrics(env)
    delta = compute_phase16_metrics_delta(m_before, m_after) if (m_before and m_after) else None
    if not itl_samples:
        itl_samples = [0.0]

    tok_stats = compute_stats(tok_s_samples)
    ttft_stats = compute_stats(ttft_samples)
    itl_stats = compute_stats(itl_samples)
    median_comp = round(compute_stats([float(c) for c in completion_counts]).p50)
    mismatch = any(c != decode_tokens for c in completion_counts)
    tau = delta.tokens_per_verify_step if delta is not None else None
    mbu_pct = _resolve_mbu(
        env,
        tok_s_p50=tok_stats.p50,
        batch_size=batch_size,
        prompt_tokens=prompt_tokens_observed,
        tau=tau,
    )
    case_id = f"tg{decode_tokens}_b{batch_size}" if corpus == "default" else f"tg{decode_tokens}_b{batch_size}_{corpus}"
    return {
        "id": case_id,
        "kind": "decode",
        "corpus": corpus,
        "batch_size": batch_size,
        "decode_tokens": decode_tokens,
        "tok_s_p50": tok_stats.p50,
        "tok_s_p95": tok_stats.p95,
        "ttft_p50_ms": ttft_stats.p50,
        "ttft_p95_ms": ttft_stats.p95,
        "itl_p50_ms": itl_stats.p50,
        "itl_p95_ms": itl_stats.p95,
        "mbu_pct": mbu_pct,
        "vram_peak_mib": poll.vram_peak_mib,
        "rss_peak_mib": ram_poll.rss_peak_mib,
        "vm_lck_peak_mib": ram_poll.vm_lck_peak_mib,
        "clocks_event_reasons": poll.clocks_event_reasons,
        "throttled": is_throttled(poll.clocks_event_reasons),
        "completion_tokens": median_comp,
        "completion_tokens_all": completion_counts,
        "expected_completion_tokens": decode_tokens,
        "token_count_mismatch": mismatch,
        **_metrics_delta_fields(delta),
    }


def _make_unsupported_case(case_id: str, *, kind: str, reason: str) -> dict[str, Any]:
    return {
        "id": case_id,
        "kind": kind,
        "status": "unsupported",
        "reason": reason,
        "ttft_p50_ms": None,
        "ttft_p95_ms": None,
        "tok_s_p50": None,
        "tok_s_p95": None,
        "e2e_ms": None,
        "e2e_p50_ms": None,
        "e2e_p95_ms": None,
        "itl_p50_ms": None,
        "itl_p95_ms": None,
        "p50_ms": None,
        "p95_ms": None,
        "max_ms": None,
        "http_503_count": 0,
        "zero_503": True,
        "pipe_a_decode_tok_s": None,
        "pipe_a_idle_decode_tok_s": None,
        "decode_retention_pct": None,
        "mbu_pct": None,
        "vram_peak_mib": 0.0,
        "rss_peak_mib": 0.0,
        "vm_lck_peak_mib": 0.0,
        "clocks_event_reasons": 0,
        "throttled": False,
        "completion_tokens": 0,
        "expected_completion_tokens": 0,
        "token_count_mismatch": False,
    }


def _build_chat_payload_for_model(
    target: EngineTarget,
    *,
    model_id: str,
    content: str | list[dict[str, Any]],
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "temperature": 0.0,
        "enable_thinking": False,
        "stream_options": {"include_usage": True},
    }
    if target.extra_body:
        payload.update(target.extra_body)
    payload["model"] = model_id
    payload["messages"] = [{"role": "user", "content": content}]
    payload["max_tokens"] = max_tokens
    payload["stream"] = True
    return payload


def _build_mm_chat_payload(
    target: EngineTarget,
    *,
    modality: str,
    seed: int,
    max_tokens: int,
) -> dict[str, Any]:
    chat_model = target.chat_model or target.model
    if modality == "vision":
        content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {
                    "url": make_deterministic_png_data_uri(_SCENARIO_5_IMAGE_SIZE, _SCENARIO_5_IMAGE_SIZE, seed=seed)
                },
            },
            {
                "type": "text",
                "text": (
                    f"Visual query #{seed:06d}. Describe the main colors and geometric pattern in one concise sentence."
                ),
            },
        ]
    else:
        content = [
            {
                "type": "input_audio",
                "input_audio": {
                    "data": make_deterministic_wav_base64(
                        _SCENARIO_5_AUDIO_DURATION_S,
                        sample_rate=_SCENARIO_5_AUDIO_SAMPLE_RATE,
                        seed=seed,
                    ),
                    "format": "wav",
                },
            },
            {
                "type": "text",
                "text": (
                    f"Audio query #{seed:06d}. Describe the acoustic tones and cadence heard in one concise sentence."
                ),
            },
        ]
    return _build_chat_payload_for_model(target, model_id=chat_model, content=content, max_tokens=max_tokens)


async def _bench_mm_chat(
    env: _EngineRunEnv,
    *,
    case_id: str,
    modality: str,
    nonce_base: int,
) -> dict[str, Any]:
    await env.client.prewarm(1)
    gen_tokens = env.config.decode_tokens
    for w_idx in range(env.config.warmup):
        warmup_payload = _build_mm_chat_payload(
            env.target, modality=modality, seed=nonce_base + w_idx, max_tokens=gen_tokens
        )
        await env.client.stream_chat_completion(warmup_payload)

    pass_payloads = [
        _build_mm_chat_payload(
            env.target, modality=modality, seed=nonce_base + env.config.warmup + p_idx, max_tokens=gen_tokens
        )
        for p_idx in range(env.config.passes)
    ]
    ttft_samples: list[float] = []
    tok_s_samples: list[float] = []
    e2e_samples: list[float] = []
    itl_samples: list[float] = []
    comp_counts: list[int] = []
    with (
        VramPeakPoller(env.monitor, pid=env.pid) as poller,
        HostRamPeakPoller(pid=env.pid) as ram_poller,
    ):
        for payload in pass_payloads:
            metrics = await env.client.stream_chat_completion(payload)
            ttft_samples.append(metrics.ttft_ms)
            tok_s_samples.append(compute_batch_decode_tok_s([metrics]))
            e2e_samples.append(metrics.e2e_ms)
            itl_samples.extend(metrics.itl_ms_list)
            toks = metrics.completion_tokens if metrics.completion_tokens > 0 else metrics.emitted_deltas
            comp_counts.append(toks)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    ttft_stats = compute_stats(ttft_samples)
    tok_stats = compute_stats(tok_s_samples)
    e2e_stats = compute_stats(e2e_samples)
    itl_stats = compute_stats(itl_samples) if itl_samples else None
    median_comp = round(compute_stats([float(c) for c in comp_counts]).p50)
    return {
        "id": case_id,
        "kind": "multimodal_chat",
        "status": "ok",
        "modality": modality,
        "ttft_p50_ms": ttft_stats.p50,
        "ttft_p95_ms": ttft_stats.p95,
        "tok_s_p50": tok_stats.p50,
        "tok_s_p95": tok_stats.p95,
        "e2e_ms": e2e_stats.p50,
        "e2e_p50_ms": e2e_stats.p50,
        "e2e_p95_ms": e2e_stats.p95,
        "itl_p50_ms": itl_stats.p50 if itl_stats is not None else None,
        "itl_p95_ms": itl_stats.p95 if itl_stats is not None else None,
        "mbu_pct": None,
        "vram_peak_mib": poll.vram_peak_mib,
        "rss_peak_mib": ram_poll.rss_peak_mib,
        "vm_lck_peak_mib": ram_poll.vm_lck_peak_mib,
        "clocks_event_reasons": poll.clocks_event_reasons,
        "throttled": is_throttled(poll.clocks_event_reasons),
        "completion_tokens": median_comp,
        "expected_completion_tokens": gen_tokens,
        "token_count_mismatch": False,
    }


async def _post_json_checked(client: KeepAliveHttpClient, path: str, payload: dict[str, Any]) -> float:
    elapsed_ms, status_code, body = await client.post_json(path, payload)
    if status_code != _HTTP_OK:
        detail = body if isinstance(body, str) else json.dumps(body)
        raise HttpStatusError(status_code, detail)
    return elapsed_ms


async def _open_optional_client(
    stack: contextlib.AsyncExitStack,
    env: _EngineRunEnv,
    override_url: str | None,
) -> KeepAliveHttpClient:
    normalized = _normalize_service_base_url(override_url)
    if not normalized or normalized == env.target.url.rstrip("/"):
        return env.client
    return await stack.enter_async_context(
        KeepAliveHttpClient(normalized, api_key=env.target.api_key, timeout_s=env.config.timeout_s)
    )


async def _bench_mm_embed_trimodal(env: _EngineRunEnv, *, nonce_base: int) -> dict[str, Any]:
    embed_model = env.target.embed_model or env.target.model
    async with contextlib.AsyncExitStack() as stack:
        embed_client = await _open_optional_client(stack, env, env.target.embed_url)
        await embed_client.prewarm(1)
        for w_idx in range(env.config.warmup):
            await _post_json_checked(
                embed_client,
                _EMBEDDINGS_PATH,
                build_embed_trimodal_payload(embed_model, seed=nonce_base + w_idx),
            )
        pass_payloads = [
            build_embed_trimodal_payload(embed_model, seed=nonce_base + env.config.warmup + p_idx)
            for p_idx in range(env.config.passes)
        ]
        with (
            VramPeakPoller(env.monitor, pid=env.pid) as poller,
            HostRamPeakPoller(pid=env.pid) as ram_poller,
        ):
            e2e_samples = [await _post_json_checked(embed_client, _EMBEDDINGS_PATH, p) for p in pass_payloads]
            poll = poller.stop()
            ram_poll = ram_poller.stop()

    e2e_stats = compute_stats(e2e_samples)
    return {
        "id": "mm_embed_trimodal",
        "kind": "multimodal_embed",
        "status": "ok",
        "modality": "trimodal",
        "ttft_p50_ms": None,
        "ttft_p95_ms": None,
        "tok_s_p50": None,
        "tok_s_p95": None,
        "e2e_ms": e2e_stats.p50,
        "e2e_p50_ms": e2e_stats.p50,
        "e2e_p95_ms": e2e_stats.p95,
        "itl_p50_ms": None,
        "itl_p95_ms": None,
        "mbu_pct": None,
        "vram_peak_mib": poll.vram_peak_mib,
        "rss_peak_mib": ram_poll.rss_peak_mib,
        "vm_lck_peak_mib": ram_poll.vm_lck_peak_mib,
        "clocks_event_reasons": poll.clocks_event_reasons,
        "throttled": is_throttled(poll.clocks_event_reasons),
        "completion_tokens": 0,
        "expected_completion_tokens": 0,
        "token_count_mismatch": False,
    }


def _make_scenario_3_cold_prompt(prompt_len: int, *, nonce: int, word_budget: int) -> str:
    return make_cold_prompt(
        prompt_len,
        nonce=nonce,
        word_budget=word_budget,
        suffix="Continue with a detailed technical analysis of the architecture described above.",
    )


def _make_scenario_3_warm_prefix(prompt_len: int, *, word_budget: int) -> str:
    suffix_reserve = min(_SCENARIO_3_WARM_SUFFIX_WORDS, max(4, word_budget // 8))
    prefix_words = max(1, word_budget - suffix_reserve)
    n_words = len(_SCENARIO_3_WARM_WORDS)
    body = " ".join(_SCENARIO_3_WARM_WORDS[(idx * 7 + 3) % n_words] for idx in range(prefix_words))
    return f"Shared long-context dossier L{prompt_len}: {body}."


def _make_scenario_3_warm_prompt(shared_prefix: str, *, turn_idx: int) -> str:
    return (
        f"{shared_prefix} Turn {turn_idx:06d} query: summarize the key architectural constraints, "
        "memory hierarchy invariants, and scheduling tradeoffs in continuous technical prose."
    )


def _classify_scenario_3_refusal(exc: HttpStatusError) -> tuple[str, str] | None:
    lower = exc.body.lower()
    has_capacity_hint = any(hint in lower for hint in _SCENARIO_3_CAPACITY_HINTS)
    if exc.status_code == _HTTP_INTERNAL_SERVER_ERROR:
        if not has_capacity_hint:
            return None
        status = "refused"
    elif exc.status_code in _SCENARIO_3_REFUSAL_STATUSES:
        is_capacity = exc.status_code == _HTTP_SERVICE_UNAVAILABLE or has_capacity_hint
        status = "refused" if is_capacity else "unsupported"
    else:
        return None
    detail = exc.body.strip()[:120]
    reason = f"HTTP {exc.status_code}: {detail}" if detail else f"HTTP {exc.status_code}"
    return status, reason


def _make_scenario_3_refused_case(
    case_id: str,
    *,
    kind: str,
    prompt_len: int,
    status: str,
    reason: str,
) -> dict[str, Any]:
    case = _make_unsupported_case(case_id, kind=kind, reason=reason)
    case["status"] = status
    case["prompt_len"] = prompt_len
    case["prompt_tokens_observed"] = 0
    case["prefill_tok_s_p50"] = None
    case["prefill_tok_s_p95"] = None
    case["kv_vram_mib"] = None
    case["kv_bytes_estimated"] = None
    case["warm_ttft_speedup"] = None
    case["prefix_cache_hit_rate"] = None
    case["prefix_cache_hit_token_rate"] = None
    return case


def _estimate_kv_bytes(env: _EngineRunEnv, ctx_len: int) -> int | None:
    family = (
        env.target.model_family
        or env.config.model_family
        or infer_model_family(env.target.model)
        or env.plan.default_model_family
    )
    footprint = MODEL_FOOTPRINT_SPECS.get(family)
    return footprint.kv_storage_bytes_per_seq(ctx_len) if footprint is not None else None


@dataclass(frozen=True)
class _Scenario3PassConfig:
    case_id: str
    kind: str
    prompt_len: int
    make_prompt: Callable[[int], str]
    cold_ttft_p50_ms: float | None = None


def _compute_prefix_hit_rate(
    before: _PrefixKvMetricsSnapshot | None,
    after: _PrefixKvMetricsSnapshot | None,
) -> float | None:
    if before is None or after is None:
        return None
    hits = max(0.0, after.prefix_cache_hits - before.prefix_cache_hits)
    misses = max(0.0, after.prefix_cache_misses - before.prefix_cache_misses)
    total = hits + misses
    return (hits / total) if total > 0.0 else None


def _compute_prefix_hit_token_rate(
    before: _PrefixKvMetricsSnapshot | None,
    after: _PrefixKvMetricsSnapshot | None,
    total_prompt_tokens: int,
) -> float | None:
    if before is None or after is None or total_prompt_tokens <= 0:
        return None
    hit_tokens = max(0.0, after.prefix_cache_hit_tokens - before.prefix_cache_hit_tokens)
    return hit_tokens / float(total_prompt_tokens)


async def _measure_scenario_3_pass(env: _EngineRunEnv, spec: _Scenario3PassConfig) -> dict[str, Any]:
    decode_tokens = env.config.decode_tokens
    m_before = await _scrape_engine_metrics(env)
    pkv_before = await _scrape_prefix_kv_metrics(env)

    ttft_samples: list[float] = []
    prefill_tok_s_samples: list[float] = []
    decode_tok_s_samples: list[float] = []
    itl_samples: list[float] = []
    prompt_tokens_list: list[int] = []
    completion_counts: list[int] = []

    with (
        VramPeakPoller(env.monitor, pid=env.pid) as poller,
        HostRamPeakPoller(pid=env.pid) as ram_poller,
    ):
        for p_idx in range(env.config.passes):
            payload = _build_request_payload(env.target, spec.make_prompt(p_idx), max_tokens=decode_tokens)
            metrics = await env.client.stream_chat_completion(payload)
            actual_prompt = metrics.prompt_tokens if metrics.prompt_tokens > 0 else spec.prompt_len
            prompt_tokens_list.append(actual_prompt)
            ttft_samples.append(metrics.ttft_ms)
            prefill_tok_s_samples.append(float(actual_prompt) / max(metrics.ttft_ms / 1e3, _MIN_DIVISOR))
            decode_tok_s_samples.append(compute_batch_decode_tok_s([metrics]))
            itl_samples.extend(metrics.itl_ms_list)
            toks = metrics.completion_tokens if metrics.completion_tokens > 0 else metrics.emitted_deltas
            completion_counts.append(toks)
        poll = poller.stop()
        ram_poll = ram_poller.stop()

    m_after = await _scrape_engine_metrics(env)
    pkv_after = await _scrape_prefix_kv_metrics(env)
    delta = compute_phase16_metrics_delta(m_before, m_after) if (m_before and m_after) else None
    ttft_stats = compute_stats(ttft_samples)
    prefill_stats = compute_stats(prefill_tok_s_samples)
    decode_stats = compute_stats(decode_tok_s_samples)
    itl_stats = compute_stats(itl_samples) if itl_samples else None
    observed_prompt = round(compute_stats([float(x) for x in prompt_tokens_list]).p50)
    median_comp = round(compute_stats([float(c) for c in completion_counts]).p50)
    tau = delta.tokens_per_verify_step if delta is not None else None
    mbu_pct = _resolve_mbu(
        env,
        tok_s_p50=decode_stats.p50,
        batch_size=1,
        prompt_tokens=observed_prompt,
        tau=tau,
    )
    kv_vram_mib = (pkv_after.vram_kv_bytes / _BYTES_PER_MIB) if (pkv_after and pkv_after.vram_kv_bytes > 0.0) else None
    warm_speedup = (
        spec.cold_ttft_p50_ms / ttft_stats.p50
        if spec.cold_ttft_p50_ms is not None and spec.cold_ttft_p50_ms > 0.0 and ttft_stats.p50 > 0.0
        else None
    )
    return {
        "id": spec.case_id,
        "kind": spec.kind,
        "status": "ok",
        "prompt_len": spec.prompt_len,
        "prompt_tokens_observed": observed_prompt,
        "decode_tokens": decode_tokens,
        "ttft_p50_ms": ttft_stats.p50,
        "ttft_p95_ms": ttft_stats.p95,
        "prefill_tok_s_p50": prefill_stats.p50,
        "prefill_tok_s_p95": prefill_stats.p95,
        "tok_s_p50": decode_stats.p50,
        "tok_s_p95": decode_stats.p95,
        "itl_p50_ms": itl_stats.p50 if itl_stats is not None else None,
        "itl_p95_ms": itl_stats.p95 if itl_stats is not None else None,
        "mbu_pct": mbu_pct,
        "vram_peak_mib": poll.vram_peak_mib,
        "rss_peak_mib": ram_poll.rss_peak_mib,
        "vm_lck_peak_mib": ram_poll.vm_lck_peak_mib,
        "kv_vram_mib": kv_vram_mib,
        "kv_bytes_estimated": _estimate_kv_bytes(env, observed_prompt),
        "warm_ttft_speedup": warm_speedup,
        "prefix_cache_hit_rate": _compute_prefix_hit_rate(pkv_before, pkv_after),
        "prefix_cache_hit_token_rate": _compute_prefix_hit_token_rate(pkv_before, pkv_after, sum(prompt_tokens_list)),
        "clocks_event_reasons": poll.clocks_event_reasons,
        "throttled": is_throttled(poll.clocks_event_reasons),
        "completion_tokens": median_comp,
        "completion_tokens_all": completion_counts,
        "expected_completion_tokens": decode_tokens,
        "token_count_mismatch": any(c != decode_tokens for c in completion_counts),
        **_metrics_delta_fields(delta),
    }


async def _bench_scenario_3_length(
    env: _EngineRunEnv,
    *,
    prompt_len: int,
    nonce_base: int,
) -> list[dict[str, Any]]:
    await env.client.prewarm(1)
    cold_id = f"pp{prompt_len}_cold"
    warm_id = f"pp{prompt_len}_warm_prefix_hit"
    nonce_cursor = nonce_base

    def next_nonce() -> int:
        nonlocal nonce_cursor
        val = nonce_cursor
        nonce_cursor += 1
        return val

    async def send_calibration(prompt: str) -> StreamMetrics:
        return await env.client.stream_chat_completion(_build_request_payload(env.target, prompt, max_tokens=1))

    try:
        word_budget = await calibrate_cold_word_budget(
            send_calibration,
            target_tokens=prompt_len,
            warmup=env.config.warmup,
            next_nonce=next_nonce,
        )
        cold_case = await _measure_scenario_3_pass(
            env,
            _Scenario3PassConfig(
                case_id=cold_id,
                kind="long_context_cold",
                prompt_len=prompt_len,
                make_prompt=lambda _idx: _make_scenario_3_cold_prompt(
                    prompt_len, nonce=next_nonce(), word_budget=word_budget
                ),
            ),
        )
    except HttpStatusError as exc:
        refusal = _classify_scenario_3_refusal(exc)
        if refusal is None:
            raise
        status, reason = refusal
        return [
            _make_scenario_3_refused_case(
                cold_id, kind="long_context_cold", prompt_len=prompt_len, status=status, reason=reason
            ),
            _make_scenario_3_refused_case(
                warm_id, kind="long_context_warm", prompt_len=prompt_len, status=status, reason=reason
            ),
        ]

    shared_prefix = _make_scenario_3_warm_prefix(prompt_len, word_budget=word_budget)
    try:
        # Prime the shared prefix once so subsequent warm passes hit the Prefix Cache (>99% prefix).
        await env.client.stream_chat_completion(
            _build_request_payload(env.target, _make_scenario_3_warm_prompt(shared_prefix, turn_idx=0), max_tokens=1)
        )
        for w_idx in range(env.config.warmup):
            await env.client.stream_chat_completion(
                _build_request_payload(
                    env.target,
                    _make_scenario_3_warm_prompt(shared_prefix, turn_idx=1 + w_idx),
                    max_tokens=1,
                )
            )
        warm_turn_base = 1 + env.config.warmup
        warm_case = await _measure_scenario_3_pass(
            env,
            _Scenario3PassConfig(
                case_id=warm_id,
                kind="long_context_warm",
                prompt_len=prompt_len,
                make_prompt=lambda p_idx: _make_scenario_3_warm_prompt(shared_prefix, turn_idx=warm_turn_base + p_idx),
                cold_ttft_p50_ms=float(cold_case["ttft_p50_ms"]),
            ),
        )
    except HttpStatusError as exc:
        refusal = _classify_scenario_3_refusal(exc)
        if refusal is None:
            raise
        status, reason = refusal
        warm_case = _make_scenario_3_refused_case(
            warm_id, kind="long_context_warm", prompt_len=prompt_len, status=status, reason=reason
        )
    return [cold_case, warm_case]


async def _run_scenario_3_cases(env: _EngineRunEnv) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for idx, prompt_len in enumerate(env.plan.prefill_lens):
        cases.extend(await _bench_scenario_3_length(env, prompt_len=prompt_len, nonce_base=100 + idx * 1000))
    return cases


async def _run_scenario_5_cases(env: _EngineRunEnv) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    if env.target.multimodal_vision:
        cases.append(await _bench_mm_chat(env, case_id="mm_chat_vision_single", modality="vision", nonce_base=100))
    else:
        cases.append(
            _make_unsupported_case("mm_chat_vision_single", kind="multimodal_chat", reason="multimodal_vision=false")
        )

    if env.target.multimodal_audio:
        cases.append(await _bench_mm_chat(env, case_id="mm_chat_audio_30s", modality="audio", nonce_base=1100))
    else:
        cases.append(
            _make_unsupported_case("mm_chat_audio_30s", kind="multimodal_chat", reason="multimodal_audio=false")
        )

    if env.target.supports_embeddings:
        cases.append(await _bench_mm_embed_trimodal(env, nonce_base=2100))
    else:
        cases.append(
            _make_unsupported_case("mm_embed_trimodal", kind="multimodal_embed", reason="supports_embeddings=false")
        )
    return cases


async def _measure_idle_chat_decode_tok_s(
    env: _EngineRunEnv,
    *,
    chat_model: str,
    batch_size: int,
    nonce_base: int,
) -> float:
    await env.client.prewarm(batch_size)

    async def run_batch(nonce: int) -> list[StreamMetrics]:
        payloads = [
            _build_chat_payload_for_model(
                env.target,
                model_id=chat_model,
                content=make_decode_prompt(nonce=nonce, slot=slot),
                max_tokens=env.config.decode_tokens,
            )
            for slot in range(batch_size)
        ]
        return list(await asyncio.gather(*(env.client.stream_chat_completion(p) for p in payloads)))

    for w_idx in range(env.config.warmup):
        await run_batch(nonce_base + w_idx)
    idle_passes = max(1, min(env.config.passes, _SCENARIO_6_IDLE_MAX_PASSES))
    rates = [
        compute_batch_decode_tok_s(await run_batch(nonce_base + env.config.warmup + p_idx))
        for p_idx in range(idle_passes)
    ]
    return compute_stats(rates).p50


@dataclass(frozen=True)
class _SaturationHandle:
    chat_model: str
    first_token_event: asyncio.Event
    stop_event: asyncio.Event


async def _chat_saturation_slot_worker(
    env: _EngineRunEnv,
    sat: _SaturationHandle,
    *,
    slot: int,
    nonce_base: int,
) -> list[StreamMetrics]:
    completed: list[StreamMetrics] = []
    idx = 0
    while not sat.stop_event.is_set():
        payload = _build_chat_payload_for_model(
            env.target,
            model_id=sat.chat_model,
            content=make_decode_prompt(nonce=nonce_base + slot * 100 + idx, slot=slot),
            max_tokens=env.config.decode_tokens,
        )
        idx += 1
        metrics = await env.client.stream_chat_completion(
            payload,
            first_token_event=sat.first_token_event if not sat.first_token_event.is_set() else None,
        )
        completed.append(metrics)
        if not sat.first_token_event.is_set():
            sat.first_token_event.set()
        await asyncio.sleep(0)
    return completed


async def _wait_for_saturation_start(
    workers: list[asyncio.Task[list[StreamMetrics]]],
    first_token_event: asyncio.Event,
) -> None:
    waiter = asyncio.create_task(first_token_event.wait())
    try:
        await asyncio.wait((*workers, waiter), return_when=asyncio.FIRST_COMPLETED)
    finally:
        if not waiter.done():
            waiter.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await waiter
    for worker in workers:
        if worker.done():
            await worker


def _pipe_b_delta_fields(delta: PipeBCaseMetrics | None) -> dict[str, int | None]:
    if delta is None:
        return {
            "pipe_a_preempt_yields": None,
            "embed_graph_launches": None,
            "green_ctx_active": None,
        }
    return {
        "pipe_a_preempt_yields": delta.pipe_a_preempt_yields,
        "embed_graph_launches": delta.embed_graph_launches,
        "green_ctx_active": delta.green_ctx_active,
    }


@dataclass(frozen=True)
class _CoexistProbeSpec:
    case_id: str
    path: str
    make_payload: Callable[[int], dict[str, Any]]
    override_url: str | None = None
    is_short: bool = False


@dataclass(frozen=True)
class _CoexistBatchCtx:
    chat_model: str
    sat_batch: int
    idle_decode_tok_s: float
    nonce_base: int


async def _send_coexist_probe_request(
    client: KeepAliveHttpClient,
    path: str,
    payload: dict[str, Any],
) -> float | None:
    elapsed_ms, status_code, body = await client.post_json(path, payload)
    if status_code == _HTTP_SERVICE_UNAVAILABLE:
        return None
    if status_code != _HTTP_OK:
        detail = body if isinstance(body, str) else json.dumps(body)
        raise HttpStatusError(status_code, detail)
    return elapsed_ms


async def _run_saturated_probe_loop(
    probe_client: KeepAliveHttpClient,
    workers: list[asyncio.Task[list[StreamMetrics]]],
    path: str,
    pass_payloads: list[dict[str, Any]],
) -> tuple[list[float], int]:
    lat_samples: list[float] = []
    http_503_count = 0
    for payload in pass_payloads:
        for worker in workers:
            if worker.done():
                await worker
        elapsed = await _send_coexist_probe_request(probe_client, path, payload)
        if elapsed is None:
            http_503_count += 1
        else:
            lat_samples.append(elapsed)
    return lat_samples, http_503_count


async def _cancel_saturation_workers(workers: list[asyncio.Task[list[StreamMetrics]]]) -> None:
    for worker in workers:
        worker.cancel()
    for worker in workers:
        with contextlib.suppress(BaseException):
            await worker


def _format_coexist_latency_fields(lat_samples: list[float], http_503_count: int) -> dict[str, Any]:
    if lat_samples:
        stats = compute_stats(lat_samples)
        status, p50_ms, p95_ms, max_ms = "ok", stats.p50, stats.p95, max(lat_samples)
    else:
        status, p50_ms, p95_ms, max_ms = "saturated_503", None, None, None
    return {
        "status": status,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "max_ms": max_ms,
        "http_503_count": http_503_count,
        "zero_503": http_503_count == 0,
        "total_requests": len(lat_samples) + http_503_count,
    }


async def _bench_coexist_probe(
    env: _EngineRunEnv,
    spec: _CoexistProbeSpec,
    batch_ctx: _CoexistBatchCtx,
) -> dict[str, Any]:
    effective_passes = (
        max(env.config.passes, _SCENARIO_6_MIN_SHORT_PASSES)
        if spec.is_short and env.config.passes >= _SCENARIO_6_DEFAULT_PASSES_THRESHOLD
        else env.config.passes
    )
    async with contextlib.AsyncExitStack() as stack:
        probe_client = await _open_optional_client(stack, env, spec.override_url)
        await env.client.prewarm(batch_ctx.sat_batch + (1 if probe_client is env.client else 0))
        if probe_client is not env.client:
            await probe_client.prewarm(1)

        for w_idx in range(env.config.warmup):
            await _post_json_checked(probe_client, spec.path, spec.make_payload(batch_ctx.nonce_base + w_idx))

        pass_payloads = [
            spec.make_payload(batch_ctx.nonce_base + env.config.warmup + p_idx) for p_idx in range(effective_passes)
        ]
        pb_before = await _scrape_pipe_b_metrics(env)

        sat = _SaturationHandle(
            chat_model=batch_ctx.chat_model,
            first_token_event=asyncio.Event(),
            stop_event=asyncio.Event(),
        )
        workers = [
            asyncio.create_task(
                _chat_saturation_slot_worker(env, sat, slot=slot, nonce_base=batch_ctx.nonce_base + 500)
            )
            for slot in range(batch_ctx.sat_batch)
        ]

        try:
            await _wait_for_saturation_start(workers, sat.first_token_event)
            with (
                VramPeakPoller(env.monitor, pid=env.pid) as poller,
                HostRamPeakPoller(pid=env.pid) as ram_poller,
            ):
                lat_samples, http_503_count = await _run_saturated_probe_loop(
                    probe_client, workers, spec.path, pass_payloads
                )
                poll = poller.stop()
                ram_poll = ram_poller.stop()
            sat.stop_event.set()
            slot_results = list(await asyncio.gather(*workers))
        except BaseException:
            sat.stop_event.set()
            await _cancel_saturation_workers(workers)
            raise

    pb_after = await _scrape_pipe_b_metrics(env)
    pb_delta = compute_pipe_b_metrics_delta(pb_before, pb_after) if (pb_before and pb_after) else None
    sat_decode_tok_s = compute_saturation_decode_tok_s(slot_results)
    idle_tok_s = batch_ctx.idle_decode_tok_s
    retention_pct = (sat_decode_tok_s / idle_tok_s) * 100.0 if idle_tok_s > 0.0 else None
    return {
        "id": spec.case_id,
        "kind": "coexist",
        "saturation_batch_size": batch_ctx.sat_batch,
        **_format_coexist_latency_fields(lat_samples, http_503_count),
        "pipe_a_decode_tok_s": sat_decode_tok_s,
        "pipe_a_idle_decode_tok_s": idle_tok_s,
        "decode_retention_pct": retention_pct,
        "vram_peak_mib": poll.vram_peak_mib,
        "rss_peak_mib": ram_poll.rss_peak_mib,
        "vm_lck_peak_mib": ram_poll.vm_lck_peak_mib,
        "clocks_event_reasons": poll.clocks_event_reasons,
        "throttled": is_throttled(poll.clocks_event_reasons),
        "completion_tokens": 0,
        "expected_completion_tokens": 0,
        "token_count_mismatch": False,
        **_pipe_b_delta_fields(pb_delta),
    }


async def _run_scenario_6_batch(
    env: _EngineRunEnv,
    *,
    chat_model: str,
    sat_batch: int,
    suffix: str,
    nonce_base: int,
) -> list[dict[str, Any]]:
    idle_tok_s = await _measure_idle_chat_decode_tok_s(
        env, chat_model=chat_model, batch_size=sat_batch, nonce_base=nonce_base
    )
    cases: list[dict[str, Any]] = []
    embed_id = env.target.embed_model
    classify_id = env.target.classify_model
    rerank_model_id = env.target.rerank_model or embed_id

    if embed_id:
        embed_model_id = embed_id

        def make_embed_payload(nonce: int) -> dict[str, Any]:
            return build_embed_short_text_payload(embed_model_id, encoding_format="base64", nonce=nonce)

        cases.append(
            await _bench_coexist_probe(
                env,
                _CoexistProbeSpec(
                    case_id=f"coexist_p0_ultra_embed{suffix}",
                    path=_EMBEDDINGS_PATH,
                    make_payload=make_embed_payload,
                    override_url=env.target.embed_url,
                    is_short=True,
                ),
                _CoexistBatchCtx(
                    chat_model=chat_model,
                    sat_batch=sat_batch,
                    idle_decode_tok_s=idle_tok_s,
                    nonce_base=nonce_base + 1000,
                ),
            )
        )
    else:
        cases.append(
            _make_unsupported_case(
                f"coexist_p0_ultra_embed{suffix}",
                kind="coexist",
                reason="embed_model not configured",
            )
        )

    if classify_id:
        classify_model_id = classify_id

        def make_classify_payload(_nonce: int) -> dict[str, Any]:
            return build_classify_short_noul_payload(classify_model_id)

        cases.append(
            await _bench_coexist_probe(
                env,
                _CoexistProbeSpec(
                    case_id=f"coexist_p0_system1_classify{suffix}",
                    path="/v1/classify",
                    make_payload=make_classify_payload,
                    override_url=env.target.classify_url,
                    is_short=True,
                ),
                _CoexistBatchCtx(
                    chat_model=chat_model,
                    sat_batch=sat_batch,
                    idle_decode_tok_s=idle_tok_s,
                    nonce_base=nonce_base + 2000,
                ),
            )
        )
    else:
        cases.append(
            _make_unsupported_case(
                f"coexist_p0_system1_classify{suffix}",
                kind="coexist",
                reason="classify_model not configured",
            )
        )

    if rerank_model_id and classify_id:
        hybrid_rerank_id = rerank_model_id
        hybrid_classify_id = classify_id

        def make_rerank_payload(_nonce: int) -> dict[str, Any]:
            return build_rerank_payload(
                hybrid_rerank_id,
                mode="hybrid",
                dimensions=_SCENARIO_6_RERANK_DIM,
                top_n=_SCENARIO_6_RERANK_TOP_N,
                cross_encoder_model=hybrid_classify_id,
            )

        cases.append(
            await _bench_coexist_probe(
                env,
                _CoexistProbeSpec(
                    case_id=f"coexist_rerank_hybrid{suffix}",
                    path="/v1/rerank",
                    make_payload=make_rerank_payload,
                    override_url=env.target.embed_url,
                ),
                _CoexistBatchCtx(
                    chat_model=chat_model,
                    sat_batch=sat_batch,
                    idle_decode_tok_s=idle_tok_s,
                    nonce_base=nonce_base + 3000,
                ),
            )
        )
    else:
        cases.append(
            _make_unsupported_case(
                f"coexist_rerank_hybrid{suffix}",
                kind="coexist",
                reason="requires both embed_model and classify_model",
            )
        )
    return cases


async def _run_scenario_6_cases(env: _EngineRunEnv) -> list[dict[str, Any]]:
    chat_model = env.target.chat_model or env.target.model
    batches = env.plan.batches or (1,)
    cases: list[dict[str, Any]] = []
    for idx, sat_batch in enumerate(batches):
        suffix = "" if len(batches) == 1 else f"_b{sat_batch}"
        cases.extend(
            await _run_scenario_6_batch(
                env,
                chat_model=chat_model,
                sat_batch=sat_batch,
                suffix=suffix,
                nonce_base=100 + idx * 10_000,
            )
        )
    return cases


async def _run_parity_check(
    client: KeepAliveHttpClient,
    target: EngineTarget,
    *,
    decode_tokens: int,
) -> dict[str, Any]:
    chat_model = target.chat_model or target.model
    payload = _build_chat_payload_for_model(
        target,
        model_id=chat_model,
        content=_PARITY_PROMPT,
        max_tokens=min(decode_tokens, 64),
    )
    metrics = await client.stream_chat_completion(payload)
    digest = hashlib.sha256(metrics.content_text.encode("utf-8")).hexdigest()
    excerpt = " ".join(metrics.content_text.split())[:_PARITY_EXCERPT_CHARS]
    return {
        "prompt": _PARITY_PROMPT,
        "sha256": digest,
        "excerpt": excerpt,
        "completion_tokens": metrics.completion_tokens if metrics.completion_tokens > 0 else metrics.emitted_deltas,
        "finish_reason": metrics.finish_reason,
    }


def _should_run_chat_parity(target: EngineTarget, plan: _ResolvedRunPlan) -> bool:
    if plan.scenario_id != _SCENARIO_5_ID:
        return True
    return target.multimodal_vision or target.multimodal_audio or target.chat_model is not None


async def _execute_engine_plan(env: _EngineRunEnv) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if env.plan.scenario_id == _SCENARIO_3_ID:
        cases = await _run_scenario_3_cases(env)
    elif env.plan.scenario_id == _SCENARIO_5_ID:
        cases = await _run_scenario_5_cases(env)
    elif env.plan.scenario_id == _SCENARIO_6_ID:
        cases = await _run_scenario_6_cases(env)
    else:
        cases = []
        nonce_cursor = 100
        for prompt_len in env.plan.prefill_lens:
            cases.append(await _bench_prefill(env, prompt_len=prompt_len, nonce_base=nonce_cursor))
            nonce_cursor += 1000
        for batch_size in env.plan.batches:
            for corpus in env.plan.corpora:
                cases.append(await _bench_decode(env, batch_size=batch_size, corpus=corpus, nonce_base=nonce_cursor))
                nonce_cursor += 1000

    if _should_run_chat_parity(env.target, env.plan):
        parity = await _run_parity_check(env.client, env.target, decode_tokens=env.config.decode_tokens)
    else:
        parity = {
            "prompt": "",
            "sha256": "",
            "excerpt": "",
            "completion_tokens": 0,
            "finish_reason": None,
        }
    return cases, parity


def _spawn_engine_process(
    target: EngineTarget,
    stack: contextlib.ExitStack,
) -> tuple[subprocess.Popen[bytes], IO[bytes]]:
    child_env = {**os.environ, **target.env} if target.env else None
    stderr_file = stack.enter_context(tempfile.TemporaryFile())  # noqa: SIM115
    # Explicit user-configured server argv list (no shell).
    proc = subprocess.Popen(  # noqa: S603
        list(target.cmd),
        cwd=target.cwd,
        env=child_env,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
        start_new_session=True,
    )
    return proc, stderr_file


async def _run_single_engine(
    target: EngineTarget,
    config: CompeteConfig,
    plan: _ResolvedRunPlan,
    monitor: NvmlMonitor,
    *,
    idle_vram_mib: float,
) -> dict[str, Any]:
    if monitor.available:
        wait_for_clean_vram(
            monitor,
            max_used_mib=idle_vram_mib + config.vram_settle_tolerance_mib,
            timeout_s=config.vram_settle_timeout_s,
        )

    version = _capture_version(target)
    quality = _load_quality_report(target.quality_report_json)
    with contextlib.ExitStack() as stack:
        proc: subprocess.Popen[bytes] | None = None
        stderr_file: IO[bytes] | None = None
        try:
            if target.cmd:
                proc, stderr_file = await asyncio.to_thread(_spawn_engine_process, target, stack)
            await wait_for_health(
                target.url,
                health_url=target.health_url,
                api_key=target.api_key,
                proc=proc,
                stderr_file=stderr_file,
                timeout_s=target.startup_timeout_s,
            )

            pid = proc.pid if proc is not None else target.pid
            async with KeepAliveHttpClient(target.url, api_key=target.api_key, timeout_s=config.timeout_s) as client:
                env = _EngineRunEnv(client=client, monitor=monitor, target=target, config=config, plan=plan, pid=pid)
                cases, parity = await _execute_engine_plan(env)
        finally:
            if proc is not None:
                terminate_process(proc)
                if monitor.available:
                    wait_for_clean_vram(
                        monitor,
                        max_used_mib=idle_vram_mib + config.vram_settle_tolerance_mib,
                        timeout_s=config.vram_settle_timeout_s,
                    )

    combined_reasons = 0
    peak_vram_mib = 0.0
    peak_rss_mib = 0.0
    peak_vm_lck_mib = 0.0
    mismatched_cases: list[str] = []
    for case in cases:
        combined_reasons |= int(case["clocks_event_reasons"])
        peak_vram_mib = max(peak_vram_mib, float(case["vram_peak_mib"]))
        peak_rss_mib = max(peak_rss_mib, float(case.get("rss_peak_mib", 0.0)))
        peak_vm_lck_mib = max(peak_vm_lck_mib, float(case.get("vm_lck_peak_mib", 0.0)))
        if case["token_count_mismatch"]:
            mismatched_cases.append(str(case["id"]))

    return {
        "schema_version": 1,
        "scenario": plan.scenario_id,
        "name": target.name,
        "model": target.model,
        "model_family": (
            target.model_family or config.model_family or infer_model_family(target.model) or plan.default_model_family
        ),
        "quant_label": target.quant_label,
        "version": version,
        "url": target.url,
        "cmd": list(target.cmd),
        "throttled": is_throttled(combined_reasons),
        "clocks_event_reasons": combined_reasons,
        "vram_peak_mib": peak_vram_mib,
        "rss_peak_mib": peak_rss_mib,
        "vm_lck_peak_mib": peak_vm_lck_mib,
        "token_count_mismatches": mismatched_cases,
        "quality": quality,
        "parity": parity,
        "cases": cases,
    }


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def _fmt_ratio(numerator: float | None, denominator: float | None) -> str:
    if numerator is None or denominator is None or denominator <= 0.0:
        return "-"
    return f"{numerator / denominator:.2f}\u00d7"


def _fmt_quality(quality: dict[str, Any] | None) -> str:
    if not isinstance(quality, dict):
        return "-"
    parts: list[str] = []
    fsa = quality.get("forced_score_mean_abs_nats")
    if isinstance(fsa, (int, float)):
        parts.append(f"fsa={fsa:.4f} nats")
    ppl = quality.get("got_ppl")
    if isinstance(ppl, (int, float)):
        parts.append(f"ppl={ppl:.3f}")
    if quality.get("passed") is False:
        parts.append("FAIL")
    return ", ".join(parts) if parts else "-"


def _select_ratio_pair(
    reports: list[dict[str, Any]],
    baseline_engine: str | None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if len(reports) < _MIN_ENGINES_FOR_RATIO:
        return None
    if baseline_engine is not None:
        ref = next((r for r in reports if r["name"] == baseline_engine), None)
        primary = next((r for r in reports if r["name"] != baseline_engine), None)
        if ref is not None and primary is not None:
            return primary, ref
    return reports[0], reports[1]


def _collect_case_ids(reports: list[dict[str, Any]]) -> list[str]:
    case_ids: list[str] = []
    for report in reports:
        for case in report["cases"]:
            cid = str(case["id"])
            if cid not in case_ids:
                case_ids.append(cid)
    return case_ids


def _detect_report_features(reports: list[dict[str, Any]]) -> tuple[bool, bool]:
    has_spec = False
    has_moe = False
    for report in reports:
        for case in report["cases"]:
            if case.get("mean_accepted_per_step") is not None:
                has_spec = True
            if case.get("moe_gpu_pct") is not None:
                has_moe = True
    return has_spec, has_moe


def _format_per_case_row(
    cid: str,
    engine_name: str,
    case: dict[str, Any],
    *,
    has_spec: bool,
    has_moe: bool,
) -> str:
    itl_col = f"{case['itl_p50_ms']:.2f} / {case['itl_p95_ms']:.2f}" if case["itl_p50_ms"] is not None else "-"
    mbu_col = f"{case['mbu_pct']:.1f}%" if case["mbu_pct"] is not None else "-"
    ram_val = case.get("rss_peak_mib")
    ram_col = f"{float(ram_val):.1f}" if isinstance(ram_val, (int, float)) else "-"
    tok_col = str(case["completion_tokens"])
    if case["token_count_mismatch"]:
        tok_col = f"{tok_col} (!= {case['expected_completion_tokens']})"
    cols = [
        cid,
        engine_name,
        _fmt_num(case["tok_s_p50"]),
        _fmt_num(case["ttft_p50_ms"]),
        itl_col,
        mbu_col,
        f"{case['vram_peak_mib']:.1f}",
        ram_col,
    ]
    if has_spec:
        cols.append(_fmt_num(case.get("mean_accepted_per_step")))
        cols.append(_fmt_num(case.get("drafter_ms_per_step")))
    if has_moe:
        gpu_pct = case.get("moe_gpu_pct")
        cpu_pct = case.get("moe_cpu_pct")
        moe_col = f"{gpu_pct:.1f}% / {cpu_pct:.1f}%" if gpu_pct is not None and cpu_pct is not None else "-"
        cols.append(moe_col)
    cols.append(tok_col)
    return "| " + " | ".join(cols) + " |"


def _render_per_case_section(
    reports: list[dict[str, Any]],
    case_ids: list[str],
    by_engine: dict[str, dict[str, dict[str, Any]]],
    *,
    has_spec: bool,
    has_moe: bool,
) -> list[str]:
    headers = [
        "Case",
        "Engine",
        "tok/s (p50)",
        "TTFT p50 (ms)",
        "ITL p50 / p95 (ms)",
        "MBU%",
        _COL_VRAM_MIB,
        _COL_RAM_MIB,
    ]
    aligns = [":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:"]
    if has_spec:
        headers.extend(["\u03c4 (tok/step)", "Drafter (ms)"])
        aligns.extend(["---:", "---:"])
    if has_moe:
        headers.append("MoE GPU/CPU%")
        aligns.append("---:")
    headers.append("Tokens")
    aligns.append(":---:")

    lines = [
        "### Per-Case Metrics",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for cid in case_ids:
        for report in reports:
            case = by_engine[str(report["name"])].get(cid)
            if case is None:
                continue
            lines.append(_format_per_case_row(cid, str(report["name"]), case, has_spec=has_spec, has_moe=has_moe))
    lines.append("")
    return lines


def _render_ratio_section(
    primary: dict[str, Any],
    reference: dict[str, Any],
    case_ids: list[str],
    by_engine: dict[str, dict[str, dict[str, Any]]],
    *,
    has_spec: bool,
) -> list[str]:
    p_name = str(primary["name"])
    r_name = str(reference["name"])
    headers = [
        "Case",
        f"tok/s ({p_name}/{r_name})",
        f"TTFT ({r_name}/{p_name})",
        f"ITL p50 ({r_name}/{p_name})",
        f"ITL p95 ({r_name}/{p_name})",
        f"VRAM ({p_name}/{r_name})",
        f"RAM ({p_name}/{r_name})",
    ]
    aligns = [":---", "---:", "---:", "---:", "---:", "---:", "---:"]
    if has_spec:
        headers.append(f"\u03c4 ({p_name}/{r_name})")
        aligns.append("---:")

    lines = [
        f"### Speedup Ratios (`{p_name}` vs `{r_name}`)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for cid in case_ids:
        p_case = by_engine[p_name].get(cid)
        r_case = by_engine[r_name].get(cid)
        if p_case is None or r_case is None:
            continue
        cols = [
            cid,
            _fmt_ratio(p_case["tok_s_p50"], r_case["tok_s_p50"]),
            _fmt_ratio(r_case["ttft_p50_ms"], p_case["ttft_p50_ms"]),
            _fmt_ratio(r_case["itl_p50_ms"], p_case["itl_p50_ms"]),
            _fmt_ratio(r_case.get("itl_p95_ms"), p_case.get("itl_p95_ms")),
            _fmt_ratio(p_case["vram_peak_mib"], r_case["vram_peak_mib"]),
            _fmt_ratio(p_case.get("rss_peak_mib"), r_case.get("rss_peak_mib")),
        ]
        if has_spec:
            cols.append(_fmt_ratio(p_case.get("mean_accepted_per_step"), r_case.get("mean_accepted_per_step")))
        lines.append("| " + " | ".join(cols) + " |")
    lines.append("")
    return lines


def _format_case_status(case: dict[str, Any]) -> str:
    status = str(case.get("status", "ok"))
    reason = case.get("reason")
    if status in ("unsupported", "refused") and isinstance(reason, str) and reason:
        return f"{status} ({reason})"
    return status


def _format_context_len(prompt_len: int) -> str:
    if prompt_len >= _KIB and prompt_len % _KIB == 0:
        return f"{prompt_len // _KIB}K"
    return str(prompt_len)


def _collect_scenario_3_lengths(reports: list[dict[str, Any]]) -> list[int]:
    lengths: list[int] = []
    for report in reports:
        for case in report["cases"]:
            raw_len = case.get("prompt_len")
            if isinstance(raw_len, int) and not isinstance(raw_len, bool) and raw_len not in lengths:
                lengths.append(raw_len)
    return lengths


def _format_scenario_3_warm_cols(
    cold: dict[str, Any],
    warm: dict[str, Any] | None,
) -> tuple[str, str, dict[str, Any]]:
    if warm is None:
        return "-", "-", cold
    if warm.get("status") != "ok":
        return _format_case_status(warm), "-", cold
    warm_ttft = _fmt_num(warm.get("ttft_p50_ms"))
    speedup = warm.get("warm_ttft_speedup")
    speedup_col = (
        f"{float(speedup):.2f}\u00d7"
        if isinstance(speedup, (int, float))
        else _fmt_ratio(cold.get("ttft_p50_ms"), warm.get("ttft_p50_ms"))
    )
    return warm_ttft, speedup_col, warm


def _format_scenario_3_row(
    engine_name: str,
    prompt_len: int,
    cold: dict[str, Any] | None,
    warm: dict[str, Any] | None,
) -> str:
    ctx_label = _format_context_len(prompt_len)
    if cold is None or cold.get("status") != "ok":
        status_cell = _format_case_status(cold) if cold is not None else "-"
        return "| " + " | ".join([engine_name, ctx_label, status_cell, "-", "-", "-", "-", "-", "-"]) + " |"

    cold_ttft = _fmt_num(cold.get("ttft_p50_ms"))
    warm_ttft, speedup_col, active = _format_scenario_3_warm_cols(cold, warm)
    itl50 = active.get("itl_p50_ms")
    itl95 = active.get("itl_p95_ms")
    itl_col = f"{float(itl50):.2f} / {float(itl95):.2f}" if itl50 is not None and itl95 is not None else "-"
    deep_tok_s = _fmt_num(active.get("tok_s_p50"))
    warm_src = warm or {}
    vram_mib = max(float(cold.get("vram_peak_mib", 0.0)), float(warm_src.get("vram_peak_mib", 0.0)))
    ram_mib = max(float(cold.get("rss_peak_mib", 0.0)), float(warm_src.get("rss_peak_mib", 0.0)))
    cols = [
        engine_name,
        ctx_label,
        cold_ttft,
        warm_ttft,
        speedup_col,
        itl_col,
        deep_tok_s,
        f"{vram_mib:.1f}",
        f"{ram_mib:.1f}",
    ]
    return "| " + " | ".join(cols) + " |"


def _render_scenario_3_sections(
    reports: list[dict[str, Any]],
    case_ids: list[str],
    by_engine: dict[str, dict[str, dict[str, Any]]],
    ratio_pair: tuple[dict[str, Any], dict[str, Any]] | None,
) -> list[str]:
    headers = (
        "Engine",
        "Context",
        "Cold TTFT (ms)",
        "Warm TTFT (ms)",
        "Cache Speedup",
        "Deep ITL p50/p95 (ms)",
        "Deep tok/s",
        _COL_VRAM_MIB,
        _COL_RAM_MIB,
    )
    aligns = (":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:")
    lines = [
        "### Long Context & Prefix Cache Metrics",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for prompt_len in _collect_scenario_3_lengths(reports):
        cold_id = f"pp{prompt_len}_cold"
        warm_id = f"pp{prompt_len}_warm_prefix_hit"
        for report in reports:
            eng = str(report["name"])
            cold = by_engine[eng].get(cold_id)
            warm = by_engine[eng].get(warm_id)
            if cold is None and warm is None:
                continue
            lines.append(_format_scenario_3_row(eng, prompt_len, cold, warm))
    lines.append("")
    if ratio_pair is not None:
        lines.extend(_render_ok_ratio_section(ratio_pair, case_ids, by_engine, _SCENARIO_3_RATIO_COLUMNS))
    return lines


@dataclass(frozen=True)
class _RatioColumn:
    label: str
    key: str
    ref_over_primary: bool = False


@dataclass(frozen=True)
class _ScenarioTableSpec:
    heading: str
    headers: tuple[str, ...]
    aligns: tuple[str, ...]
    format_row: Callable[[str, str, dict[str, Any]], str]
    ratio_columns: tuple[_RatioColumn, ...]


_SCENARIO_3_RATIO_COLUMNS: tuple[_RatioColumn, ...] = (
    _RatioColumn("TTFT", "ttft_p50_ms", ref_over_primary=True),
    _RatioColumn("Deep tok/s", "tok_s_p50"),
    _RatioColumn("Deep ITL p50", "itl_p50_ms", ref_over_primary=True),
    _RatioColumn("VRAM", "vram_peak_mib"),
    _RatioColumn("RAM", "rss_peak_mib"),
)

_SCENARIO_5_RATIO_COLUMNS: tuple[_RatioColumn, ...] = (
    _RatioColumn("TTFT", "ttft_p50_ms", ref_over_primary=True),
    _RatioColumn("E2E", "e2e_p50_ms", ref_over_primary=True),
    _RatioColumn("tok/s", "tok_s_p50"),
    _RatioColumn("VRAM", "vram_peak_mib"),
    _RatioColumn("RAM", "rss_peak_mib"),
)

_SCENARIO_6_RATIO_COLUMNS: tuple[_RatioColumn, ...] = (
    _RatioColumn("p50", "p50_ms", ref_over_primary=True),
    _RatioColumn("p95", "p95_ms", ref_over_primary=True),
    _RatioColumn("Retention", "decode_retention_pct"),
    _RatioColumn("VRAM", "vram_peak_mib"),
    _RatioColumn("RAM", "rss_peak_mib"),
)


def _format_scenario_5_row(cid: str, engine_name: str, case: dict[str, Any]) -> str:
    status = _format_case_status(case)
    if case.get("status") != "ok":
        cols = [cid, engine_name, status, "-", "-", "-", "-", "-"]
        return "| " + " | ".join(cols) + " |"
    e2e_col = (
        f"{case['e2e_p50_ms']:.2f} / {case['e2e_p95_ms']:.2f}"
        if case.get("e2e_p50_ms") is not None and case.get("e2e_p95_ms") is not None
        else "-"
    )
    cols = [
        cid,
        engine_name,
        status,
        _fmt_num(case.get("ttft_p50_ms")),
        _fmt_num(case.get("tok_s_p50")),
        e2e_col,
        f"{float(case['vram_peak_mib']):.1f}",
        f"{float(case.get('rss_peak_mib', 0.0)):.1f}",
    ]
    return "| " + " | ".join(cols) + " |"


def _format_scenario_6_row(cid: str, engine_name: str, case: dict[str, Any]) -> str:
    status = _format_case_status(case)
    if case.get("status") == "unsupported":
        cols = [cid, engine_name, status, "-", "-", "-", "-", "-", "-", "-", "-"]
        return "| " + " | ".join(cols) + " |"
    idle_val = case.get("pipe_a_idle_decode_tok_s")
    sat_val = case.get("pipe_a_decode_tok_s")
    pipe_a_col = (
        f"{float(idle_val):.1f} -> {float(sat_val):.1f}"
        if isinstance(idle_val, (int, float)) and isinstance(sat_val, (int, float))
        else "-"
    )
    ret_val = case.get("decode_retention_pct")
    ret_col = f"{float(ret_val):.1f}%" if isinstance(ret_val, (int, float)) else "-"
    cols = [
        cid,
        engine_name,
        status,
        _fmt_num(case.get("p50_ms")),
        _fmt_num(case.get("p95_ms")),
        _fmt_num(case.get("max_ms")),
        str(int(case.get("http_503_count", 0))),
        pipe_a_col,
        ret_col,
        f"{float(case['vram_peak_mib']):.1f}",
        f"{float(case.get('rss_peak_mib', 0.0)):.1f}",
    ]
    return "| " + " | ".join(cols) + " |"


_SCENARIO_5_TABLE_SPEC = _ScenarioTableSpec(
    heading="### Per-Case Multimodal Metrics",
    headers=(
        "Case",
        "Engine",
        "Status",
        "TTFT p50 (ms)",
        "Decode tok/s",
        "E2E p50 / p95 (ms)",
        _COL_VRAM_MIB,
        _COL_RAM_MIB,
    ),
    aligns=(":---", ":---", ":---", "---:", "---:", "---:", "---:", "---:"),
    format_row=_format_scenario_5_row,
    ratio_columns=_SCENARIO_5_RATIO_COLUMNS,
)

_SCENARIO_6_TABLE_SPEC = _ScenarioTableSpec(
    heading="### Per-Case Coexistence Metrics",
    headers=(
        "Case",
        "Engine",
        "Status",
        "p50 (ms)",
        "p95 (ms)",
        "max (ms)",
        "503s",
        "Pipe A tok/s (idle -> sat)",
        "Retention%",
        _COL_VRAM_MIB,
        _COL_RAM_MIB,
    ),
    aligns=(":---", ":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"),
    format_row=_format_scenario_6_row,
    ratio_columns=_SCENARIO_6_RATIO_COLUMNS,
)


def _render_ok_ratio_section(
    ratio_pair: tuple[dict[str, Any], dict[str, Any]],
    case_ids: list[str],
    by_engine: dict[str, dict[str, dict[str, Any]]],
    columns: tuple[_RatioColumn, ...],
) -> list[str]:
    p_name = str(ratio_pair[0]["name"])
    r_name = str(ratio_pair[1]["name"])
    headers = [
        "Case",
        *(
            f"{col.label} ({r_name}/{p_name})" if col.ref_over_primary else f"{col.label} ({p_name}/{r_name})"
            for col in columns
        ),
    ]
    aligns = [":---", *("---:" for _ in columns)]
    lines = [
        f"### Speedup Ratios (`{p_name}` vs `{r_name}`)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for cid in case_ids:
        p_case = by_engine[p_name].get(cid)
        r_case = by_engine[r_name].get(cid)
        if p_case is None or r_case is None or p_case.get("status") != "ok" or r_case.get("status") != "ok":
            continue
        r_cols = [
            cid,
            *(
                _fmt_ratio(r_case.get(col.key), p_case.get(col.key))
                if col.ref_over_primary
                else _fmt_ratio(p_case.get(col.key), r_case.get(col.key))
                for col in columns
            ),
        ]
        lines.append("| " + " | ".join(r_cols) + " |")
    lines.append("")
    return lines


def _render_scenario_sections(
    spec: _ScenarioTableSpec,
    reports: list[dict[str, Any]],
    case_ids: list[str],
    by_engine: dict[str, dict[str, dict[str, Any]]],
    ratio_pair: tuple[dict[str, Any], dict[str, Any]] | None,
) -> list[str]:
    lines = [
        spec.heading,
        "",
        "| " + " | ".join(spec.headers) + " |",
        "| " + " | ".join(spec.aligns) + " |",
    ]
    for cid in case_ids:
        for report in reports:
            case = by_engine[str(report["name"])].get(cid)
            if case is None:
                continue
            lines.append(spec.format_row(cid, str(report["name"]), case))
    lines.append("")
    if ratio_pair is not None:
        lines.extend(_render_ok_ratio_section(ratio_pair, case_ids, by_engine, spec.ratio_columns))
    return lines


def _format_engine_summary_row(report: dict[str, Any]) -> str:
    sha_short = str(report.get("parity", {}).get("sha256", ""))[:12] or "-"
    rss_val = report.get("rss_peak_mib")
    rss_col = f"{float(rss_val):.1f}" if isinstance(rss_val, (int, float)) else "-"
    return (
        f"| {report['name']} | {report['model']} | {report['quant_label'] or '-'} | "
        f"{report['version']} | {report['vram_peak_mib']:.1f} | {rss_col} | "
        f"{_fmt_quality(report.get('quality'))} | "
        f"{'YES' if report['throttled'] else 'no'} | `{sha_short}` |"
    )


def render_comparison_markdown(
    reports: list[dict[str, Any]],
    *,
    baseline_engine: str | None = None,
) -> str:
    """Render comparative Markdown summary with speedup/ratio columns, RAM, tau, and quality details."""
    scenario_id = str(reports[0].get("scenario", "scenario_1_dense_non_mtp")) if reports else "scenario_1_dense_non_mtp"
    title = _SCENARIO_TITLES.get(scenario_id, scenario_id)
    lines = [
        f"## Competitive Comparison \u2014 {title}",
        "",
        "### Engines",
        "",
        (
            "| Engine | Model | Quant | Version | Peak VRAM (MiB) | Peak RAM (MiB) | "
            "Quality | Throttled | Parity SHA-256 (12) |"
        ),
        "| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :---: | :--- |",
    ]
    lines.extend(_format_engine_summary_row(report) for report in reports)
    lines.append("")

    case_ids = _collect_case_ids(reports)
    by_engine: dict[str, dict[str, dict[str, Any]]] = {
        str(r["name"]): {str(c["id"]): c for c in r["cases"]} for r in reports
    }
    ratio_pair = _select_ratio_pair(reports, baseline_engine)

    if scenario_id == _SCENARIO_3_ID:
        lines.extend(_render_scenario_3_sections(reports, case_ids, by_engine, ratio_pair))
    elif scenario_id == _SCENARIO_5_ID:
        lines.extend(_render_scenario_sections(_SCENARIO_5_TABLE_SPEC, reports, case_ids, by_engine, ratio_pair))
    elif scenario_id == _SCENARIO_6_ID:
        lines.extend(_render_scenario_sections(_SCENARIO_6_TABLE_SPEC, reports, case_ids, by_engine, ratio_pair))
    else:
        has_spec, has_moe = _detect_report_features(reports)
        lines.extend(_render_per_case_section(reports, case_ids, by_engine, has_spec=has_spec, has_moe=has_moe))
        if ratio_pair is not None:
            lines.extend(_render_ratio_section(ratio_pair[0], ratio_pair[1], case_ids, by_engine, has_spec=has_spec))

    parity_lines = [
        f"- **{report['name']}** (`{str(report.get('parity', {}).get('sha256', ''))[:16]}`): "
        f"{report.get('parity', {}).get('excerpt', '')}"
        for report in reports
        if report.get("parity", {}).get("sha256") or report.get("parity", {}).get("excerpt")
    ]
    if parity_lines:
        lines.extend(["### Output Parity Excerpts", "", *parity_lines])

    return "\n".join(lines) + "\n"


def _slugify_filename(name: str) -> str:
    slug = _SLUG_RE.sub("_", name).strip("._-")
    return slug or "engine"


def _validate_compete_config(config: CompeteConfig) -> _ResolvedRunPlan:
    if not config.engines:
        raise ValueError("at least one engine must be specified via --config or --engine")
    if config.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if config.passes < 1:
        raise ValueError("--passes must be >= 1")
    if config.decode_tokens < 1:
        raise ValueError("--decode-tokens must be >= 1")
    if config.model_family is not None and config.model_family not in MODEL_FOOTPRINT_SPECS:
        valid = ", ".join(sorted(MODEL_FOOTPRINT_SPECS))
        raise ValueError(f"unsupported --model-family {config.model_family!r} (expected one of: {valid})")
    return resolve_scenario_plan(config)


def _write_compete_outputs(
    config: CompeteConfig,
    plan: _ResolvedRunPlan,
    reports: list[dict[str, Any]],
    markdown: str,
) -> None:
    if config.out_dir is not None:
        config.out_dir.mkdir(parents=True, exist_ok=True)
        for report in reports:
            out_file = config.out_dir / f"{_slugify_filename(str(report['name']))}.json"
            out_file.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        summary_file = config.out_dir / "summary.json"
        summary_file.write_text(
            json.dumps(
                {"schema_version": 1, "scenario": plan.scenario_id, "engines": reports},
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
    if config.markdown_out is not None:
        config.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        config.markdown_out.write_text(markdown, encoding="utf-8")


async def run_compete_async(
    config: CompeteConfig,
    *,
    monitor: NvmlMonitor | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run all configured engines sequentially and emit JSON reports + Markdown comparison."""
    plan = _validate_compete_config(config)
    owned_monitor = monitor is None
    if monitor is None:
        monitor = (
            NvmlMonitor.try_open(library_path="__disabled__")
            if config.no_nvml
            else NvmlMonitor.try_open(device_index=config.device_index)
        )

    try:
        idle_vram_mib = monitor.read_snapshot().vram_used_mib if monitor.available else 0.0
        reports = [
            await _run_single_engine(target, config, plan, monitor, idle_vram_mib=idle_vram_mib)
            for target in config.engines
        ]
    finally:
        if owned_monitor:
            monitor.close()

    markdown = render_comparison_markdown(reports, baseline_engine=config.baseline_engine)
    _write_compete_outputs(config, plan, reports, markdown)
    return reports, markdown


def _resolve_gddr7_bw_gbs(
    explicit_bw: float | None,
    l2_baseline_path: Path | None,
    build_dir: Path,
    *,
    no_probe: bool,
) -> float:
    if explicit_bw is not None:
        return explicit_bw
    if l2_baseline_path is not None:
        doc = load_json(l2_baseline_path)
        roofline = doc.get("prober_roofline")
        if isinstance(roofline, dict) and isinstance(roofline.get("gddr7_bw_gbs"), (int, float)):
            return float(roofline["gddr7_bw_gbs"])
    if not no_probe:
        probe_bin = build_dir / "warp-probe"
        if probe_bin.is_file():
            probe_doc = run_warp_probe(probe_bin)
            roofline = probe_doc.get("prober_roofline")
            if isinstance(roofline, dict) and isinstance(roofline.get("gddr7_bw_gbs"), (int, float)):
                return float(roofline["gddr7_bw_gbs"])
    return 0.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-scenario config-driven OpenAI HTTP/SSE competitive comparator (compete_v1)."
    )
    parser.add_argument(
        "--config",
        "--engines-config",
        dest="config",
        type=Path,
        default=None,
        help="JSON config describing scenario and engine targets.",
    )
    parser.add_argument(
        "--engine",
        action="append",
        default=[],
        help="Engine target as JSON object or key=value CSV (repeatable).",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=tuple(SCENARIO_SPECS),
        default=None,
        help=(
            "Benchmark scenario preset: 1 (dense 12B), 1_mtp (dense 12B prose+code), "
            "2 (MoE 26B-A4B / Qwen4 35B-A3B DFlash 2), 3 (long context 32K/128K & prefix cache), "
            "5 (E2E multimodal), or 6 (coexistence P0-Ultra / P0-System1)."
        ),
    )
    parser.add_argument(
        "--include-speculative",
        action="store_true",
        help="For --scenario 1, also run realistic prose & code speculative cases alongside default decode.",
    )
    parser.add_argument(
        "--prefill-lens",
        type=str,
        default=None,
        help="Comma-separated prefill prompt lengths (overrides scenario default; empty string disables prefill).",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=None,
        help=f"Decode generation token count (default: {DEFAULT_DECODE_TOKENS}).",
    )
    parser.add_argument(
        "--batches",
        type=str,
        default=None,
        help="Comma-separated decode concurrency batch sizes (overrides scenario default; empty disables decode).",
    )
    parser.add_argument(
        "--corpora",
        type=str,
        default=None,
        help=f"Comma-separated decode corpora override (valid: {', '.join(VALID_CORPORA)}).",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup passes per case (default: 1).")
    parser.add_argument("--passes", type=int, default=5, help="Measured passes per case (default: 5).")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request timeout in seconds.")
    parser.add_argument("--baseline-engine", type=str, default=None, help="Reference engine name for speedup ratios.")
    parser.add_argument("--gddr7-bw-gbs", type=float, default=None, help="Empirical GDDR7 bandwidth (GB/s) for MBU%%.")
    parser.add_argument("--l2-baseline", type=Path, default=None, help="L2 baseline JSON supplying GDDR7 roofline.")
    parser.add_argument(
        "--build",
        type=Path,
        default=REPO_ROOT / "build",
        help="CMake build dir containing warp-probe.",
    )
    parser.add_argument("--no-probe", action="store_true", help="Skip warp-probe lookup for GDDR7 bandwidth.")
    parser.add_argument(
        "--model-family",
        type=str,
        choices=tuple(sorted(MODEL_FOOTPRINT_SPECS)),
        default=None,
        help="Model family for MBU%% active-weight/KV footprint lookup.",
    )
    parser.add_argument("--active-weight-bytes", type=int, default=None, help="Override active weight bytes for MBU%%.")
    parser.add_argument("--device", type=int, default=0, help="GPU device index for NVML (default: 0).")
    parser.add_argument("--no-nvml", action="store_true", help="Disable NVML telemetry/VRAM settling.")
    parser.add_argument(
        "--vram-settle-tolerance-mib",
        type=float,
        default=256.0,
        help="Allowed idle VRAM headroom above baseline between sequential engines.",
    )
    parser.add_argument("--vram-settle-timeout", type=float, default=15.0, help="Seconds to wait for VRAM release.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for per-engine JSON reports.")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional path for Markdown comparison table.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any engine was throttled or had completion token mismatches.",
    )
    return parser


def _parse_optional_int_list(raw: object, name: str) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, list) and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in raw):
        return tuple(raw)
    raise ValueError(f"config '{name}' must be a list of positive integers")


def _collect_cli_engines(args: argparse.Namespace) -> tuple[dict[str, Any], tuple[EngineTarget, ...]]:
    cfg_meta: dict[str, Any] = {}
    engines: list[EngineTarget] = []
    if args.config is not None:
        cfg_meta, cfg_engines = _load_config_payload(args.config)
        engines.extend(cfg_engines)
    engines.extend(parse_engine_cli_spec(spec) for spec in args.engine)
    if not engines:
        raise ValueError(
            f"no engines provided; pass --config <path.json> or --engine name=warp,model={DEFAULT_L2_MODEL_ID},url=..."
        )
    if len({e.name for e in engines}) != len(engines):
        raise ValueError("duplicate engine names across --config / --engine inputs")
    return cfg_meta, tuple(engines)


def _resolve_int_list_arg(
    cli_raw: str | None,
    flag: str,
    cfg_meta: dict[str, Any],
    key: str,
) -> tuple[int, ...] | None:
    if cli_raw is not None:
        return _parse_int_csv(cli_raw, flag)
    return _parse_optional_int_list(cfg_meta.get(key), key)


def _resolve_str_arg(cli_val: str | None, cfg_meta: dict[str, Any], key: str) -> str | None:
    if cli_val:
        return cli_val
    meta_val = cfg_meta.get(key)
    return str(meta_val) if isinstance(meta_val, str) else None


def _resolve_active_weight_bytes_arg(cli_val: int | None, cfg_meta: dict[str, Any]) -> int | None:
    if cli_val is not None:
        return cli_val
    meta_val = cfg_meta.get("active_weight_bytes_per_token")
    return int(meta_val) if isinstance(meta_val, int) and not isinstance(meta_val, bool) else None


def _build_compete_config_from_args(args: argparse.Namespace) -> CompeteConfig:
    cfg_meta, engines = _collect_cli_engines(args)
    scenario = args.scenario or str(cfg_meta.get("scenario", "1"))
    include_spec = bool(args.include_speculative or cfg_meta.get("include_speculative", False))
    corpora = _parse_corpora_csv(args.corpora) if args.corpora is not None else None
    default_decode = (
        SCENARIO_SPECS[scenario].default_decode_tokens if scenario in SCENARIO_SPECS else DEFAULT_DECODE_TOKENS
    )
    decode_tokens = (
        args.decode_tokens if args.decode_tokens is not None else int(cfg_meta.get("decode_tokens", default_decode))
    )
    gddr7_bw_gbs = _resolve_gddr7_bw_gbs(
        args.gddr7_bw_gbs,
        args.l2_baseline,
        args.build,
        no_probe=args.no_probe,
    )
    return CompeteConfig(
        engines=engines,
        scenario=scenario,
        include_speculative=include_spec,
        prefill_lens=_resolve_int_list_arg(args.prefill_lens, "prefill-lens", cfg_meta, "prefill_lens"),
        decode_tokens=decode_tokens,
        batches=_resolve_int_list_arg(args.batches, "batches", cfg_meta, "batches"),
        corpora=corpora,
        warmup=args.warmup,
        passes=args.passes,
        timeout_s=args.timeout,
        baseline_engine=_resolve_str_arg(args.baseline_engine, cfg_meta, "baseline_engine"),
        gddr7_bw_gbs=gddr7_bw_gbs,
        model_family=_resolve_str_arg(args.model_family, cfg_meta, "model_family"),
        active_weight_bytes=_resolve_active_weight_bytes_arg(args.active_weight_bytes, cfg_meta),
        device_index=args.device,
        no_nvml=args.no_nvml,
        vram_settle_tolerance_mib=args.vram_settle_tolerance_mib,
        vram_settle_timeout_s=args.vram_settle_timeout,
        out_dir=args.out_dir,
        markdown_out=args.markdown_out,
        strict=args.strict,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = _build_compete_config_from_args(args)
        reports, markdown = asyncio.run(run_compete_async(config))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(markdown, end="")
    if config.strict:
        for report in reports:
            if report["throttled"] or report["token_count_mismatches"]:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
