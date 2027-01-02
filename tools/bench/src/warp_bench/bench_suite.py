"""Smart Warp benchmark suite runner (check / update)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from warp_bench.bench_diff import is_schema_v1, load_json

REPO_ROOT = Path(__file__).resolve().parents[4]
BENCH_DIFF_SCRIPT = Path(__file__).resolve().with_name("bench_diff.py")
BENCH_SERVE_SCRIPT = Path(__file__).resolve().with_name("bench_serve.py")
DEFAULT_IMAGE_DSP_BIN = REPO_ROOT / "target" / "release" / "bench_image_dsp"
DEFAULT_AUDIO_DSP_BIN = REPO_ROOT / "target" / "release" / "bench_audio_dsp"
DEFAULT_QWEN4_TOKENIZER_BIN = REPO_ROOT / "target" / "release" / "bench_qwen4_tokenizer"
MODEL_INDEPENDENT_SUITES = ("prober", "vmm", "attn", "gdn", "moe_gpu", "moe_cpu", "qwen4_prims")
DEFAULT_L2_MODEL_ID = "gemma4:12b-it-qat"
QWEN4_MODEL_ID = "qwen4:35b-a3b"
EMBEDDING_GEMMA2_MODEL_ID = "embeddinggemma-2:latest"


@dataclass(frozen=True)
class ModelBenchSpec:
    slug: str
    gemm_suite: str | None = None
    vision_suite: str | None = None
    vision_section: str | None = None
    drafter_suite: str | None = None
    drafter_section: str | None = None
    l2_baseline: str | None = None
    l3_baseline: str | None = None
    l3_server_args: tuple[str, ...] = ()
    include_gemm_ref: bool = True


MODEL_BENCH_SPECS: dict[str, ModelBenchSpec] = {
    "gemma4:12b-it-qat": ModelBenchSpec(
        slug="gemma4_12b",
        gemm_suite="gemm_int4",
        vision_suite="unified_embedder",
        vision_section="gemma4_unified",
        l2_baseline="l2_gemma4_12b.json",
        l3_baseline="l3_gemma4_12b.json",
        # All chat L3 cases use unique cold-nonce prompts without an HTTP cache-clear endpoint;
        # disable prefix caching so dead nonces do not accumulate across cases, and disable
        # speculative decoding so a bundled drafter/mtp section does not regress v0.1 VRAM by +346 MiB.
        l3_server_args=("--disable-prefix-cache", "--speculative", "disabled"),
    ),
    "gemma4:26b-a4b-it-qat": ModelBenchSpec(
        slug="gemma4_26b",
        vision_suite="vision",
        vision_section="vision",
        l2_baseline="l2_gemma4_26b.json",
        l3_baseline="l3_gemma4_26b.json",
        # Match bench_l2.cu's kL2Gemma26bMaxBatch = 2 so KV headroom goes to VA_MoE hot experts.
        l3_server_args=("--disable-prefix-cache", "--max-batch", "2"),
    ),
    "pplx-decider:4b": ModelBenchSpec(
        slug="pplx_decider_4b",
        gemm_suite="gemm_sm120a",
        l2_baseline="l2_pplx_decider_4b.json",
        l3_baseline="l3_pplx_decider_4b.json",
    ),
    EMBEDDING_GEMMA2_MODEL_ID: ModelBenchSpec(
        slug="embeddinggemma_2",
        vision_suite="embgemma2_encoders",
        vision_section="vision",
        l2_baseline="l2_embeddinggemma_2.json",
        l3_baseline="l3_embeddinggemma_2.json",
        include_gemm_ref=False,
    ),
    "qwen4:35b-a3b": ModelBenchSpec(
        slug="qwen4_35b_a3b",
        vision_suite="qwen_vit",
        vision_section="vision",
        drafter_suite="dflash2",
        drafter_section="drafter/dflash2",
        l2_baseline="l2_qwen4_35b_a3b.json",
        l3_baseline="l3_qwen4_35b_a3b.json",
        # Run with default --speculative auto (auto-enabling DFlash 2 when drafter/dflash2 is
        # present) and --max-batch 2 (matching bench_l2.cu's dflash2_batch = 2 and fitting
        # qwen4:35b-a3b + DFlash 2 + embeddinggemma-2 coexistence cleanly inside 16 GB VRAM /
        # 32 GB RAM) while keeping prefix caching enabled for l3_qwen4_prefix_cached_ttft_ms.
        l3_server_args=("--max-batch", "2"),
        include_gemm_ref=True,
    ),
}
_MODEL_ID_ALIASES: dict[str, str] = {
    "embeddinggemma-2": EMBEDDING_GEMMA2_MODEL_ID,
}


def _normalize_model_id(model_id: str) -> str:
    return _MODEL_ID_ALIASES.get(model_id, model_id)


def _lookup_model_spec(model_id: str) -> ModelBenchSpec | None:
    return MODEL_BENCH_SPECS.get(_normalize_model_id(model_id))


MODEL_GEMM_SUITES: frozenset[str] = frozenset(
    spec.gemm_suite for spec in MODEL_BENCH_SPECS.values() if spec.gemm_suite is not None
)
MODEL_VISION_SUITES: frozenset[str] = frozenset(
    spec.vision_suite for spec in MODEL_BENCH_SPECS.values() if spec.vision_suite is not None
)
VISION_SUITE_SECTIONS: dict[str, str] = {
    spec.vision_suite: spec.vision_section
    for spec in MODEL_BENCH_SPECS.values()
    if spec.vision_suite is not None and spec.vision_section is not None
}
MODEL_DRAFTER_SUITES: frozenset[str] = frozenset(
    spec.drafter_suite for spec in MODEL_BENCH_SPECS.values() if spec.drafter_suite is not None
)
DRAFTER_SUITE_SECTIONS: dict[str, str] = {
    spec.drafter_suite: spec.drafter_section
    for spec in MODEL_BENCH_SPECS.values()
    if spec.drafter_suite is not None and spec.drafter_section is not None
}
MEDIA_SECTION_NAMES: frozenset[str] = frozenset(VISION_SUITE_SECTIONS.values())
OPTIONAL_SECTION_NAMES: frozenset[str] = frozenset((*MEDIA_SECTION_NAMES, *DRAFTER_SUITE_SECTIONS.values()))
VALID_SUITES = frozenset(
    (
        *MODEL_INDEPENDENT_SUITES,
        "image_dsp",
        "audio_dsp",
        "qwen4_tokenizer",
        "io",
        "gemm_ref",
        *MODEL_GEMM_SUITES,
        *MODEL_VISION_SUITES,
        *MODEL_DRAFTER_SUITES,
        "l2",
        "l3",
    )
)

WARP_MAGIC = b"WARPFILE"
WARP_VERSION = 1
WARP_HEADER_SIZE = 65536
WARP_MAX_SECTIONS = 511
WARP_MAX_META_BYTES = 64 * 1024 * 1024
WARP_FILE_HEADER_STRUCT = struct.Struct("<8sIIQIIQ32s56s")
WARP_SECTION_ENTRY_STRUCT = struct.Struct("<48sQQQII32s16s")
_CLI_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ProbeEnvironment:
    gpu_slug: str
    cuda_version: str
    driver_version: str


@dataclass(frozen=True)
class L3SuiteOptions:
    warp_bin: Path | None = None
    url: str | None = None
    port: int = 18080
    skip_l3: bool = False

    @property
    def enabled(self) -> bool:
        return not self.skip_l3 and (self.warp_bin is not None or self.url is not None)


@dataclass(frozen=True)
class _WarpModelInput:
    warp_file: Path
    model_id: str
    spec: ModelBenchSpec | None
    reference_path: Path
    sections: frozenset[str]

    @property
    def has_vision(self) -> bool:
        return (
            self.spec is not None and self.spec.vision_section is not None and self.spec.vision_section in self.sections
        )

    @property
    def has_drafter(self) -> bool:
        return (
            self.spec is not None
            and self.spec.drafter_section is not None
            and self.spec.drafter_section in self.sections
        )


@dataclass(frozen=True)
class SuiteRunConfig:
    build_dir: Path
    benchmarks_dir: Path
    warp_files: Sequence[Path] = ()
    model_id: str | None = None
    suites: set[str] | None = None
    skip_l2: bool = False
    l3_options: L3SuiteOptions | None = None
    image_dsp_bin: Path = DEFAULT_IMAGE_DSP_BIN
    audio_dsp_bin: Path = DEFAULT_AUDIO_DSP_BIN
    qwen4_tokenizer_bin: Path = DEFAULT_QWEN4_TOKENIZER_BIN
    embed_file: Path | None = None


@dataclass(frozen=True)
class _SuiteContext:
    build_dir: Path
    image_dsp_bin: Path
    audio_dsp_bin: Path
    qwen4_tokenizer_bin: Path
    embed_file: Path | None
    baselines_dir: Path
    reference_dir: Path
    tmp_dir: Path
    warp_files: tuple[Path, ...]


@dataclass(frozen=True)
class _SuiteRunSetup:
    env: ProbeEnvironment
    ctx: _SuiteContext
    warp_inputs: tuple[_WarpModelInput, ...]
    l3_options: L3SuiteOptions


def _resolve_warp_inputs(warp_files: Sequence[Path], reference_dir: Path) -> tuple[_WarpModelInput, ...]:
    resolved: list[_WarpModelInput] = []
    seen_models: set[str] = set()
    for warp_file in warp_files:
        model_id, sections = _read_warp_header_info(warp_file)
        if model_id is None:
            raise ValueError(f"{warp_file}: .warp meta section missing model_id")
        if model_id in seen_models:
            raise ValueError(f"duplicate --warp-file for model_id {model_id!r}")
        seen_models.add(model_id)
        resolved.append(
            _WarpModelInput(
                warp_file=warp_file,
                model_id=model_id,
                spec=_lookup_model_spec(model_id),
                reference_path=reference_dir / gemm_ref_filename(model_id),
                sections=sections,
            )
        )
    return tuple(resolved)


def _resolve_embed_file(
    explicit_embed_file: Path | None,
    warp_inputs: Sequence[_WarpModelInput],
) -> Path | None:
    if explicit_embed_file is not None:
        return explicit_embed_file
    return next(
        (inp.warp_file for inp in warp_inputs if _normalize_model_id(inp.model_id) == EMBEDDING_GEMMA2_MODEL_ID),
        None,
    )


@contextlib.contextmanager
def _open_suite_run(config: SuiteRunConfig) -> Iterator[_SuiteRunSetup]:
    env = probe_environment(config.build_dir)
    baselines_dir = config.benchmarks_dir / "baselines" / env.gpu_slug
    reference_dir = config.benchmarks_dir / "reference" / env.gpu_slug
    warp_inputs = _resolve_warp_inputs(config.warp_files, reference_dir)
    resolved_embed_file = _resolve_embed_file(config.embed_file, warp_inputs)
    resolved_l3 = config.l3_options or L3SuiteOptions()
    with tempfile.TemporaryDirectory(prefix="warp_bench_suite_") as tmp_name:
        ctx = _SuiteContext(
            build_dir=config.build_dir,
            image_dsp_bin=config.image_dsp_bin,
            audio_dsp_bin=config.audio_dsp_bin,
            qwen4_tokenizer_bin=config.qwen4_tokenizer_bin,
            embed_file=resolved_embed_file,
            baselines_dir=baselines_dir,
            reference_dir=reference_dir,
            tmp_dir=Path(tmp_name),
            warp_files=tuple(config.warp_files),
        )
        yield _SuiteRunSetup(env=env, ctx=ctx, warp_inputs=warp_inputs, l3_options=resolved_l3)


def _inspect_section_table(table_bytes: bytes) -> tuple[tuple[int, int] | None, frozenset[str]]:
    meta_range: tuple[int, int] | None = None
    sections: set[str] = set()
    for raw_name, offset, size, _, _, _, _, _ in WARP_SECTION_ENTRY_STRUCT.iter_unpack(table_bytes):
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        if name == "meta" and meta_range is None:
            meta_range = (offset, size)
        elif name in OPTIONAL_SECTION_NAMES:
            sections.add(name)
    return meta_range, frozenset(sections)


def _read_meta_model_id(
    handle: BinaryIO,
    offset: int,
    size: int,
    actual_file_size: int,
    warp_path: Path,
) -> str | None:
    if offset < WARP_HEADER_SIZE or size == 0 or size > WARP_MAX_META_BYTES or offset + size > actual_file_size:
        raise ValueError(f"{warp_path}: meta section range [{offset}, {offset + size}) out of bounds")
    handle.seek(offset)
    meta_bytes = handle.read(size)
    if len(meta_bytes) != size:
        raise ValueError(f"{warp_path}: truncated meta section")
    meta_obj = json.loads(meta_bytes.decode("utf-8"))
    if not isinstance(meta_obj, dict):
        return None
    model_id = meta_obj.get("model_id")
    return model_id if isinstance(model_id, str) and model_id else None


def _read_warp_section_table_bytes(handle: BinaryIO, warp_path: Path) -> tuple[bytes, int]:
    actual_file_size = os.fstat(handle.fileno()).st_size
    header_bytes = handle.read(WARP_FILE_HEADER_STRUCT.size)
    if len(header_bytes) != WARP_FILE_HEADER_STRUCT.size:
        raise ValueError(f"{warp_path}: truncated .warp header")

    magic, version, _, _, section_count, _, file_size, _, _ = WARP_FILE_HEADER_STRUCT.unpack(header_bytes)
    if magic != WARP_MAGIC or version != WARP_VERSION or not (1 <= section_count <= WARP_MAX_SECTIONS):
        raise ValueError(f"{warp_path}: invalid .warp v1 header")
    if actual_file_size < WARP_HEADER_SIZE or file_size != actual_file_size:
        raise ValueError(f"{warp_path}: invalid .warp file size ({actual_file_size} vs header {file_size})")

    table_size = section_count * WARP_SECTION_ENTRY_STRUCT.size
    table_bytes = handle.read(table_size)
    if len(table_bytes) != table_size:
        raise ValueError(f"{warp_path}: truncated .warp section table")
    return table_bytes, actual_file_size


def _read_warp_header_info(warp_path: Path) -> tuple[str | None, frozenset[str]]:
    with warp_path.open("rb") as handle:
        table_bytes, actual_file_size = _read_warp_section_table_bytes(handle, warp_path)
        meta_range, media_sections = _inspect_section_table(table_bytes)
        if meta_range is None:
            return None, media_sections
        return _read_meta_model_id(handle, meta_range[0], meta_range[1], actual_file_size, warp_path), media_sections


def has_warp_section(warp_path: Path, section_name: str) -> bool:
    """Return True if a .warp v1 file's section table contains section_name."""
    with warp_path.open("rb") as handle:
        table_bytes, _ = _read_warp_section_table_bytes(handle, warp_path)
    return any(
        raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace") == section_name
        for raw_name, _, _, _, _, _, _, _ in WARP_SECTION_ENTRY_STRUCT.iter_unpack(table_bytes)
    )


def read_warp_model_id(warp_path: Path) -> str | None:
    return _read_warp_header_info(warp_path)[0]


def probe_environment(build_dir: Path) -> ProbeEnvironment:
    probe_bin = build_dir.resolve() / "warp-probe"
    # Invoking the local warp-probe binary with fixed non-shell arguments.
    proc = subprocess.run(  # noqa: S603
        [str(probe_bin), "--skip-benchmarks", "--json"],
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

    values: dict[str, str] = {}
    for key in ("gpu_slug", "cuda_version", "driver_version"):
        val = data.get(key)
        if not isinstance(val, str) or not val:
            raise ValueError(f"warp-probe JSON missing non-empty '{key}'")
        values[key] = val

    return ProbeEnvironment(
        gpu_slug=values["gpu_slug"],
        cuda_version=values["cuda_version"],
        driver_version=values["driver_version"],
    )


def reference_matches(reference_path: Path, env: ProbeEnvironment, model_id: str | None) -> bool:
    if model_id is None or not reference_path.is_file():
        return False
    try:
        doc = load_json(reference_path)
    except (OSError, ValueError):
        return False
    cases = doc.get("cases")
    return (
        is_schema_v1(doc)
        and doc.get("build_type") == "Release"
        and doc.get("throttled") is False
        and isinstance(cases, list)
        and bool(cases)
        and doc.get("gpu_slug") == env.gpu_slug
        and doc.get("cuda_version") == env.cuda_version
        and doc.get("driver_version") == env.driver_version
        and doc.get("model_id") == model_id
    )


def gemm_ref_filename(model_id: str) -> str:
    spec = _lookup_model_spec(model_id)
    if spec is not None:
        return f"l1_gemm_ref_{spec.slug}.json"
    slug = _SLUG_NON_ALNUM_RE.sub("_", model_id.lower()).strip("_")
    if not slug:
        raise ValueError(f"invalid model_id {model_id!r} for gemm_ref filename")
    return f"l1_gemm_ref_{slug}.json"


def l2_baseline_filename(model_id: str) -> str:
    spec = _lookup_model_spec(model_id)
    if spec is not None and spec.l2_baseline is not None:
        return spec.l2_baseline
    supported = ", ".join(sorted(mid for mid, s in MODEL_BENCH_SPECS.items() if s.l2_baseline is not None))
    raise ValueError(f"unsupported L2 --model-id {model_id!r} (expected one of: {supported})")


def l3_baseline_filename(model_id: str) -> str:
    spec = _lookup_model_spec(model_id)
    if spec is not None and spec.l3_baseline is not None:
        return spec.l3_baseline
    supported = ", ".join(sorted(mid for mid, s in MODEL_BENCH_SPECS.items() if s.l3_baseline is not None))
    raise ValueError(f"unsupported L3 --model-id {model_id!r} (expected one of: {supported})")


def parse_suites_filter(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    parts = [token.strip() for token in raw.split(",")]
    if not parts or any(not token for token in parts):
        raise ValueError("--suites must be a non-empty comma-separated list of suite names")
    unknown = sorted(set(parts) - VALID_SUITES)
    if unknown:
        supported = ", ".join(sorted(VALID_SUITES))
        raise ValueError(f"unsupported --suites entries: {', '.join(unknown)} (expected subset of: {supported})")
    return set(parts)


def _require_model_spec(inp: _WarpModelInput) -> ModelBenchSpec:
    if inp.spec is not None:
        return inp.spec
    supported = ", ".join(sorted(MODEL_BENCH_SPECS))
    raise ValueError(f"{inp.warp_file}: unsupported model_id {inp.model_id!r} (expected one of: {supported})")


def _validate_selected_l1_suites(
    warp_inputs: Sequence[_WarpModelInput],
    suites: set[str] | None,
) -> None:
    if suites is None:
        for inp in warp_inputs:
            _require_model_spec(inp)
        return
    if ("io" in suites or "gemm_ref" in suites) and not warp_inputs:
        needed = sorted(suites & {"io", "gemm_ref"})
        raise ValueError(f"--suites {','.join(needed)!r} requires at least one --warp-file")
    available_gemm = {
        inp.spec.gemm_suite for inp in warp_inputs if inp.spec is not None and inp.spec.gemm_suite is not None
    }
    for gemm_suite in sorted(suites & MODEL_GEMM_SUITES):
        if gemm_suite not in available_gemm:
            raise ValueError(f"--suites {gemm_suite!r} matched no provided --warp-file")
    available_vision = {
        inp.spec.vision_suite
        for inp in warp_inputs
        if inp.has_vision and inp.spec is not None and inp.spec.vision_suite is not None
    }
    for vision_suite in sorted(suites & MODEL_VISION_SUITES):
        if vision_suite not in available_vision:
            section = VISION_SUITE_SECTIONS.get(vision_suite, "vision")
            raise ValueError(f"--suites {vision_suite!r} matched no provided --warp-file with a {section!r} section")
    available_drafter = {
        inp.spec.drafter_suite
        for inp in warp_inputs
        if inp.has_drafter and inp.spec is not None and inp.spec.drafter_suite is not None
    }
    for drafter_suite in sorted(suites & MODEL_DRAFTER_SUITES):
        if drafter_suite not in available_drafter:
            section = DRAFTER_SUITE_SECTIONS.get(drafter_suite, "drafter/dflash2")
            raise ValueError(f"--suites {drafter_suite!r} matched no provided --warp-file with a {section!r} section")


def _match_explicit_model_warp(warp_inputs: Sequence[_WarpModelInput], model_id: str) -> Path | None:
    target_id = _normalize_model_id(model_id)
    matched = next((inp.warp_file for inp in warp_inputs if _normalize_model_id(inp.model_id) == target_id), None)
    if matched is not None:
        return matched
    if len(warp_inputs) == 1:
        return warp_inputs[0].warp_file
    if len(warp_inputs) > 1:
        raise ValueError(f"--model-id {model_id!r} did not match any provided --warp-file")
    return None


def _resolve_l2_targets(
    warp_inputs: Sequence[_WarpModelInput],
    model_id: str | None,
    *,
    skip_l2: bool,
    suites: set[str] | None,
) -> list[tuple[Path, str]]:
    if suites is not None and "l2" not in suites:
        return []
    if skip_l2 or not warp_inputs:
        if suites is not None and "l2" in suites:
            raise ValueError("--suites 'l2' requires an L2-capable --warp-file without --skip-l2")
        return []
    if model_id is not None:
        canonical_id = _normalize_model_id(model_id)
        l2_baseline_filename(canonical_id)
        matched = _match_explicit_model_warp(warp_inputs, canonical_id)
        if matched is None:
            raise ValueError("--suites 'l2' requires an L2-capable --warp-file")
        return [(matched, canonical_id)]
    targets = [
        (inp.warp_file, inp.model_id)
        for inp in warp_inputs
        if inp.spec is not None and inp.spec.l2_baseline is not None
    ]
    if not targets and suites is not None and "l2" in suites:
        raise ValueError("--suites 'l2' matched no L2-capable --warp-file")
    return targets


def _resolve_l3_targets(
    warp_inputs: Sequence[_WarpModelInput],
    model_id: str | None,
    l3_options: L3SuiteOptions,
    *,
    suites: set[str] | None,
) -> list[tuple[Path | None, str]]:
    if suites is not None and "l3" not in suites:
        return []
    if not l3_options.enabled:
        if suites is not None and "l3" in suites:
            raise ValueError("--suites 'l3' requires --warp-bin or --l3-url without --skip-l3")
        return []
    if model_id is not None:
        canonical_id = _normalize_model_id(model_id)
        l3_baseline_filename(canonical_id)
        return [(_match_explicit_model_warp(warp_inputs, canonical_id), canonical_id)]
    if not warp_inputs:
        return [(None, DEFAULT_L2_MODEL_ID)]
    targets: list[tuple[Path | None, str]] = [
        (inp.warp_file, inp.model_id)
        for inp in warp_inputs
        if inp.spec is not None and inp.spec.l3_baseline is not None
    ]
    if not targets and suites is not None and "l3" in suites:
        raise ValueError("--suites 'l3' matched no L3-capable --warp-file")
    return targets


def _validate_cli_token(value: str, name: str) -> str:
    if not _CLI_TOKEN_RE.fullmatch(value):
        raise ValueError(f"invalid {name} {value!r}: expected [A-Za-z0-9][A-Za-z0-9_.:-]*")
    return value


def _resolve_cli_path(path: Path, name: str) -> str:
    resolved = str(path.resolve())
    if not resolved or resolved.startswith("-"):
        raise ValueError(f"invalid {name} path {path!r}")
    return resolved


def run_warp_bench(  # noqa: PLR0913
    build_dir: Path,
    suite: str,
    output_path: Path,
    warp_file: Path | None = None,
    reference_path: Path | None = None,
    *,
    level: str = "l1",
    model_id: str | None = None,
    embed_file: Path | None = None,
) -> dict[str, Any]:
    resolved_output = _resolve_cli_path(output_path, "output_path")
    if level == "l2":
        if model_id is None or warp_file is None:
            raise ValueError("level='l2' requires both model_id and warp_file")
        safe_model_id = _validate_cli_token(model_id, "model_id")
        cmd = [
            str(build_dir.resolve() / "warp-bench"),
            "--level",
            "l2",
            "--model",
            safe_model_id,
            "--file",
            _resolve_cli_path(warp_file, "warp_file"),
            "--output",
            resolved_output,
        ]
        label = f"l2:{safe_model_id}"
    elif level == "l1":
        safe_suite = _validate_cli_token(suite, "suite")
        cmd = [
            str(build_dir.resolve() / "warp-bench"),
            "--level",
            "l1",
            "--suite",
            safe_suite,
            "--output",
            resolved_output,
        ]
        if warp_file is not None:
            cmd.extend(["--file", _resolve_cli_path(warp_file, "warp_file")])
        if embed_file is not None and safe_suite == "qwen_vit":
            cmd.extend(["--embed-file", _resolve_cli_path(embed_file, "embed_file")])
        if reference_path is not None:
            cmd.extend(["--reference", _resolve_cli_path(reference_path, "reference_path")])
        label = safe_suite
    else:
        raise ValueError(f"unsupported benchmark level {level!r} (expected 'l1' or 'l2')")

    # Invoking the local warp-bench binary with explicit argument list (no shell).
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"warp-bench ({label}) failed: {detail}")
    return load_json(Path(resolved_output))


def _run_dsp_bench(
    dsp_bin: Path,
    suite: str,
    gpu_slug: str,
    output_path: Path,
) -> dict[str, Any]:
    safe_slug = _validate_cli_token(gpu_slug, "gpu_slug")
    resolved_output = _resolve_cli_path(output_path, "output_path")
    cmd = [
        _resolve_cli_path(dsp_bin, f"{suite}_bin"),
        "--gpu-slug",
        safe_slug,
        "--output",
        resolved_output,
    ]
    # Invoking the local Rust benchmark binary with explicit argument list (no shell).
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"bench_{suite} failed: {detail}")
    return load_json(Path(resolved_output))


def run_image_dsp_bench(image_dsp_bin: Path, gpu_slug: str, output_path: Path) -> dict[str, Any]:
    return _run_dsp_bench(image_dsp_bin, "image_dsp", gpu_slug, output_path)


def run_audio_dsp_bench(audio_dsp_bin: Path, gpu_slug: str, output_path: Path) -> dict[str, Any]:
    return _run_dsp_bench(audio_dsp_bin, "audio_dsp", gpu_slug, output_path)


def run_qwen4_tokenizer_bench(qwen4_tokenizer_bin: Path, gpu_slug: str, output_path: Path) -> dict[str, Any]:
    return _run_dsp_bench(qwen4_tokenizer_bin, "qwen4_tokenizer", gpu_slug, output_path)


def run_bench_serve(  # noqa: PLR0913
    build_dir: Path,
    output_path: Path,
    *,
    warp_file: Path | None,
    model_id: str,
    l3_options: L3SuiteOptions,
    l2_baseline_path: Path | None = None,
    extra_model_path: Path | None = None,
) -> dict[str, Any]:
    safe_model_id = _validate_cli_token(model_id, "model_id")
    resolved_output = _resolve_cli_path(output_path, "output_path")
    cmd = [
        sys.executable,
        str(BENCH_SERVE_SCRIPT),
        "--build",
        str(build_dir.resolve()),
        "--model",
        safe_model_id,
        "--output",
        resolved_output,
    ]
    if l3_options.url is not None:
        cmd.extend(["--url", l3_options.url])
        if warp_file is not None:
            cmd.extend(["--model-path", _resolve_cli_path(warp_file, "warp_file")])
    else:
        if l3_options.warp_bin is None or warp_file is None:
            raise ValueError("L3 benchmark requires either --l3-url or both --warp-bin and --warp-file")
        cmd.extend(
            [
                "--warp-bin",
                _resolve_cli_path(l3_options.warp_bin, "warp_bin"),
                "--model-path",
                _resolve_cli_path(warp_file, "warp_file"),
                "--port",
                str(l3_options.port),
            ]
        )
        if extra_model_path is not None:
            cmd.extend(["--extra-model-path", _resolve_cli_path(extra_model_path, "extra_model_path")])
        spec = _lookup_model_spec(model_id)
        if spec is not None:
            cmd.extend(f"--server-arg={server_arg}" for server_arg in spec.l3_server_args)
    if l2_baseline_path is not None and l2_baseline_path.is_file():
        cmd.extend(["--l2-baseline", _resolve_cli_path(l2_baseline_path, "l2_baseline_path")])

    # Invoking bench_serve.py with the active Python interpreter and explicit argument list.
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"bench-serve (l3:{safe_model_id}) failed: {detail}")
    return load_json(Path(resolved_output))


def run_bench_diff(baseline_path: Path, current_path: Path) -> bool:
    # Invoking bench_diff.py with the active Python interpreter and explicit paths.
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(BENCH_DIFF_SCRIPT), "--strict", str(baseline_path), str(current_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    if proc.stderr:
        print(proc.stderr, end="" if proc.stderr.endswith("\n") else "\n", file=sys.stderr)
    return proc.returncode == 0


def _format_update_hint(warp_files: Sequence[Path]) -> str:
    base = "uv run --project tools bench-suite update"
    if not warp_files:
        return base
    flags = " ".join(f"--warp-file {shlex.quote(str(path))}" for path in warp_files)
    return f"{base} {flags}"


def _check_baseline_suite(
    ctx: _SuiteContext,
    suite: str,
    warp_file: Path | None,
    reference_path: Path | None = None,
) -> bool:
    filename = f"l1_{suite}.json"
    baseline_path = ctx.baselines_dir / filename
    if not baseline_path.is_file():
        hint_files = ctx.warp_files if warp_file is not None else ()
        print(
            f"error: missing baseline {baseline_path}; run '{_format_update_hint(hint_files)}' first",
            file=sys.stderr,
        )
        return False

    current_path = ctx.tmp_dir / filename
    print(f"[bench_suite] RUN l1_{suite}")
    embed_arg = ctx.embed_file if suite == "qwen_vit" else None
    run_warp_bench(ctx.build_dir, suite, current_path, warp_file, reference_path, embed_file=embed_arg)
    return run_bench_diff(baseline_path, current_path)


def _check_reference_suite(
    ctx: _SuiteContext,
    env: ProbeEnvironment,
    inp: _WarpModelInput,
) -> Path:
    if reference_matches(inp.reference_path, env, inp.model_id):
        print(
            f"[bench_suite] SKIP l1_gemm_ref: {inp.reference_path} matches "
            f"(gpu={env.gpu_slug}, cuda={env.cuda_version}, driver={env.driver_version}, model={inp.model_id})"
        )
        return inp.reference_path

    print(
        f"[bench_suite] RUN l1_gemm_ref: reference missing or environment/model changed "
        f"(gpu={env.gpu_slug}, cuda={env.cuda_version}, driver={env.driver_version}, model={inp.model_id})"
    )
    tmp_ref = ctx.tmp_dir / inp.reference_path.name
    ref_doc = run_warp_bench(ctx.build_dir, "gemm_ref", tmp_ref, inp.warp_file)
    if ref_doc.get("throttled") is not False:
        print(
            f"[bench_suite] WARNING: l1_gemm_ref reported throttled={ref_doc.get('throttled')!r} "
            f"({inp.reference_path.name}); cool GPU before updating reference",
            file=sys.stderr,
        )
    if ref_doc.get("build_type") != "Release":
        print(
            f"[bench_suite] WARNING: l1_gemm_ref reported build_type={ref_doc.get('build_type')!r} "
            f"({inp.reference_path.name}); use a Release build before updating reference",
            file=sys.stderr,
        )
    print(
        f"[bench_suite] NOTE: run '{_format_update_hint(ctx.warp_files)}' and commit the updated {inp.reference_path}"
    )
    return tmp_ref


def _check_dsp_baseline(ctx: _SuiteContext, env: ProbeEnvironment, suite: str, dsp_bin: Path) -> bool:
    filename = f"l1_{suite}.json"
    baseline_path = ctx.baselines_dir / filename
    if not baseline_path.is_file():
        print(
            f"error: missing baseline {baseline_path}; run '{_format_update_hint(())}' first",
            file=sys.stderr,
        )
        return False

    current_path = ctx.tmp_dir / filename
    print(f"[bench_suite] RUN l1_{suite}")
    _run_dsp_bench(dsp_bin, suite, env.gpu_slug, current_path)
    return run_bench_diff(baseline_path, current_path)


def _select_model_suite(
    suites: set[str] | None,
    candidate: str | None,
) -> str | None:
    if suites is None:
        return candidate
    return candidate if candidate is not None and candidate in suites else None


def _wants_gemm_ref(suites: set[str] | None, spec: ModelBenchSpec | None, inp: _WarpModelInput) -> bool:
    if suites is not None:
        return "gemm_ref" in suites
    if spec is None:
        return True
    return spec.include_gemm_ref or spec.gemm_suite is not None or inp.reference_path.is_file()


def _check_model_l1(
    run: _SuiteRunSetup,
    inp: _WarpModelInput,
    suites: set[str] | None,
) -> bool:
    spec = _require_model_spec(inp) if suites is None else inp.spec
    want_ref = _wants_gemm_ref(suites, spec, inp)
    gemm_suite = _select_model_suite(suites, spec.gemm_suite if spec is not None else None)
    vision_suite = _select_model_suite(suites, spec.vision_suite if spec is not None else None)
    drafter_suite = _select_model_suite(suites, spec.drafter_suite if spec is not None else None)

    ok = True
    if want_ref or gemm_suite is not None:
        active_ref = _check_reference_suite(run.ctx, run.env, inp)
        if gemm_suite is not None:
            ok = _check_baseline_suite(run.ctx, gemm_suite, inp.warp_file, active_ref) and ok
    if vision_suite is not None:
        if inp.has_vision:
            ok = _check_baseline_suite(run.ctx, vision_suite, inp.warp_file) and ok
        else:
            section = VISION_SUITE_SECTIONS.get(vision_suite, "vision")
            print(f"[bench_suite] SKIP l1_{vision_suite}: {inp.warp_file} has no {section!r} section")
    if drafter_suite is not None:
        if inp.has_drafter:
            ok = _check_baseline_suite(run.ctx, drafter_suite, inp.warp_file) and ok
        else:
            section = DRAFTER_SUITE_SECTIONS.get(drafter_suite, "drafter/dflash2")
            print(f"[bench_suite] SKIP l1_{drafter_suite}: {inp.warp_file} has no {section!r} section")
    return ok


def _check_l2_baseline(ctx: _SuiteContext, warp_file: Path, model_id: str) -> bool:
    filename = l2_baseline_filename(model_id)
    baseline_path = ctx.baselines_dir / filename
    if not baseline_path.is_file():
        print(
            f"[bench_suite] SKIP {baseline_path.stem}: missing baseline {baseline_path}; "
            f"run '{_format_update_hint(ctx.warp_files)}' to create it"
        )
        return True

    current_path = ctx.tmp_dir / filename
    print(f"[bench_suite] RUN {baseline_path.stem}")
    run_warp_bench(ctx.build_dir, "engine", current_path, warp_file, level="l2", model_id=model_id)
    return run_bench_diff(baseline_path, current_path)


def _check_l3_baseline(
    ctx: _SuiteContext,
    warp_file: Path | None,
    model_id: str,
    l3_options: L3SuiteOptions,
) -> bool:
    filename = l3_baseline_filename(model_id)
    baseline_path = ctx.baselines_dir / filename
    if not baseline_path.is_file():
        print(
            f"[bench_suite] SKIP {baseline_path.stem}: missing baseline {baseline_path}; "
            f"run '{_format_update_hint(ctx.warp_files)}' with --warp-bin or --l3-url to create it"
        )
        return True

    spec = _lookup_model_spec(model_id)
    l2_path = ctx.baselines_dir / spec.l2_baseline if spec is not None and spec.l2_baseline is not None else None
    extra_model_path = ctx.embed_file if _normalize_model_id(model_id) == QWEN4_MODEL_ID else None
    current_path = ctx.tmp_dir / filename
    print(f"[bench_suite] RUN {baseline_path.stem}")
    run_bench_serve(
        ctx.build_dir,
        current_path,
        warp_file=warp_file,
        model_id=model_id,
        l3_options=l3_options,
        l2_baseline_path=l2_path,
        extra_model_path=extra_model_path,
    )
    return run_bench_diff(baseline_path, current_path)


def _resolve_suite_targets(
    run: _SuiteRunSetup,
    model_id: str | None,
    *,
    skip_l2: bool,
    suites: set[str] | None,
) -> tuple[list[tuple[Path, str]], list[tuple[Path | None, str]]]:
    _validate_selected_l1_suites(run.warp_inputs, suites)
    l2_targets = _resolve_l2_targets(run.warp_inputs, model_id, skip_l2=skip_l2, suites=suites)
    l3_targets = _resolve_l3_targets(run.warp_inputs, model_id, run.l3_options, suites=suites)
    return l2_targets, l3_targets


def _run_check_targets(
    run: _SuiteRunSetup,
    model_id: str | None,
    *,
    skip_l2: bool,
    suites: set[str] | None,
) -> bool:
    l2_targets, l3_targets = _resolve_suite_targets(run, model_id, skip_l2=skip_l2, suites=suites)
    results: list[bool] = [
        _check_baseline_suite(run.ctx, suite, None)
        for suite in MODEL_INDEPENDENT_SUITES
        if suites is None or suite in suites
    ]
    for suite, dsp_bin in (
        ("image_dsp", run.ctx.image_dsp_bin),
        ("audio_dsp", run.ctx.audio_dsp_bin),
        ("qwen4_tokenizer", run.ctx.qwen4_tokenizer_bin),
    ):
        if suites is None or suite in suites:
            results.append(_check_dsp_baseline(run.ctx, run.env, suite, dsp_bin))
    if run.warp_inputs and (suites is None or "io" in suites):
        results.append(_check_baseline_suite(run.ctx, "io", run.warp_inputs[0].warp_file))
    results.extend(_check_model_l1(run, inp, suites) for inp in run.warp_inputs)
    results.extend(_check_l2_baseline(run.ctx, l2_warp, l2_model_id) for l2_warp, l2_model_id in l2_targets)
    results.extend(
        _check_l3_baseline(run.ctx, l3_warp, l3_model_id, run.l3_options) for l3_warp, l3_model_id in l3_targets
    )
    return all(results)


def run_check(config: SuiteRunConfig) -> int:
    with _open_suite_run(config) as run:
        return 0 if _run_check_targets(run, config.model_id, skip_l2=config.skip_l2, suites=config.suites) else 1


def _validate_update_doc(label: str, doc: dict[str, Any]) -> str | None:
    if not is_schema_v1(doc):
        return f"{label} did not emit a valid bench_result.v1.json document"
    if doc.get("build_type") != "Release":
        return f"{label} reported build_type={doc.get('build_type')!r} (Spec §8.3 requires build_type='Release')"
    if doc.get("throttled") is not False:
        return f"{label} reported throttled={doc.get('throttled')!r} (Spec §8.3 requires throttled=false)"
    cases = doc.get("cases")
    if not isinstance(cases, list) or not cases:
        return f"{label} emitted no benchmark cases"
    return None


def _run_for_update(
    ctx: _SuiteContext,
    suite: str,
    target_path: Path,
    warp_file: Path | None,
    reference_path: Path | None = None,
) -> Path | None:
    tmp_out = ctx.tmp_dir / target_path.name
    label = target_path.stem
    print(f"[bench_suite] RUN {label}")
    embed_arg = ctx.embed_file if suite == "qwen_vit" else None
    doc = run_warp_bench(ctx.build_dir, suite, tmp_out, warp_file, reference_path, embed_file=embed_arg)
    if (reason := _validate_update_doc(label, doc)) is not None:
        print(f"error: refusing to update benchmarks because {reason}", file=sys.stderr)
        return None
    return tmp_out


def _run_l2_for_update(
    ctx: _SuiteContext,
    warp_file: Path,
    model_id: str,
    target_path: Path,
) -> Path | None:
    tmp_out = ctx.tmp_dir / target_path.name
    label = target_path.stem
    print(f"[bench_suite] RUN {label}")
    doc = run_warp_bench(ctx.build_dir, "engine", tmp_out, warp_file, level="l2", model_id=model_id)
    if (reason := _validate_update_doc(label, doc)) is not None:
        print(f"error: refusing to update benchmarks because {reason}", file=sys.stderr)
        return None
    return tmp_out


def _run_l3_for_update(  # noqa: PLR0913
    ctx: _SuiteContext,
    *,
    warp_file: Path | None,
    model_id: str,
    l3_options: L3SuiteOptions,
    target_path: Path,
    l2_baseline_path: Path | None,
) -> Path | None:
    tmp_out = ctx.tmp_dir / target_path.name
    label = target_path.stem
    print(f"[bench_suite] RUN {label}")
    extra_model_path = ctx.embed_file if _normalize_model_id(model_id) == QWEN4_MODEL_ID else None
    doc = run_bench_serve(
        ctx.build_dir,
        tmp_out,
        warp_file=warp_file,
        model_id=model_id,
        l3_options=l3_options,
        l2_baseline_path=l2_baseline_path,
        extra_model_path=extra_model_path,
    )
    if (reason := _validate_update_doc(label, doc)) is not None:
        print(f"error: refusing to update benchmarks because {reason}", file=sys.stderr)
        return None
    return tmp_out


def _atomic_write_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst_handle, src.open("rb") as src_handle:
            shutil.copyfileobj(src_handle, dst_handle)
        tmp_path.chmod(0o644)
        tmp_path.replace(dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _run_dsp_for_update(
    ctx: _SuiteContext,
    env: ProbeEnvironment,
    suite: str,
    dsp_bin: Path,
    target_path: Path,
) -> Path | None:
    tmp_out = ctx.tmp_dir / target_path.name
    label = target_path.stem
    print(f"[bench_suite] RUN {label}")
    doc = _run_dsp_bench(dsp_bin, suite, env.gpu_slug, tmp_out)
    if (reason := _validate_update_doc(label, doc)) is not None:
        print(f"error: refusing to update benchmarks because {reason}", file=sys.stderr)
        return None
    return tmp_out


def _stage_independent_updates(
    ctx: _SuiteContext,
    env: ProbeEnvironment,
    suites: set[str] | None,
) -> list[tuple[Path, Path]] | None:
    staged: list[tuple[Path, Path]] = []
    for suite in MODEL_INDEPENDENT_SUITES:
        if suites is not None and suite not in suites:
            continue
        dst = ctx.baselines_dir / f"l1_{suite}.json"
        tmp_out = _run_for_update(ctx, suite, dst, None)
        if tmp_out is None:
            return None
        staged.append((tmp_out, dst))
    for suite, dsp_bin in (
        ("image_dsp", ctx.image_dsp_bin),
        ("audio_dsp", ctx.audio_dsp_bin),
        ("qwen4_tokenizer", ctx.qwen4_tokenizer_bin),
    ):
        if suites is not None and suite not in suites:
            continue
        dst = ctx.baselines_dir / f"l1_{suite}.json"
        tmp_out = _run_dsp_for_update(ctx, env, suite, dsp_bin, dst)
        if tmp_out is None:
            return None
        staged.append((tmp_out, dst))
    return staged


def _stage_model_gemm_update(
    run: _SuiteRunSetup,
    inp: _WarpModelInput,
    gemm_suite: str | None,
    staged: list[tuple[Path, Path]],
) -> bool:
    if reference_matches(inp.reference_path, run.env, inp.model_id):
        print(
            f"[bench_suite] SKIP l1_gemm_ref: {inp.reference_path} already matches "
            f"(gpu={run.env.gpu_slug}, cuda={run.env.cuda_version}, "
            f"driver={run.env.driver_version}, model={inp.model_id})"
        )
        active_ref_path = inp.reference_path
    else:
        ref_tmp = _run_for_update(run.ctx, "gemm_ref", inp.reference_path, inp.warp_file)
        if ref_tmp is None:
            return False
        staged.append((ref_tmp, inp.reference_path))
        active_ref_path = ref_tmp

    if gemm_suite is not None:
        gemm_dst = run.ctx.baselines_dir / f"l1_{gemm_suite}.json"
        gemm_tmp = _run_for_update(run.ctx, gemm_suite, gemm_dst, inp.warp_file, active_ref_path)
        if gemm_tmp is None:
            return False
        staged.append((gemm_tmp, gemm_dst))
    return True


def _stage_optional_model_suite(
    ctx: _SuiteContext,
    suite: str,
    warp_file: Path,
    section_name: str,
    *,
    has_section: bool,
) -> tuple[bool, tuple[Path, Path] | None]:
    if not has_section:
        print(f"[bench_suite] SKIP l1_{suite}: {warp_file} has no {section_name!r} section")
        return True, None
    dst = ctx.baselines_dir / f"l1_{suite}.json"
    tmp_out = _run_for_update(ctx, suite, dst, warp_file)
    if tmp_out is None:
        return False, None
    return True, (tmp_out, dst)


def _stage_model_l1_update(
    run: _SuiteRunSetup,
    inp: _WarpModelInput,
    suites: set[str] | None,
) -> list[tuple[Path, Path]] | None:
    spec = _require_model_spec(inp) if suites is None else inp.spec
    want_ref = _wants_gemm_ref(suites, spec, inp)
    gemm_suite = _select_model_suite(suites, spec.gemm_suite if spec is not None else None)
    vision_suite = _select_model_suite(suites, spec.vision_suite if spec is not None else None)
    drafter_suite = _select_model_suite(suites, spec.drafter_suite if spec is not None else None)

    staged: list[tuple[Path, Path]] = []
    if (want_ref or gemm_suite is not None) and not _stage_model_gemm_update(run, inp, gemm_suite, staged):
        return None
    for suite, has_section, section_name in (
        (vision_suite, inp.has_vision, VISION_SUITE_SECTIONS.get(vision_suite or "", "vision")),
        (drafter_suite, inp.has_drafter, DRAFTER_SUITE_SECTIONS.get(drafter_suite or "", "drafter/dflash2")),
    ):
        if suite is None:
            continue
        ok, entry = _stage_optional_model_suite(
            run.ctx,
            suite,
            inp.warp_file,
            section_name,
            has_section=has_section,
        )
        if not ok:
            return None
        if entry is not None:
            staged.append(entry)
    return staged


def _stage_io_and_models_update(
    run: _SuiteRunSetup,
    suites: set[str] | None,
    staged: list[tuple[Path, Path]],
) -> bool:
    if run.warp_inputs and (suites is None or "io" in suites):
        io_dst = run.ctx.baselines_dir / "l1_io.json"
        io_tmp = _run_for_update(run.ctx, "io", io_dst, run.warp_inputs[0].warp_file)
        if io_tmp is None:
            return False
        staged.append((io_tmp, io_dst))

    for inp in run.warp_inputs:
        model_staged = _stage_model_l1_update(run, inp, suites)
        if model_staged is None:
            return False
        staged.extend(model_staged)
    return True


def _stage_l2_updates(
    ctx: _SuiteContext,
    l2_targets: Sequence[tuple[Path, str]],
    staged: list[tuple[Path, Path]],
) -> dict[str, Path] | None:
    staged_l2_by_model: dict[str, Path] = {}
    for l2_warp, l2_model_id in l2_targets:
        l2_dst = ctx.baselines_dir / l2_baseline_filename(l2_model_id)
        l2_tmp = _run_l2_for_update(ctx, l2_warp, l2_model_id, l2_dst)
        if l2_tmp is None:
            return None
        staged.append((l2_tmp, l2_dst))
        staged_l2_by_model[l2_model_id] = l2_tmp
    return staged_l2_by_model


def _stage_l3_updates(
    run: _SuiteRunSetup,
    l3_targets: Sequence[tuple[Path | None, str]],
    staged_l2_by_model: dict[str, Path],
    staged: list[tuple[Path, Path]],
) -> bool:
    for l3_warp, l3_model_id in l3_targets:
        l3_dst = run.ctx.baselines_dir / l3_baseline_filename(l3_model_id)
        spec = _lookup_model_spec(l3_model_id)
        fallback_l2 = (
            run.ctx.baselines_dir / spec.l2_baseline if spec is not None and spec.l2_baseline is not None else None
        )
        active_l2 = staged_l2_by_model.get(l3_model_id) or fallback_l2
        l3_tmp = _run_l3_for_update(
            run.ctx,
            warp_file=l3_warp,
            model_id=l3_model_id,
            l3_options=run.l3_options,
            target_path=l3_dst,
            l2_baseline_path=active_l2,
        )
        if l3_tmp is None:
            return False
        staged.append((l3_tmp, l3_dst))
    return True


def run_update(config: SuiteRunConfig) -> int:
    with _open_suite_run(config) as run:
        l2_targets, l3_targets = _resolve_suite_targets(
            run, config.model_id, skip_l2=config.skip_l2, suites=config.suites
        )

        staged = _stage_independent_updates(run.ctx, run.env, config.suites)
        if staged is None:
            return 1

        if not _stage_io_and_models_update(run, config.suites, staged):
            return 1

        staged_l2_by_model = _stage_l2_updates(run.ctx, l2_targets, staged)
        if staged_l2_by_model is None:
            return 1

        if not _stage_l3_updates(run, l3_targets, staged_l2_by_model, staged):
            return 1

        for src, dst in staged:
            _atomic_write_file(src, dst)
            print(f"[bench_suite] WROTE {dst}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Warp L1/L2/L3 benchmark suites with automatic reference caching.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("check", "Run code-dependent suites against baselines and check/smoke-run stale reference."),
        ("update", "Regenerate baselines and (when environment/model changed) reference JSONs."),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument(
            "--warp-file",
            action="append",
            type=Path,
            default=[],
            dest="warp_files",
            help=(
                "Path to .warp model file; repeatable for multi-model runs "
                "(enables l1_io, per-model l1_gemm_ref, model GEMM suite, L2, and L3)."
            ),
        )
        sub.add_argument(
            "--suites",
            type=str,
            default=None,
            help=(f"Optional comma-separated subset of suites to run (valid: {', '.join(sorted(VALID_SUITES))})."),
        )
        sub.add_argument(
            "--model-id",
            type=str,
            default=None,
            help=f"Model ID for L2/L3 engine benchmarks (default: inferred from --warp-file or {DEFAULT_L2_MODEL_ID}).",
        )
        sub.add_argument(
            "--skip-l2",
            action="store_true",
            help="Skip L2 engine benchmark even when --warp-file is provided.",
        )
        sub.add_argument(
            "--warp-bin",
            type=Path,
            default=None,
            help="Path to warp server binary (enables auto-launched L3 serving benchmark).",
        )
        sub.add_argument(
            "--l3-url",
            type=str,
            default=None,
            help="Base URL of an already-running warp server for L3 benchmark.",
        )
        sub.add_argument(
            "--l3-port",
            type=int,
            default=18080,
            help="Port to bind when auto-launching --warp-bin for L3 (default: 18080).",
        )
        sub.add_argument(
            "--skip-l3",
            action="store_true",
            help="Skip L3 serving benchmark even when --warp-bin or --l3-url is provided.",
        )
        sub.add_argument(
            "--build",
            type=Path,
            default=REPO_ROOT / "build",
            help="Path to CMake build directory containing warp-probe and warp-bench.",
        )
        sub.add_argument(
            "--image-dsp-bin",
            type=Path,
            default=DEFAULT_IMAGE_DSP_BIN,
            help="Path to Rust bench_image_dsp release binary (default: target/release/bench_image_dsp).",
        )
        sub.add_argument(
            "--audio-dsp-bin",
            type=Path,
            default=DEFAULT_AUDIO_DSP_BIN,
            help="Path to Rust bench_audio_dsp release binary (default: target/release/bench_audio_dsp).",
        )
        sub.add_argument(
            "--qwen4-tokenizer-bin",
            type=Path,
            default=DEFAULT_QWEN4_TOKENIZER_BIN,
            help=("Path to Rust bench_qwen4_tokenizer release binary (default: target/release/bench_qwen4_tokenizer)."),
        )
        sub.add_argument(
            "--embed-file",
            type=Path,
            default=None,
            help=(
                "Optional embeddinggemma-2 .warp file forwarded to L1 qwen_vit (--embed-file) "
                "and Qwen4 L3 coexistence (--extra-model-path)."
            ),
        )
        sub.add_argument(
            "--benchmarks-dir",
            type=Path,
            default=REPO_ROOT / "benchmarks",
            help="Path to benchmarks/ directory.",
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    l3_options = L3SuiteOptions(
        warp_bin=args.warp_bin,
        url=args.l3_url,
        port=args.l3_port,
        skip_l3=args.skip_l3,
    )
    try:
        config = SuiteRunConfig(
            build_dir=args.build,
            benchmarks_dir=args.benchmarks_dir,
            warp_files=args.warp_files,
            model_id=args.model_id,
            suites=parse_suites_filter(args.suites),
            skip_l2=args.skip_l2,
            l3_options=l3_options,
            image_dsp_bin=args.image_dsp_bin,
            audio_dsp_bin=args.audio_dsp_bin,
            qwen4_tokenizer_bin=args.qwen4_tokenizer_bin,
            embed_file=args.embed_file,
        )
        return run_check(config) if args.command == "check" else run_update(config)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
