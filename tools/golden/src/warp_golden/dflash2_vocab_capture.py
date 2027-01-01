"""DFlash 2 vocabulary shortlist calibrator, validator, and exporter for Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from warp_golden.package import GoldenError
from warp_golden.qwen4_tokenizer_oracle import QWEN4_NUM_BASE_TOKENS
from warp_golden.qwen4_vit_oracle import resolve_default_qwen4_35b_snapshot

QWEN4_DFLASH2_SELECTOR_TOP_K = 16
QWEN4_DFLASH2_VOCAB_SIZE = 248320
DFLASH2_SHORTLIST_BASE_SIZE = 24000
DFLASH2_CTX_RING_ROWS = 1024
DFLASH2_SHORTLIST_PADDED_ROWS = 25088
DFLASH2_ROW_ALIGN = 128

_TIKTOKEN: Any
_LOAD_TIKTOKEN_BPE: Any
try:
    import tiktoken as _tiktoken_mod
    from tiktoken.load import load_tiktoken_bpe as _load_tiktoken_bpe_fn

    _TIKTOKEN = _tiktoken_mod
    _LOAD_TIKTOKEN_BPE = _load_tiktoken_bpe_fn
except ModuleNotFoundError:
    _TIKTOKEN = None
    _LOAD_TIKTOKEN_BPE = None

ASCII_BYTE_COUNT = 128
QWEN4_CONTROL_TOKEN_START = 248044
QWEN4_CONTROL_TOKEN_END = 248077  # exclusive: 248044..248076 (33 official Qwen4 special tokens)
QWEN4_SPECIAL_CONTROL_IDS: tuple[int, ...] = tuple(range(QWEN4_CONTROL_TOKEN_START, QWEN4_CONTROL_TOKEN_END))
IDS_PER_TEXT_LINE = 16
UINT32_BYTES = 4

_N_VOCAB_COMMENT_RE = re.compile(r"\bn_vocab\s*=\s*([^\s),;:]+)")
_CORPUS_EXTENSIONS = frozenset(
    {".txt", ".md", ".py", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".json", ".toml", ".yaml", ".yml"}
)

# Exact Qwen4 tiktoken pre-tokenization pattern from Qwen/Qwen4-35B-A3B/tokenization_qwen4.py.
_QWEN4_TIKTOKEN_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Built-in balanced prose + math + code + tool-calling calibration corpus.
DEFAULT_CALIBRATION_CORPUS: tuple[str, ...] = (
    (
        "The speculative decoding engine proposes seven draft tokens in parallel from a five-layer "
        "causal sliding-window transformer conditioned on five tapped hidden states. When the target "
        "model verifies the eight-token window in a single forward pass, memory bandwidth for routed "
        "experts and per-layer embeddings is amortized across all accepted positions without altering "
        "the output distribution."
    ),
    (
        "In analytical reasoning, break the problem into clear steps, verify every boundary condition, "
        "and double-check numerical stability before reporting the final answer. Consider an integer "
        "sequence a_n = 2 * a_{n-1} + 1 with a_0 = 0; by induction a_n = 2^n - 1 for all n >= 0."
    ),
    (
        "def binary_search(values: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(values)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if values[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo if lo < len(values) and values[lo] == target else -1\n"
    ),
    (
        "pub fn ring_index(pos: usize, capacity: usize) -> usize {\n"
        "    debug_assert!(capacity > 0);\n"
        "    pos % capacity\n"
        "}\n"
        "struct BatchConfig { max_tokens: u32, temperature: f32, top_p: f32, seed: u64 }\n"
    ),
    (
        "#include <cstdint>\n"
        "template <typename T>\n"
        "constexpr T align_up(T value, T alignment) noexcept {\n"
        "    return ((value + alignment - 1) / alignment) * alignment;\n"
        "}\n"
    ),
    (
        '{"role": "assistant", "tool_calls": [{"name": "search_docs", "arguments": '
        '{"query": "sliding window attention", "limit": 10, "include_metadata": true}}]}'
    ),
    (
        "SELECT region, COUNT(*) AS requests, PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) "
        "AS p95_ms FROM inference_metrics WHERE status = 'ok' GROUP BY region ORDER BY p95_ms DESC;"
    ),
    (
        "Summary of findings:\n"
        "- Throughput increased from 80 tokens/sec to 195 tokens/sec at batch size 1.\n"
        "- Mean acceptance length reached 4.6 tokens on code and 5.4 tokens on math prompts.\n"
        "- Zero distribution drift was observed under both greedy and stochastic verification.\n"
    ),
)


@dataclass(frozen=True, slots=True)
class ShortlistExportResult:
    """Validated DFlash 2 shortlist IDs and export statistics."""

    ids: tuple[int, ...]
    stats: dict[str, Any]


def padded_shortlist_rows(
    base_size: int,
    *,
    ctx_rows: int = DFLASH2_CTX_RING_ROWS,
    align: int = DFLASH2_ROW_ALIGN,
) -> int:
    """Return total 128-aligned head_topk row count (base shortlist + dynamic context ring + -1 tail)."""
    if base_size <= 0 or ctx_rows < 0 or align <= 0:
        raise GoldenError(f"invalid shortlist geometry base={base_size}, ctx={ctx_rows}, align={align}")
    return ((base_size + ctx_rows + align - 1) // align) * align


def _validate_shortlist_length(
    length: int,
    *,
    vocab_size: int,
    min_size: int,
    expected_size: int | None,
) -> None:
    if vocab_size <= 0:
        raise GoldenError(f"vocab_size must be positive, got {vocab_size}")
    if length == 0:
        raise GoldenError("shortlist must be non-empty")
    if length < min_size:
        raise GoldenError(f"shortlist length {length} < minimum {min_size}")
    if length > vocab_size:
        raise GoldenError(f"shortlist length {length} > vocab_size {vocab_size}")
    if expected_size is not None and length != expected_size:
        raise GoldenError(f"shortlist length {length} != expected {expected_size}")


def validate_shortlist_ids(
    ids: Sequence[int],
    *,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
    min_size: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
    expected_size: int | None = None,
) -> list[int]:
    """Validate shortlist IDs: non-empty, bounded in [0, vocab_size), unique, and strictly ascending."""
    _validate_shortlist_length(len(ids), vocab_size=vocab_size, min_size=min_size, expected_size=expected_size)
    out: list[int] = []
    prev = -1
    for idx, raw in enumerate(ids):
        if type(raw) is not int:
            raise GoldenError(f"shortlist[{idx}] must be an integer, got {raw!r}")
        if not (0 <= raw < vocab_size):
            raise GoldenError(f"shortlist[{idx}] token ID {raw} out of bounds [0, {vocab_size})")
        if raw == prev:
            raise GoldenError(f"shortlist contains duplicate token ID {raw} at index {idx}")
        if raw < prev:
            raise GoldenError(f"shortlist is not strictly ascending at index {idx}: {raw} after {prev}")
        out.append(raw)
        prev = raw
    return out


def _extract_n_vocab_from_comment(comment_part: str, declared_vocab: int | None, line_no: int) -> int | None:
    for match in _N_VOCAB_COMMENT_RE.finditer(comment_part):
        raw_nv = match.group(1)
        try:
            found = int(raw_nv)
        except ValueError as exc:
            raise GoldenError(f"malformed n_vocab comment {raw_nv!r} on line {line_no}") from exc
        if declared_vocab is not None and declared_vocab != found:
            raise GoldenError(f"conflicting n_vocab comments ({declared_vocab} vs {found})")
        declared_vocab = found
    return declared_vocab


def parse_shortlist_text(
    text: str,
    *,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
    min_size: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
    expected_size: int | None = None,
) -> tuple[list[int], int | None]:
    """Parse and validate a '# n_vocab=...' text shortlist file (supporting inline '#' comments)."""
    declared_vocab: int | None = None
    parsed_ids: list[int] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        code_part, sep, comment_part = raw_line.partition("#")
        if sep:
            declared_vocab = _extract_n_vocab_from_comment(comment_part, declared_vocab, line_no)
        for token_str in code_part.split():
            try:
                parsed_ids.append(int(token_str))
            except ValueError as exc:
                raise GoldenError(f"invalid integer token ID {token_str!r} on line {line_no}") from exc

    if declared_vocab is not None and declared_vocab != vocab_size:
        raise GoldenError(f"shortlist n_vocab={declared_vocab} does not match expected vocab_size={vocab_size}")
    validated = validate_shortlist_ids(
        parsed_ids, vocab_size=vocab_size, min_size=min_size, expected_size=expected_size
    )
    return validated, declared_vocab


def format_shortlist_text(
    ids: Sequence[int],
    *,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
    min_size: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
    comment: str = "",
) -> str:
    """Format validated shortlist IDs into clean '# n_vocab=...' text (16 IDs per line)."""
    validated = validate_shortlist_ids(ids, vocab_size=vocab_size, min_size=min_size)
    lines = [f"# DFlash 2 draft vocabulary shortlist (n_vocab={vocab_size}): {len(validated)} ids in ascending order"]
    if comment:
        lines.append(f"# {comment}")
    lines.extend(
        " ".join(str(tok) for tok in validated[start : start + IDS_PER_TEXT_LINE])
        for start in range(0, len(validated), IDS_PER_TEXT_LINE)
    )
    return "\n".join(lines) + "\n"


def serialize_shortlist_binary(
    ids: Sequence[int],
    *,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
    min_size: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
) -> bytes:
    """Serialize validated shortlist IDs as packed little-endian uint32 (<I)."""
    validated = validate_shortlist_ids(ids, vocab_size=vocab_size, min_size=min_size)
    return struct.pack(f"<{len(validated)}I", *validated)


def parse_shortlist_binary(
    raw: bytes,
    *,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
    min_size: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
    expected_size: int | None = None,
) -> list[int]:
    """Parse and validate packed little-endian uint32 (<I) shortlist bytes."""
    if not raw or (len(raw) % UINT32_BYTES) != 0:
        raise GoldenError(f"binary shortlist byte length {len(raw)} must be a positive multiple of {UINT32_BYTES}")
    count = len(raw) // UINT32_BYTES
    unpacked = list(struct.unpack(f"<{count}I", raw))
    return validate_shortlist_ids(unpacked, vocab_size=vocab_size, min_size=min_size, expected_size=expected_size)


def load_qwen4_tiktoken_encoder(tiktoken_path: Path) -> Callable[[str], list[int]]:
    """Load Qwen4's tiktoken.model into a fast encode_ordinary callable."""
    if _TIKTOKEN is None or _LOAD_TIKTOKEN_BPE is None:
        raise GoldenError("tiktoken (warp-golden[hf]) is required to calibrate from tiktoken.model")
    resolved = tiktoken_path.resolve()
    if not resolved.is_file():
        raise GoldenError(f"missing tiktoken.model file: {resolved}")

    mergeable_ranks: dict[bytes, int] = _LOAD_TIKTOKEN_BPE(str(resolved))
    if len(mergeable_ranks) != QWEN4_NUM_BASE_TOKENS:
        raise GoldenError(
            f"unexpected tiktoken.model base token count {len(mergeable_ranks)} != {QWEN4_NUM_BASE_TOKENS}"
        )
    special_tokens = {
        f"<|reserved_token_{tid}|>": tid for tid in range(QWEN4_NUM_BASE_TOKENS, QWEN4_DFLASH2_VOCAB_SIZE)
    }
    encoding = _TIKTOKEN.Encoding(
        name=resolved.name,
        pat_str=_QWEN4_TIKTOKEN_PAT_STR,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )

    def _encode(text: str) -> list[int]:
        return [int(tok) for tok in encoding.encode_ordinary(text)]

    return _encode


def _collect_corpus_texts(corpus_paths: Sequence[Path], *, include_default_corpus: bool) -> list[str]:
    texts: list[str] = list(DEFAULT_CALIBRATION_CORPUS) if include_default_corpus else []
    for path in corpus_paths:
        resolved = path.resolve()
        if resolved.is_file():
            texts.append(resolved.read_text(encoding="utf-8", errors="replace"))
        elif resolved.is_dir():
            texts.extend(
                child.read_text(encoding="utf-8", errors="replace")
                for child in sorted(resolved.rglob("*"))
                if child.is_file() and child.suffix.lower() in _CORPUS_EXTENSIONS
            )
        else:
            raise GoldenError(f"corpus path does not exist: {path}")
    return texts


def _count_corpus_tokens(
    encode_fn: Callable[[str], Sequence[int]],
    texts: Sequence[str],
    vocab_size: int,
) -> tuple[Counter[int], int]:
    counts: Counter[int] = Counter()
    total_observed = 0
    for sample in texts:
        for raw_tok in encode_fn(sample):
            tok = int(raw_tok)
            if 0 <= tok < vocab_size:
                counts[tok] += 1
                total_observed += 1
    return counts, total_observed


def calibrate_dflash2_shortlist(  # noqa: PLR0913
    encode_fn: Callable[[str], Sequence[int]],
    texts: Sequence[str],
    *,
    shortlist_size: int = DFLASH2_SHORTLIST_BASE_SIZE,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
    pinned_special_ids: Sequence[int] = QWEN4_SPECIAL_CONTROL_IDS,
    min_size: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
) -> tuple[list[int], dict[str, int]]:
    """Build a frequency-ranked, deduplicated, strictly ascending shortlist with pinned ASCII + control IDs."""
    if shortlist_size < min_size or shortlist_size > vocab_size:
        raise GoldenError(f"shortlist_size ({shortlist_size}) must lie in [{min_size}, {vocab_size}]")

    pinned = set(range(min(ASCII_BYTE_COUNT, vocab_size))) | {
        int(tok) for tok in pinned_special_ids if 0 <= tok < vocab_size
    }
    if len(pinned) > shortlist_size:
        raise GoldenError(f"pinned token count ({len(pinned)}) exceeds shortlist_size ({shortlist_size})")

    counts, total_observed = _count_corpus_tokens(encode_fn, texts, vocab_size)
    selected: set[int] = set(pinned)
    ranked_observed = sorted(
        (tok for tok in counts if tok not in selected),
        key=lambda tok: (-counts[tok], tok),
    )
    selected.update(ranked_observed[: shortlist_size - len(selected)])

    # Backfill remaining slots in ascending base BPE rank order (lowest rank == highest BPE merge frequency).
    if len(selected) < shortlist_size:
        remaining = [candidate for candidate in range(vocab_size) if candidate not in selected]
        selected.update(remaining[: shortlist_size - len(selected)])

    sorted_ids = validate_shortlist_ids(
        sorted(selected),
        vocab_size=vocab_size,
        min_size=min_size,
        expected_size=shortlist_size,
    )
    calib_meta = {
        "observed_corpus_tokens": total_observed,
        "observed_unique_tokens": len(counts),
        "pinned_count": len(pinned),
    }
    return sorted_ids, calib_meta


def export_dflash2_shortlist(  # noqa: PLR0913
    ids: Sequence[int],
    output_text_path: Path,
    *,
    binary_output_path: Path | None = None,
    stats_json_path: Path | None = None,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
    min_size: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
    source: str = "calibrated",
    extra_stats: dict[str, Any] | None = None,
) -> ShortlistExportResult:
    """Validate and write clean text shortlist, optional <I binary, and optional stats JSON."""
    validated = validate_shortlist_ids(ids, vocab_size=vocab_size, min_size=min_size)
    text_payload = format_shortlist_text(
        validated, vocab_size=vocab_size, min_size=min_size, comment=f"source={source}"
    )
    text_bytes = text_payload.encode("utf-8")
    bin_bytes = serialize_shortlist_binary(validated, vocab_size=vocab_size, min_size=min_size)

    output_text_path.parent.mkdir(parents=True, exist_ok=True)
    output_text_path.write_bytes(text_bytes)
    if binary_output_path is not None:
        binary_output_path.parent.mkdir(parents=True, exist_ok=True)
        binary_output_path.write_bytes(bin_bytes)

    id_set = set(validated)
    ascii_covered = sum(1 for tok in range(min(ASCII_BYTE_COUNT, vocab_size)) if tok in id_set)
    special_covered = sum(1 for tok in QWEN4_SPECIAL_CONTROL_IDS if tok < vocab_size and tok in id_set)
    stats: dict[str, Any] = {
        "n_vocab": vocab_size,
        "shortlist_size": len(validated),
        "ctx_ring_rows": DFLASH2_CTX_RING_ROWS,
        "padded_rows": padded_shortlist_rows(len(validated)),
        "min_id": validated[0],
        "max_id": validated[-1],
        "ascii_0_127_covered": ascii_covered,
        "special_control_covered": special_covered,
        "binary_bytes": len(bin_bytes),
        "sha256_text": hashlib.sha256(text_bytes).hexdigest(),
        "sha256_bin": hashlib.sha256(bin_bytes).hexdigest(),
        "source": source,
    }
    if extra_stats:
        stats.update(extra_stats)

    if stats_json_path is not None:
        stats_json_path.parent.mkdir(parents=True, exist_ok=True)
        stats_json_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    return ShortlistExportResult(ids=tuple(validated), stats=stats)


def capture_dflash2_vocab(  # noqa: PLR0913
    output_text_path: Path,
    *,
    import_text_path: Path | None = None,
    tiktoken_path: Path | None = None,
    model_dir: Path | None = None,
    corpus_paths: Sequence[Path] = (),
    include_default_corpus: bool = True,
    binary_output_path: Path | None = None,
    stats_json_path: Path | None = None,
    shortlist_size: int = DFLASH2_SHORTLIST_BASE_SIZE,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
) -> ShortlistExportResult:
    """Import/validate an existing shortlist file OR calibrate a new one from Qwen4 tiktoken.model."""
    if import_text_path is not None:
        resolved_in = import_text_path.resolve()
        if not resolved_in.is_file():
            raise GoldenError(f"missing shortlist text file: {resolved_in}")
        ids, _ = parse_shortlist_text(resolved_in.read_text(encoding="utf-8"), vocab_size=vocab_size)
        return export_dflash2_shortlist(
            ids,
            output_text_path,
            binary_output_path=binary_output_path,
            stats_json_path=stats_json_path,
            vocab_size=vocab_size,
            source=f"import:{resolved_in.name}",
        )

    if tiktoken_path is not None:
        resolved_tiktoken = tiktoken_path.resolve()
    elif model_dir is not None:
        resolved_tiktoken = model_dir.resolve() / "tiktoken.model"
    else:
        resolved_tiktoken = resolve_default_qwen4_35b_snapshot() / "tiktoken.model"

    encode_fn = load_qwen4_tiktoken_encoder(resolved_tiktoken)
    texts = _collect_corpus_texts(corpus_paths, include_default_corpus=include_default_corpus)
    ids, calib_meta = calibrate_dflash2_shortlist(
        encode_fn,
        texts,
        shortlist_size=shortlist_size,
        vocab_size=vocab_size,
    )
    return export_dflash2_shortlist(
        ids,
        output_text_path,
        binary_output_path=binary_output_path,
        stats_json_path=stats_json_path,
        vocab_size=vocab_size,
        source=f"calibrated:{resolved_tiktoken.name}",
        extra_stats=calib_meta,
    )


def add_dflash2_vocab_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach shared CLI arguments for capture-dflash2-vocab / warp-golden-capture-dflash2-vocab."""
    parser.add_argument(
        "--import-text",
        type=Path,
        default=None,
        help="Validate and re-export an existing '# n_vocab=248320' shortlist text file instead of calibrating.",
    )
    parser.add_argument(
        "--tiktoken",
        type=Path,
        default=None,
        help="Path to Qwen4 tiktoken.model for frequency calibration.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional local Qwen4 checkpoint directory containing tiktoken.model (defaults to HF cache).",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        action="append",
        default=[],
        help="Optional prose/code file or directory to include in frequency calibration (repeatable).",
    )
    parser.add_argument(
        "--no-default-corpus",
        action="store_true",
        help="Exclude built-in calibration corpus when calibrating from --corpus inputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output validated shortlist text file path.",
    )
    parser.add_argument(
        "--binary-output",
        type=Path,
        default=None,
        help="Optional packed little-endian uint32 (<I) binary output path.",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=None,
        help="Optional JSON statistics output path.",
    )
    parser.add_argument(
        "--shortlist-size",
        type=int,
        default=DFLASH2_SHORTLIST_BASE_SIZE,
        help="Target shortlist size for calibration (default 24000).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=QWEN4_DFLASH2_VOCAB_SIZE,
        help="Target vocabulary size (default 248320).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warp-golden-capture-dflash2-vocab",
        description="Calibrate or validate a Qwen4 DFlash 2 draft vocabulary shortlist.",
    )
    add_dflash2_vocab_arguments(parser)
    return parser


def run_cli(argv: list[str]) -> int:
    args = _build_parser().parse_args(argv)
    try:
        res = capture_dflash2_vocab(
            args.output,
            import_text_path=args.import_text,
            tiktoken_path=args.tiktoken,
            model_dir=args.model_dir,
            corpus_paths=args.corpus,
            include_default_corpus=not args.no_default_corpus,
            binary_output_path=args.binary_output,
            stats_json_path=args.stats_json,
            shortlist_size=args.shortlist_size,
            vocab_size=args.vocab_size,
        )
        print(f"wrote DFlash 2 shortlist ({len(res.ids)} ids, padded={res.stats['padded_rows']}) to {args.output}")
    except GoldenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(run_cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
