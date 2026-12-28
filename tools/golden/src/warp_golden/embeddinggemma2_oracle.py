"""Clean-room Hugging Face golden oracle for google/embeddinggemma-2 (text + PLE + vision + audio + retrieval)."""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ml_dtypes  # Registers NumPy's bfloat16 dtype needed by safetensors.numpy.
import numpy as np

from warp_golden.audio_oracle import (
    RESAMPLE_LOWPASS_FILTER_WIDTH,
    RESAMPLE_METHOD,
    RESAMPLE_ROLLOFF,
    TARGET_SAMPLE_RATE,
    expected_mel_frames,
    expected_resample_len,
)
from warp_golden.package import GoldenError, sha256_file, write_sharded_package
from warp_golden.unified_embedder_oracle import _make_lowvar_rgb8, _make_textured_rgb8
from warp_golden.vision_oracle import (
    _default_revision_from_path,
    _resolve_torch_device_for,
    resolve_hf_cache_snapshot,
)

if TYPE_CHECKING:
    import torch
    from torch.utils.hooks import RemovableHandle
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model
    from transformers.models.embedding_gemma2.processing_embedding_gemma2 import EmbeddingGemma2Processor

_PIL: Any
_PIL_IMAGE: Any
try:
    import PIL as _PIL_MOD
    from PIL import Image as _PilImage

    _PIL = _PIL_MOD
    _PIL_IMAGE = _PilImage
except ModuleNotFoundError:
    _PIL = None
    _PIL_IMAGE = None

_TORCH: Any
try:
    import torch as _torch_mod

    _TORCH = _torch_mod
except ModuleNotFoundError:
    _TORCH = None

_TORCHAUDIO: Any
try:
    _TORCHAUDIO = importlib.import_module("torchaudio")
except ModuleNotFoundError:
    _TORCHAUDIO = None

_TORCHVISION: Any
try:
    _TORCHVISION = importlib.import_module("torchvision")
except ModuleNotFoundError:
    _TORCHVISION = None

_TRANSFORMERS: Any
_EMBED_GEMMA2_MOD: Any
_EMBED_GEMMA2_PROC_MOD: Any
try:
    import transformers as _transformers_mod
    from transformers.models.embedding_gemma2 import (
        modeling_embedding_gemma2 as _embed_gemma2_mod,
    )
    from transformers.models.embedding_gemma2 import (
        processing_embedding_gemma2 as _embed_gemma2_proc_mod,
    )

    _TRANSFORMERS = _transformers_mod
    _EMBED_GEMMA2_MOD = _embed_gemma2_mod
    _EMBED_GEMMA2_PROC_MOD = _embed_gemma2_proc_mod
except ModuleNotFoundError:
    _TRANSFORMERS = None
    _EMBED_GEMMA2_MOD = None
    _EMBED_GEMMA2_PROC_MOD = None

DEFAULT_EMBEDDINGGEMMA2_REPO_ID = "google/embeddinggemma-2"
DEFAULT_EMBEDDINGGEMMA2_SEED = 20260420
HF_CACHE_MODEL_DIR = "models--google--embeddinggemma-2"

MRL_DIMS: tuple[int, ...] = (768, 512, 256, 128)
EMBEDDING_DIM = 768
TEXT_SWA_LAYER_IDX = 0
TEXT_GLOBAL_LAYER_IDX = 5
SWA_WINDOW_RADIUS = 512
SWA_BOUNDARY_SEQ_LEN = 640

VISION_PATCH_SIZE = 16
VISION_POOLING_KERNEL = 3
VISION_MODEL_PATCH_SIZE = VISION_PATCH_SIZE * VISION_POOLING_KERNEL  # 48
VISION_FIRST_LAYER_IDX = 0
VISION_LAST_LAYER_IDX = 15
RGB_IMAGE_NDIM = 3
RGB_CHANNELS = 3

AUDIO_MEL_BINS = 128
AUDIO_SSCP_NUM_LAYERS = 2
AUDIO_SSCP_KERNEL = 3
AUDIO_SSCP_STRIDE = 2
AUDIO_SSCP_PADDING = 1
AUDIO_MAX_SOFT_TOKENS = 750
AUDIO_30S_SAMPLES = 480_000
AUDIO_30S_MEL_FRAMES = 2_999
AUDIO_WAVEFORM_NDIM = 1

MEDIA_KIND_IMAGE_RGB8 = "image_rgb8"
MEDIA_KIND_AUDIO_MEL128 = "audio_mel128"
MEDIA_KIND_ID_IMAGE_RGB8 = 1
MEDIA_KIND_ID_AUDIO_MEL128 = 3

RETRIEVAL_FIXTURE_FILENAME = "retrieval_fixture.json"
RETRIEVAL_SCHEMA_VERSION = 1
RETRIEVAL_NDCG_K = 10
RETRIEVAL_MM_NDCG_K = 4
L2_NORM_TOL = 1e-5
_TWO_PI = 2.0 * math.pi
_MIN_EXPECTED_COSINE_NDIM = 2

_TEXT_QUERY_PROMPT = "task: search result | query: What is Blackwell sm_120 memory bandwidth?"
_TEXT_DOC_PROMPT = (
    "title: none | text: NVIDIA Blackwell sm_120 GPUs such as the RTX 5060 Ti pair "
    "36 streaming multiprocessors with 16 GB of GDDR7 memory delivering 448 GB/s of peak memory bandwidth."
)

SHORT_TEXT_CASES: tuple[tuple[str, str], ...] = (
    ("text_query", _TEXT_QUERY_PROMPT),
    ("text_doc", _TEXT_DOC_PROMPT),
)

_SWA_BOUNDARY_SEGMENTS: tuple[str, ...] = (
    "task: search result | query: Compare Blackwell sm_120 GPU architecture with legacy Turing memory systems. ",
    "Section 1 covers GDDR7 28 Gbps signaling, 128-bit bus geometry, and 448 GB/s aggregate bandwidth. ",
    "Section 2 analyzes CUDA 13.1 Green Contexts, cuDevSmResourceSplit alignment, and BACKFILL partitions. ",
    "Section 3 details two-level VMM arenas with 2 MiB physical granules and zero-page demand mapping. ",
    "Section 4 explains bidirectional sliding window attention using inclusive radius abs(q - k) <= 512. ",
    "Section 5 reviews Split-D head dimension 512 cooperative warp reductions inside 99 KiB shared memory. ",
    "Section 6 documents projection-only per-layer embeddings scaled by 512^-0.5 and gated by GeGLU. ",
    "Section 7 examines 16-layer Gemma4ViT vision towers with 3x3 spatial pooling up to 280 soft tokens. ",
    "Section 8 specifies Universal Speech Model Conformer blocks with 12x24 causal-left local attention. ",
    "Section 9 describes 480 ClippableLinear scalar bounds and FP32 softplus per-dimension query scaling. ",
    "Section 10 validates Matryoshka Representation Learning truncation across 768, 512, 256, and 128 dimensions. ",
    "Section 11 defines hybrid two-stage reranking combining dense cosine pre-filtering with cross-encoder margins. ",
    "Section 12 confirms zero NaN outputs, deterministic L2 normalization, and lock-free SPSC ring dispatch. ",
)


@dataclass(frozen=True, slots=True)
class _VisionCaseSpec:
    case_id: str
    height: int
    width: int
    kind: str


@dataclass(frozen=True, slots=True)
class _AudioCaseSpec:
    case_id: str
    orig_sr: int
    src_len: int
    kind: str
    capture_tower_stages: bool


@dataclass(frozen=True, slots=True)
class _RetrievalQuerySpec:
    query_id: str
    task: str
    task_prompt: str
    raw_text: str

    @property
    def prompt_text(self) -> str:
        return f"{self.task_prompt}{self.raw_text}"


@dataclass(frozen=True, slots=True)
class _RetrievalDocSpec:
    doc_id: str
    task_prompt: str
    raw_text: str

    @property
    def prompt_text(self) -> str:
        return f"{self.task_prompt}{self.raw_text}"


@dataclass(frozen=True, slots=True)
class _MultimodalPairSpec:
    pair_id: str
    modality: str
    caption: str
    seed_offset: int
    height: int = 0
    width: int = 0
    pattern: str = ""
    orig_sr: int = TARGET_SAMPLE_RATE
    src_len: int = 0
    freq_hz: float = 0.0


@dataclass(frozen=True, slots=True)
class _OracleRuntime:
    model: EmbeddingGemma2Model
    processor: EmbeddingGemma2Processor
    device: torch.device


VISION_CASE_SPECS: tuple[_VisionCaseSpec, ...] = (
    _VisionCaseSpec("vis_textured", 240, 336, "textured"),
    _VisionCaseSpec("vis_smooth_lowvar", 144, 144, "lowvar"),
)

AUDIO_CASE_SPECS: tuple[_AudioCaseSpec, ...] = (
    _AudioCaseSpec("aud_short_44k", 44_100, 35_280, "speech", capture_tower_stages=True),
    _AudioCaseSpec("aud_medium_48k", 48_000, 192_000, "chirp", capture_tower_stages=True),
    _AudioCaseSpec("aud_long_30s", TARGET_SAMPLE_RATE, AUDIO_30S_SAMPLES, "speech", capture_tower_stages=False),
    _AudioCaseSpec("aud_silence", TARGET_SAMPLE_RATE, 8_000, "silence", capture_tower_stages=False),
)

TRIMODAL_CASE_ID = "e2e_trimodal"
TRIMODAL_PROMPT_TEXT = (
    "Visual inspection of the scene <|image|> combined with the acoustic signature <|audio|> "
    "summarizes this multimodal sample."
)
TRIMODAL_IMG_SHAPE = (192, 240)
TRIMODAL_AUDIO_ORIG_SR = 48_000
TRIMODAL_AUDIO_SRC_LEN = 48_000

_DOC_PREFIX = "title: none | text: "

RETRIEVAL_QUERIES: tuple[_RetrievalQuerySpec, ...] = (
    _RetrievalQuerySpec(
        "q0",
        "Retrieval",
        "task: search result | query: ",
        "What is the memory bandwidth and VRAM capacity of NVIDIA RTX 5060 Ti Blackwell sm_120?",
    ),
    _RetrievalQuerySpec(
        "q1",
        "Retrieval",
        "task: search result | query: ",
        "How do CUDA 13.1 Green Contexts partition SMs with BACKFILL for isolated pipelines?",
    ),
    _RetrievalQuerySpec(
        "q2",
        "CodeRetrieval",
        "task: code retrieval | query: ",
        "CUDA warp shuffle reduction kernel for computing FP32 RMSNorm variance across lanes",
    ),
    _RetrievalQuerySpec(
        "q3",
        "CodeRetrieval",
        "task: code retrieval | query: ",
        "C++20 lock-free single-producer single-consumer ring buffer using memory_order_acquire and release",
    ),
    _RetrievalQuerySpec(
        "q4",
        "QuestionAnswering",
        "task: question answering | query: ",
        "Why must embeddings be L2 re-normalized after Matryoshka Representation Learning truncation?",
    ),
    _RetrievalQuerySpec(
        "q5",
        "QuestionAnswering",
        "task: question answering | query: ",
        "How does the USM Conformer audio encoder compute causal-left 12x24 local relative attention?",
    ),
    _RetrievalQuerySpec(
        "q6",
        "FactChecking",
        "task: fact checking | query: ",
        "EmbeddingGemma 2 applies task prompt prefixes to image and audio multimodal inputs.",
    ),
    _RetrievalQuerySpec(
        "q7",
        "FactChecking",
        "task: fact checking | query: ",
        "EmbeddingGemma 2 uses BF16 weights rather than FP16 because activations exceed 65504.",
    ),
)

RETRIEVAL_DOCUMENTS: tuple[_RetrievalDocSpec, ...] = (
    _RetrievalDocSpec(
        "d0",
        _DOC_PREFIX,
        "The NVIDIA RTX 5060 Ti based on Blackwell sm_120 features 36 streaming multiprocessors and "
        "16 GB of GDDR7 VRAM delivering 448 GB/s of memory bandwidth over a 128-bit memory bus.",
    ),
    _RetrievalDocSpec(
        "d1",
        _DOC_PREFIX,
        "Blackwell GPUs introduce native FP4 and FP8 Tensor Core MMA instructions alongside improved "
        "L2 cache throughput for quantized matrix multiplication workloads.",
    ),
    _RetrievalDocSpec(
        "d2",
        _DOC_PREFIX,
        "CUDA 13.1 cuDevSmResourceSplit divides device SMs into an aligned partition for high-priority "
        "embeddings and a CU_DEV_SM_RESOURCE_GROUP_BACKFILL partition for the main LLM pipeline.",
    ),
    _RetrievalDocSpec(
        "d3",
        _DOC_PREFIX,
        "On GPUs with fewer than 64 SMs, cooperative intra-layer preemption yields between segmented "
        "decode graphlets so P0-Ultra embedding requests stay under 2 milliseconds.",
    ),
    _RetrievalDocSpec(
        "d4",
        _DOC_PREFIX,
        "__device__ float warp_sum_sq(float v) { float s = v * v; for (int off = 16; off > 0; off >>= 1) "
        "s += __shfl_down_sync(0xffffffffu, s, off); return rsqrtf(s / float(dim) + eps); }",
    ),
    _RetrievalDocSpec(
        "d5",
        _DOC_PREFIX,
        "In CUDA shared memory reductions, __syncthreads() synchronizes partial warp sums across a "
        "thread block before writing normalized BF16 outputs back to global memory.",
    ),
    _RetrievalDocSpec(
        "d6",
        _DOC_PREFIX,
        "template <typename T, size_t N> bool SpscRing::try_push(const T& item) { "
        "auto h = head_.load(std::memory_order_relaxed); auto next = (h + 1) % N; "
        "if (next == tail_.load(std::memory_order_acquire)) return false; "
        "buf_[h] = item; head_.store(next, std::memory_order_release); return true; }",
    ),
    _RetrievalDocSpec(
        "d7",
        _DOC_PREFIX,
        "Linux eventfd integrates with epoll and Tokio AsyncFd to wake an asynchronous Rust reactor "
        "immediately when a background C++ worker pushes completion events.",
    ),
    _RetrievalDocSpec(
        "d8",
        _DOC_PREFIX,
        "Matryoshka Representation Learning slices a 768-dimensional vector down to 512, 256, or 128 "
        "leading coordinates. Slicing drops tail energy so the truncated subvector no longer has unit "
        "norm and must be L2 re-normalized before cosine similarity comparison.",
    ),
    _RetrievalDocSpec(
        "d9",
        _DOC_PREFIX,
        "Mean pooling averages projected token hidden states across all non-padding sequence positions "
        "before applying final unit-sphere L2 normalization.",
    ),
    _RetrievalDocSpec(
        "d10",
        _DOC_PREFIX,
        "The Universal Speech Model Conformer encoder uses 12x24 causal-left local attention with "
        "FP32 softplus per-dimension query scaling, k_scale = ln(1+e)/ln(2), relative sinusoidal "
        "key bias R[12 - dist], logit softcapping at 50.0, and -1e9 masking outside the causal window.",
    ),
    _RetrievalDocSpec(
        "d11",
        _DOC_PREFIX,
        "Two stride-2 3x3 Conv2d subsampling layers with LayerNorm and ReLU reduce 128-bin log-Mel "
        "spectrograms by 4x in time, turning 2999 frames of 30-second audio into 750 soft tokens.",
    ),
    _RetrievalDocSpec(
        "d12",
        _DOC_PREFIX,
        "For EmbeddingGemma 2, task_prompt strings such as retrieval or code prefixes must only be "
        "prepended to pure text inputs; image, audio, and interleaved multimodal inputs must never "
        "include a task prompt.",
    ),
    _RetrievalDocSpec(
        "d13",
        _DOC_PREFIX,
        "Gemma 4 vision encoders split resized RGB8 images into 16x16 patches and apply 3x3 spatial "
        "pooling to produce up to 280 vision soft tokens wrapped in BOI and EOI markers.",
    ),
    _RetrievalDocSpec(
        "d14",
        _DOC_PREFIX,
        "EmbeddingGemma 2 weights and activations require BF16 precision and strictly forbid FP16 "
        "because intermediate Conformer and transformer magnitudes exceed the 65504 FP16 maximum.",
    ),
    _RetrievalDocSpec(
        "d15",
        _DOC_PREFIX,
        "Safetensors manifests record per-file SHA-256 checksums, tensor shapes, and dtypes so golden "
        "verification detects file corruption or non-finite NaN and Inf values.",
    ),
)

# Graded relevance matrix [8 queries x 16 documents] with labels in {0, 1, 2}.
RETRIEVAL_QRELS: tuple[tuple[int, ...], ...] = (
    (2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # q0: RTX 5060 Ti Blackwell bandwidth
    (0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # q1: Green Contexts BACKFILL
    (0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # q2: CUDA warp shuffle RMSNorm
    (0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0),  # q3: C++20 SPSC ring buffer
    (0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0),  # q4: MRL truncation + L2 renorm
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 0, 0),  # q5: USM Conformer 12x24 attention
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0),  # q6: task_prompt text-only rule
    (0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0),  # q7: BF16 vs FP16 overflow
)

MULTIMODAL_RETRIEVAL_PAIRS: tuple[_MultimodalPairSpec, ...] = (
    _MultimodalPairSpec(
        pair_id="mm_img_stripes",
        modality="image",
        caption="Horizontal red and blue striped geometric pattern with sharp color bands.",
        seed_offset=701,
        height=144,
        width=144,
        pattern="stripes",
    ),
    _MultimodalPairSpec(
        pair_id="mm_img_checker",
        modality="image",
        caption="High-contrast green and yellow checkerboard grid of alternating squares.",
        seed_offset=702,
        height=144,
        width=144,
        pattern="checker",
    ),
    _MultimodalPairSpec(
        pair_id="mm_aud_low_tone",
        modality="audio",
        caption="Steady low-pitched bass musical hum with warm harmonic resonance.",
        seed_offset=703,
        orig_sr=44_100,
        src_len=44_100,
        freq_hz=160.0,
    ),
    _MultimodalPairSpec(
        pair_id="mm_aud_high_chirp",
        modality="audio",
        caption="Rising high-frequency whistle chirp sweeping rapidly upward in pitch.",
        seed_offset=704,
        orig_sr=48_000,
        src_len=48_000,
        freq_hz=3_200.0,
    ),
)

MULTIMODAL_QRELS: tuple[tuple[int, ...], ...] = (
    (2, 0, 0, 0),
    (0, 2, 0, 0),
    (0, 0, 2, 0),
    (0, 0, 0, 2),
)


def _require_embeddinggemma2_hf_deps(operation: str) -> None:
    missing = [
        name
        for name, mod in (
            ("pillow", _PIL),
            ("torch", _TORCH),
            ("torchaudio", _TORCHAUDIO),
            ("torchvision", _TORCHVISION),
            ("transformers (embedding_gemma2)", _EMBED_GEMMA2_MOD),
            ("transformers (embedding_gemma2 processor)", _EMBED_GEMMA2_PROC_MOD),
        )
        if mod is None
    ]
    if missing:
        joined = ", ".join(missing)
        raise GoldenError(
            f"{operation} requires the optional 'hf' extra (missing: {joined}); "
            "install with `uv sync --project tools --extra hf`"
        )


def resolve_default_embeddinggemma2_snapshot() -> Path:
    """Resolve the local Hugging Face cache snapshot for google/embeddinggemma-2."""
    return resolve_hf_cache_snapshot(HF_CACHE_MODEL_DIR)


def _resolve_torch_device(device: str) -> torch.device:
    return _resolve_torch_device_for(device, _TORCH)


def compute_sscp(mel_frames: int) -> int:
    """Compute exact USM Conformer SSCP subsampled soft token count for a mel frame count."""
    if mel_frames <= 0:
        raise GoldenError(f"mel_frames must be positive, got {mel_frames}")
    length = mel_frames
    for _ in range(AUDIO_SSCP_NUM_LAYERS):
        length = (length + 2 * AUDIO_SSCP_PADDING - AUDIO_SSCP_KERNEL) // AUDIO_SSCP_STRIDE + 1
    return length


def compute_ndcg_at_k(relevances: Sequence[float], k: int = RETRIEVAL_NDCG_K) -> float:
    """Compute standard exponential-gain nDCG@k for graded relevance labels."""
    if k <= 0:
        raise GoldenError(f"k must be positive, got {k}")
    if not relevances:
        raise GoldenError("relevances must be non-empty")
    rel_list = [float(r) for r in relevances]
    if any(not math.isfinite(r) or r < 0.0 for r in rel_list):
        raise GoldenError("relevances must contain finite non-negative numbers")

    dcg = sum((math.pow(2.0, rel) - 1.0) / math.log2(rank + 2.0) for rank, rel in enumerate(rel_list[:k]))
    ideal = sorted(rel_list, reverse=True)[:k]
    idcg = sum((math.pow(2.0, rel) - 1.0) / math.log2(rank + 2.0) for rank, rel in enumerate(ideal))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def pool_and_mrl_normalize(
    projected_tokens: np.ndarray,
    *,
    attention_mask: np.ndarray | None = None,
    dims: Sequence[int] = MRL_DIMS,
) -> dict[int, np.ndarray]:
    """Mean-pool [T, D] token embeddings and compute FP32 sliced+L2-normalized MRL vectors."""
    arr = np.asarray(projected_tokens, dtype=np.float32)
    if arr.ndim != _MIN_EXPECTED_COSINE_NDIM or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise GoldenError(f"expected non-empty 2D projected_tokens [T, D], got shape {list(arr.shape)}")
    if not bool(np.isfinite(arr).all()):
        raise GoldenError("projected_tokens contains non-finite values")

    if attention_mask is None:
        pooled = arr.mean(axis=0, dtype=np.float32)
    else:
        mask = np.asarray(attention_mask, dtype=np.float32).reshape(-1)
        if mask.shape[0] != arr.shape[0]:
            raise GoldenError(
                f"attention_mask length {mask.shape[0]} does not match projected_tokens rows {arr.shape[0]}"
            )
        weight_sum = float(mask.sum(dtype=np.float32))
        if weight_sum <= 0.0:
            raise GoldenError("attention_mask has no active tokens")
        pooled = (arr * mask[:, None]).sum(axis=0, dtype=np.float32) / np.float32(weight_sum)

    embed_dim = int(pooled.shape[0])
    results: dict[int, np.ndarray] = {}
    for dim in dims:
        if dim <= 0 or dim > embed_dim:
            raise GoldenError(f"invalid MRL dimension {dim} for embedding width {embed_dim}")
        sliced = np.ascontiguousarray(pooled[:dim], dtype=np.float32)
        norm = float(np.linalg.norm(sliced))
        if not math.isfinite(norm) or norm == 0.0:
            raise GoldenError(f"zero or non-finite L2 norm for MRL dim {dim}")
        unit = np.ascontiguousarray(sliced / np.float32(norm), dtype=np.float32)
        unit_norm = float(np.linalg.norm(unit))
        if not bool(np.isfinite(unit).all()) or abs(unit_norm - 1.0) > L2_NORM_TOL:
            raise GoldenError(f"L2 normalization drift for MRL dim {dim}: norm={unit_norm}")
        results[dim] = unit
    return results


def evaluate_retrieval_ndcg(
    query_embeds: np.ndarray,
    doc_embeds: np.ndarray,
    qrels: Sequence[Sequence[float]],
    *,
    k: int = RETRIEVAL_NDCG_K,
) -> tuple[list[list[float]], list[list[int]], list[float], float]:
    """Compute cosine similarity matrix, exact top-K rankings, and nDCG@k scores."""
    q_arr = np.asarray(query_embeds, dtype=np.float64)
    d_arr = np.asarray(doc_embeds, dtype=np.float64)
    if q_arr.ndim != _MIN_EXPECTED_COSINE_NDIM or d_arr.ndim != _MIN_EXPECTED_COSINE_NDIM:
        raise GoldenError("query_embeds and doc_embeds must be 2D matrices")
    if q_arr.shape[1] != d_arr.shape[1]:
        raise GoldenError(f"embedding dimension mismatch: queries={q_arr.shape[1]}, docs={d_arr.shape[1]}")
    if len(qrels) != int(q_arr.shape[0]):
        raise GoldenError(f"qrels row count {len(qrels)} != query count {q_arr.shape[0]}")

    q_norms = np.linalg.norm(q_arr, axis=1, keepdims=True)
    d_norms = np.linalg.norm(d_arr, axis=1, keepdims=True)
    if bool(np.any(q_norms == 0.0)) or bool(np.any(d_norms == 0.0)):
        raise GoldenError("zero-norm embedding encountered during retrieval evaluation")
    sim_matrix = (q_arr / q_norms) @ (d_arr / d_norms).T

    cosine_rows: list[list[float]] = []
    rankings: list[list[int]] = []
    per_query_ndcg: list[float] = []
    num_docs = int(d_arr.shape[0])
    for row_idx in range(int(q_arr.shape[0])):
        row_qrels = qrels[row_idx]
        if len(row_qrels) != num_docs:
            raise GoldenError(f"qrels[{row_idx}] length {len(row_qrels)} != doc count {num_docs}")
        scores = [float(v) for v in sim_matrix[row_idx]]
        order = sorted(range(num_docs), key=lambda doc_idx: (-scores[doc_idx], doc_idx))
        ordered_rels = [float(row_qrels[doc_idx]) for doc_idx in order]
        cosine_rows.append(scores)
        rankings.append(order)
        per_query_ndcg.append(compute_ndcg_at_k(ordered_rels, k=k))

    mean_ndcg = sum(per_query_ndcg) / len(per_query_ndcg) if per_query_ndcg else 0.0
    return cosine_rows, rankings, per_query_ndcg, mean_ndcg


def _bf16_tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    u16 = tensor.detach().to(device="cpu", dtype=_TORCH.bfloat16).contiguous().view(_TORCH.uint16).numpy()
    return np.ascontiguousarray(u16).view(ml_dtypes.bfloat16)


def _f32_tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().to(device="cpu", dtype=_TORCH.float32).numpy(), dtype=np.float32)


def _make_output_hook(
    captured: dict[str, torch.Tensor],
    key: str,
) -> Callable[[torch.nn.Module, tuple[object, ...], torch.Tensor | tuple[object, ...]], None]:
    def _fn(_mod: torch.nn.Module, _inp: tuple[object, ...], out: torch.Tensor | tuple[object, ...]) -> None:
        raw: object = out[0] if isinstance(out, tuple) and out else out
        if not isinstance(raw, _TORCH.Tensor):
            raise GoldenError(f"unexpected non-tensor hook output for '{key}'")
        captured[key] = raw.detach()

    return _fn


def _make_pair_output_hook(
    captured: dict[str, tuple[torch.Tensor, torch.Tensor]],
    key: str,
) -> Callable[[torch.nn.Module, tuple[object, ...], tuple[object, ...]], None]:
    def _fn(_mod: torch.nn.Module, _inp: tuple[object, ...], out: tuple[object, ...]) -> None:
        if (
            not isinstance(out, tuple)
            or len(out) < _MIN_EXPECTED_COSINE_NDIM
            or not isinstance(out[0], _TORCH.Tensor)
            or not isinstance(out[1], _TORCH.Tensor)
        ):
            raise GoldenError(f"unexpected non-pair hook output for '{key}'")
        captured[key] = (out[0].detach(), out[1].detach())

    return _fn


def _make_input_hook(
    captured: dict[str, torch.Tensor],
    key: str,
) -> Callable[[torch.nn.Module, tuple[object, ...]], None]:
    def _fn(_mod: torch.nn.Module, inp: tuple[object, ...]) -> None:
        if not inp or not isinstance(inp[0], _TORCH.Tensor):
            raise GoldenError(f"unexpected non-tensor hook input for '{key}'")
        captured[key] = inp[0].detach()

    return _fn


def _make_pattern_rgb8(height: int, width: int, pattern: str, seed: int) -> np.ndarray:
    """Build distinct synthetic RGB8 patterns for multimodal retrieval fixtures."""
    if height <= 0 or width <= 0 or height % VISION_MODEL_PATCH_SIZE != 0 or width % VISION_MODEL_PATCH_SIZE != 0:
        raise GoldenError(f"image dimensions ({height}, {width}) must be positive multiples of 48")
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, RGB_CHANNELS), dtype=np.int16)
    if pattern == "stripes":
        band = (np.arange(height) // 16) % 2
        img[band == 0] = np.array([235, 30, 35], dtype=np.int16)
        img[band == 1] = np.array([25, 45, 235], dtype=np.int16)
    elif pattern == "checker":
        ys = (np.arange(height) // 24)[:, None]
        xs = (np.arange(width) // 24)[None, :]
        mask = (ys + xs) % 2 == 0
        img[mask] = np.array([30, 215, 55], dtype=np.int16)
        img[~mask] = np.array([240, 220, 30], dtype=np.int16)
    else:
        raise GoldenError(f"unsupported synthetic image pattern '{pattern}'")
    jitter = rng.integers(-6, 7, size=(height, width, RGB_CHANNELS), dtype=np.int16)
    return np.ascontiguousarray(np.clip(img + jitter, 0, 255), dtype=np.uint8)


def _make_audio_signal(length: int, sample_rate: int, kind: str, seed: int, *, freq_hz: float = 0.0) -> np.ndarray:
    """Synthesize deterministic mono F32 audio waveform at the requested sample rate."""
    if length <= 0 or sample_rate <= 0:
        raise GoldenError(f"invalid audio synthesis parameters: length={length}, sample_rate={sample_rate}")
    if kind == "silence":
        return np.zeros(length, dtype=np.float32)

    t = np.arange(length, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    if kind == "speech":
        envelope = 0.55 + 0.45 * np.sin(_TWO_PI * 4.2 * t + 0.25)
        raw = envelope * (
            0.42 * np.sin(_TWO_PI * 145.0 * t + 0.1)
            + 0.26 * np.sin(_TWO_PI * 520.0 * t + 0.5)
            + 0.19 * np.sin(_TWO_PI * 1480.0 * t + 1.0)
            + 0.11 * np.sin(_TWO_PI * 3100.0 * t + 1.6)
        ) + rng.normal(0.0, 0.02, size=length)
    elif kind == "chirp":
        f0 = 120.0 if freq_hz <= 0.0 else freq_hz * 0.25
        f1 = min(0.42 * float(sample_rate), 6800.0 if freq_hz <= 0.0 else freq_hz)
        dur = max(float(length) / float(sample_rate), 1.0 / float(sample_rate))
        phase = _TWO_PI * (f0 * t + 0.5 * (f1 - f0) * (t * t) / dur)
        raw = 0.85 * np.sin(phase) + rng.normal(0.0, 0.015, size=length)
    elif kind == "tone":
        f = freq_hz if freq_hz > 0.0 else 180.0
        raw = 0.65 * np.sin(_TWO_PI * f * t) + 0.25 * np.sin(_TWO_PI * (2.0 * f) * t + 0.3)
    else:
        raise GoldenError(f"unsupported audio signal kind '{kind}'")

    peak = float(np.max(np.abs(raw)))
    scaled = raw * (0.85 / peak) if peak > 0.0 else raw
    return np.ascontiguousarray(scaled, dtype=np.float32)


def _resample_to_16k(waveform_f32: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample F32 waveform to 16 kHz via clean-room FP64 torchaudio sinc_interp_hann."""
    if waveform_f32.ndim != AUDIO_WAVEFORM_NDIM or waveform_f32.shape[0] <= 0:
        raise GoldenError(f"expected non-empty 1D F32 waveform, got shape {list(waveform_f32.shape)}")
    wav_f32 = np.ascontiguousarray(waveform_f32, dtype=np.float32)
    if orig_sr == TARGET_SAMPLE_RATE:
        return wav_f32

    wav_f64 = np.ascontiguousarray(wav_f32, dtype=np.float64)
    resampled = _TORCHAUDIO.functional.resample(
        _TORCH.from_numpy(wav_f64),
        orig_sr,
        TARGET_SAMPLE_RATE,
        lowpass_filter_width=RESAMPLE_LOWPASS_FILTER_WIDTH,
        rolloff=RESAMPLE_ROLLOFF,
        resampling_method=RESAMPLE_METHOD,
    )
    out = np.ascontiguousarray(resampled.numpy(), dtype=np.float32)
    exp_len = expected_resample_len(int(wav_f64.shape[0]), orig_sr, TARGET_SAMPLE_RATE)
    if out.shape != (exp_len,):
        raise GoldenError(f"torchaudio resample length mismatch: expected ({exp_len},), got {out.shape}")
    return out


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, val in batch.items():
        if isinstance(val, _TORCH.Tensor):
            moved[key] = val.to(device=device)
        else:
            moved[key] = val
    return moved


def _build_swa_boundary_input_ids(processor: EmbeddingGemma2Processor) -> list[int]:
    """Build deterministic SWA boundary token IDs of exact length S=640 (> 512)."""
    tokenizer = processor.tokenizer
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise GoldenError("tokenizer missing eos_token_id")
    full_text = "".join(_SWA_BOUNDARY_SEGMENTS * 4)
    raw_ids = [int(tid) for tid in tokenizer.encode(full_text, add_special_tokens=True)]
    if len(raw_ids) < SWA_BOUNDARY_SEQ_LEN:
        raise GoldenError(
            f"SWA boundary fixture produced only {len(raw_ids)} tokens (need at least {SWA_BOUNDARY_SEQ_LEN})"
        )
    return [*raw_ids[: SWA_BOUNDARY_SEQ_LEN - 1], int(eos_id)]


def _store_mrl_embeddings(
    shard: dict[str, np.ndarray],
    prefix: str,
    mrl: dict[int, np.ndarray],
) -> None:
    for dim in MRL_DIMS:
        shard[f"{prefix}.embed_{dim}"] = mrl[dim]


def _capture_short_text_case(
    runtime: _OracleRuntime,
    case_id: str,
    prompt_text: str,
    shard: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    batch = runtime.processor(text=prompt_text, return_tensors="pt")
    input_ids_t: torch.Tensor = batch["input_ids"]
    attn_mask_t: torch.Tensor = batch["attention_mask"]
    seq_len = int(input_ids_t.shape[1])

    lm = runtime.model.language_model
    captured: dict[str, torch.Tensor] = {}
    handles: list[RemovableHandle] = [
        lm.ple.register_forward_pre_hook(_make_input_hook(captured, "inputs_embeds")),
        lm.ple.register_forward_hook(_make_output_hook(captured, "ple_all")),
        lm.layers[TEXT_SWA_LAYER_IDX].register_forward_hook(_make_output_hook(captured, "layer0_out")),
        lm.layers[TEXT_GLOBAL_LAYER_IDX].register_forward_hook(_make_output_hook(captured, "layer5_out")),
        lm.norm.register_forward_hook(_make_output_hook(captured, "final_norm")),
    ]
    try:
        with _TORCH.inference_mode():
            out = runtime.model(**_move_batch_to_device(dict(batch), runtime.device))
            projected = out.last_hidden_state
    finally:
        for handle in handles:
            handle.remove()

    projected_np = _bf16_tensor_to_numpy(projected[0])
    mrl = pool_and_mrl_normalize(
        _f32_tensor_to_numpy(projected[0]),
        attention_mask=attn_mask_t[0].detach().cpu().numpy(),
    )

    prefix = f"text.{case_id}"
    shard[f"{prefix}.input_ids"] = np.ascontiguousarray(input_ids_t[0].detach().cpu().numpy(), dtype=np.int32)
    shard[f"{prefix}.inputs_embeds"] = _bf16_tensor_to_numpy(captured["inputs_embeds"][0])
    shard[f"{prefix}.ple_all"] = _bf16_tensor_to_numpy(captured["ple_all"][0])
    shard[f"{prefix}.layer0_out"] = _bf16_tensor_to_numpy(captured["layer0_out"][0])
    shard[f"{prefix}.layer5_out"] = _bf16_tensor_to_numpy(captured["layer5_out"][0])
    shard[f"{prefix}.final_norm"] = _bf16_tensor_to_numpy(captured["final_norm"][0])
    shard[f"{prefix}.projected_tokens"] = projected_np
    _store_mrl_embeddings(shard, prefix, mrl)

    metadata[f"{prefix}.num_tokens"] = str(seq_len)
    metadata[f"{prefix}.prompt"] = prompt_text


def _capture_swa_boundary_case(
    runtime: _OracleRuntime,
    shard: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    case_id = "text_swa_boundary"
    token_ids = _build_swa_boundary_input_ids(runtime.processor)
    if len(token_ids) <= SWA_WINDOW_RADIUS:
        raise GoldenError(f"SWA boundary length {len(token_ids)} must exceed radius {SWA_WINDOW_RADIUS}")

    input_ids_t = _TORCH.tensor([token_ids], device=runtime.device, dtype=_TORCH.long)
    attn_mask_t = _TORCH.ones((1, len(token_ids)), device=runtime.device, dtype=_TORCH.long)

    lm = runtime.model.language_model
    captured: dict[str, torch.Tensor] = {}
    handles: list[RemovableHandle] = [
        lm.layers[TEXT_SWA_LAYER_IDX].register_forward_hook(_make_output_hook(captured, "layer0_out")),
        lm.layers[TEXT_GLOBAL_LAYER_IDX].register_forward_hook(_make_output_hook(captured, "layer5_out")),
    ]
    try:
        with _TORCH.inference_mode():
            out = runtime.model(input_ids=input_ids_t, attention_mask=attn_mask_t)
            projected = out.last_hidden_state
    finally:
        for handle in handles:
            handle.remove()

    mrl = pool_and_mrl_normalize(_f32_tensor_to_numpy(projected[0]))
    prefix = f"text.{case_id}"
    shard[f"{prefix}.input_ids"] = np.asarray(token_ids, dtype=np.int32)
    shard[f"{prefix}.layer0_out"] = _bf16_tensor_to_numpy(captured["layer0_out"][0])
    shard[f"{prefix}.layer5_out"] = _bf16_tensor_to_numpy(captured["layer5_out"][0])
    _store_mrl_embeddings(shard, prefix, mrl)

    metadata[f"{prefix}.num_tokens"] = str(len(token_ids))
    metadata[f"{prefix}.swa_window_radius"] = str(SWA_WINDOW_RADIUS)


def _collect_text_shard(runtime: _OracleRuntime, metadata: dict[str, str]) -> dict[str, np.ndarray]:
    shard: dict[str, np.ndarray] = {}
    case_ids: list[str] = []
    for case_id, prompt_text in SHORT_TEXT_CASES:
        _capture_short_text_case(runtime, case_id, prompt_text, shard, metadata)
        case_ids.append(case_id)
    _capture_swa_boundary_case(runtime, shard, metadata)
    case_ids.append("text_swa_boundary")
    metadata["text_case_ids"] = ",".join(case_ids)
    return shard


def _capture_vision_case(
    runtime: _OracleRuntime,
    spec: _VisionCaseSpec,
    rgb8: np.ndarray,
    shard: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    if rgb8.ndim != RGB_IMAGE_NDIM or rgb8.shape[2] != RGB_CHANNELS:
        raise GoldenError(f"expected RGB8 image [H, W, 3], got shape {list(rgb8.shape)}")
    expected_patches = (spec.height // VISION_PATCH_SIZE) * (spec.width // VISION_PATCH_SIZE)
    expected_soft = expected_patches // (VISION_POOLING_KERNEL * VISION_POOLING_KERNEL)

    pil_im = _PIL_IMAGE.fromarray(rgb8, mode="RGB")
    # Strictly image-only (NO task_prompt).
    batch = runtime.processor(images=pil_im, return_tensors="pt", images_kwargs={"do_resize": False})
    input_ids_t: torch.Tensor = batch["input_ids"]
    attn_mask_t: torch.Tensor = batch["attention_mask"]
    position_ids_t: torch.Tensor = batch["image_position_ids"]
    valid_mask_cpu = (position_ids_t != -1).all(dim=-1).cpu()
    if int(valid_mask_cpu.sum().item()) != expected_patches:
        raise GoldenError(
            f"{spec.case_id}: patch count mismatch: expected {expected_patches}, got {int(valid_mask_cpu.sum().item())}"
        )

    vt = runtime.model.vision_tower
    ev = runtime.model.embed_vision
    if vt is None or ev is None:
        raise GoldenError("EmbeddingGemma2Model missing vision_tower or embed_vision")

    captured: dict[str, torch.Tensor] = {}
    pool_captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    handles: list[RemovableHandle] = [
        vt.patch_embedder.register_forward_hook(_make_output_hook(captured, "patch_embed_out")),
        vt.encoder.layers[VISION_FIRST_LAYER_IDX].register_forward_hook(_make_output_hook(captured, "layer0_out")),
        vt.encoder.layers[VISION_LAST_LAYER_IDX].register_forward_hook(_make_output_hook(captured, "layer15_out")),
        vt.pooler.register_forward_hook(_make_pair_output_hook(pool_captured, "pooler")),
        ev.register_forward_hook(_make_output_hook(captured, "embed_vision_out")),
    ]
    try:
        with _TORCH.inference_mode():
            out = runtime.model(**_move_batch_to_device(dict(batch), runtime.device))
            projected = out.last_hidden_state
    finally:
        for handle in handles:
            handle.remove()

    pool_raw, pool_mask = pool_captured["pooler"]
    pool_valid_f32 = _f32_tensor_to_numpy(pool_raw.cpu()[pool_mask.cpu()])
    embed_vis_bf16 = _bf16_tensor_to_numpy(captured["embed_vision_out"])
    if int(pool_valid_f32.shape[0]) != expected_soft or int(embed_vis_bf16.shape[0]) != expected_soft:
        raise GoldenError(
            f"{spec.case_id}: soft token count mismatch: expected {expected_soft}, "
            f"pooler={pool_valid_f32.shape[0]}, embed_vision={embed_vis_bf16.shape[0]}"
        )

    mrl = pool_and_mrl_normalize(
        _f32_tensor_to_numpy(projected[0]),
        attention_mask=attn_mask_t[0].detach().cpu().numpy(),
    )

    prefix = f"vision.{spec.case_id}"
    shard[f"{prefix}.rgb8"] = np.ascontiguousarray(rgb8, dtype=np.uint8)
    shard[f"{prefix}.position_ids"] = np.ascontiguousarray(position_ids_t.cpu()[valid_mask_cpu].numpy(), dtype=np.int32)
    shard[f"{prefix}.patch_embed_out"] = _bf16_tensor_to_numpy(captured["patch_embed_out"].cpu()[valid_mask_cpu])
    shard[f"{prefix}.layer0_out"] = _bf16_tensor_to_numpy(captured["layer0_out"].cpu()[valid_mask_cpu])
    shard[f"{prefix}.layer15_out"] = _bf16_tensor_to_numpy(captured["layer15_out"].cpu()[valid_mask_cpu])
    shard[f"{prefix}.pooler_out"] = pool_valid_f32
    shard[f"{prefix}.embed_vision_out"] = embed_vis_bf16
    shard[f"{prefix}.input_ids"] = np.ascontiguousarray(input_ids_t[0].detach().cpu().numpy(), dtype=np.int32)
    _store_mrl_embeddings(shard, prefix, mrl)

    metadata[f"{prefix}.height"] = str(spec.height)
    metadata[f"{prefix}.width"] = str(spec.width)
    metadata[f"{prefix}.num_patches"] = str(expected_patches)
    metadata[f"{prefix}.num_tokens"] = str(expected_soft)
    metadata[f"{prefix}.seq_len"] = str(int(input_ids_t.shape[1]))


def _collect_vision_shard(runtime: _OracleRuntime, *, seed: int, metadata: dict[str, str]) -> dict[str, np.ndarray]:
    shard: dict[str, np.ndarray] = {}
    for idx, spec in enumerate(VISION_CASE_SPECS):
        rgb8 = (
            _make_lowvar_rgb8(spec.height, spec.width, seed + 100 + idx)
            if spec.kind == "lowvar"
            else _make_textured_rgb8(spec.height, spec.width, seed + 100 + idx)
        )
        _capture_vision_case(runtime, spec, rgb8, shard, metadata)
    metadata["vision_case_ids"] = ",".join(spec.case_id for spec in VISION_CASE_SPECS)
    return shard


def _prepare_audio_batch(
    runtime: _OracleRuntime,
    spec: _AudioCaseSpec,
    src_pcm: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray, int, int]:
    pcm16k = _resample_to_16k(src_pcm, spec.orig_sr)
    exp_mel_frames = expected_mel_frames(int(pcm16k.shape[0]))
    exp_soft_tokens = compute_sscp(exp_mel_frames)
    if spec.case_id == "aud_long_30s" and (
        exp_mel_frames != AUDIO_30S_MEL_FRAMES or exp_soft_tokens != AUDIO_MAX_SOFT_TOKENS
    ):
        raise GoldenError(
            f"30s audio invariant violated: mel_frames={exp_mel_frames} (expected {AUDIO_30S_MEL_FRAMES}), "
            f"soft_tokens={exp_soft_tokens} (expected {AUDIO_MAX_SOFT_TOKENS})"
        )

    # Strictly audio-only (NO task_prompt), unpadded valid mel frames.
    batch = dict(
        runtime.processor(
            audio=pcm16k,
            return_tensors="pt",
            audio_kwargs={"padding": False, "pad_to_multiple_of": None},
        )
    )
    mel_f32 = _f32_tensor_to_numpy(batch["input_features"][0])
    if mel_f32.shape != (exp_mel_frames, AUDIO_MEL_BINS):
        raise GoldenError(
            f"{spec.case_id}: AUDIO_MEL128 shape mismatch: expected ({exp_mel_frames}, {AUDIO_MEL_BINS}), "
            f"got {mel_f32.shape}"
        )
    if not bool(batch["input_features_mask"].all().item()):
        raise GoldenError(f"{spec.case_id}: unexpected padding entries in input_features_mask")
    return pcm16k, batch, mel_f32, exp_mel_frames, exp_soft_tokens


def _run_audio_forward_with_hooks(
    runtime: _OracleRuntime,
    spec: _AudioCaseSpec,
    batch: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    at = runtime.model.audio_tower
    ea = runtime.model.embed_audio
    if at is None or ea is None:
        raise GoldenError("EmbeddingGemma2Model missing audio_tower or embed_audio")

    captured: dict[str, torch.Tensor] = {}
    sscp_captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    handles: list[RemovableHandle] = [
        ea.register_forward_hook(_make_output_hook(captured, "embed_audio_out")),
    ]
    if spec.capture_tower_stages:
        handles.extend(
            [
                at.subsample_conv_projection.register_forward_hook(_make_pair_output_hook(sscp_captured, "sscp")),
                at.layers[0].self_attn.register_forward_hook(_make_output_hook(captured, "conformer_layer0_attn_out")),
                at.layers[0].register_forward_hook(_make_output_hook(captured, "conformer_layer0_out")),
                at.output_proj.register_forward_hook(_make_output_hook(captured, "conformer_output_proj")),
            ]
        )

    try:
        with _TORCH.inference_mode():
            out = runtime.model(**_move_batch_to_device(batch, runtime.device))
            projected: torch.Tensor = out.last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    return projected, captured, sscp_captured


def _capture_audio_case(
    runtime: _OracleRuntime,
    spec: _AudioCaseSpec,
    src_pcm: np.ndarray,
    shard: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    pcm16k, batch, mel_f32, exp_mel_frames, exp_soft_tokens = _prepare_audio_batch(runtime, spec, src_pcm)
    input_ids_t: torch.Tensor = batch["input_ids"]
    attn_mask_t: torch.Tensor = batch["attention_mask"]

    projected, captured, sscp_captured = _run_audio_forward_with_hooks(runtime, spec, batch)
    embed_audio_bf16 = _bf16_tensor_to_numpy(captured["embed_audio_out"][0])
    if int(embed_audio_bf16.shape[0]) != exp_soft_tokens:
        raise GoldenError(
            f"{spec.case_id}: audio soft token mismatch: expected {exp_soft_tokens}, got {embed_audio_bf16.shape[0]}"
        )

    mrl = pool_and_mrl_normalize(
        _f32_tensor_to_numpy(projected[0]),
        attention_mask=attn_mask_t[0].detach().cpu().numpy(),
    )

    prefix = f"audio.{spec.case_id}"
    if spec.orig_sr != TARGET_SAMPLE_RATE:
        shard[f"{prefix}.src_pcm"] = np.ascontiguousarray(src_pcm, dtype=np.float32)
    shard[f"{prefix}.pcm16k"] = pcm16k
    shard[f"{prefix}.mel128_f32"] = mel_f32
    if spec.capture_tower_stages:
        sscp_hidden, sscp_mask = sscp_captured["sscp"]
        if not bool(sscp_mask.all().item()):
            raise GoldenError(f"{spec.case_id}: unexpected padding mask from subsample_conv_projection")
        shard[f"{prefix}.sscp_out"] = _bf16_tensor_to_numpy(sscp_hidden[0])
        shard[f"{prefix}.conformer_layer0_attn_out"] = _bf16_tensor_to_numpy(captured["conformer_layer0_attn_out"][0])
        shard[f"{prefix}.conformer_layer0_out"] = _bf16_tensor_to_numpy(captured["conformer_layer0_out"][0])
        shard[f"{prefix}.conformer_output_proj"] = _bf16_tensor_to_numpy(captured["conformer_output_proj"][0])
    shard[f"{prefix}.embed_audio_out"] = embed_audio_bf16
    shard[f"{prefix}.input_ids"] = np.ascontiguousarray(input_ids_t[0].detach().cpu().numpy(), dtype=np.int32)
    _store_mrl_embeddings(shard, prefix, mrl)

    metadata[f"{prefix}.orig_sr"] = str(spec.orig_sr)
    metadata[f"{prefix}.src_len"] = str(int(src_pcm.shape[0]))
    metadata[f"{prefix}.pcm16k_len"] = str(int(pcm16k.shape[0]))
    metadata[f"{prefix}.mel_frames"] = str(exp_mel_frames)
    metadata[f"{prefix}.num_tokens"] = str(exp_soft_tokens)
    metadata[f"{prefix}.seq_len"] = str(int(input_ids_t.shape[1]))


def _collect_audio_shard(runtime: _OracleRuntime, *, seed: int, metadata: dict[str, str]) -> dict[str, np.ndarray]:
    shard: dict[str, np.ndarray] = {}
    for idx, spec in enumerate(AUDIO_CASE_SPECS):
        src_pcm = _make_audio_signal(spec.src_len, spec.orig_sr, spec.kind, seed + 200 + idx)
        _capture_audio_case(runtime, spec, src_pcm, shard, metadata)
    metadata["audio_case_ids"] = ",".join(spec.case_id for spec in AUDIO_CASE_SPECS)
    return shard


def _find_contiguous_span(token_ids: np.ndarray, target_id: int, label: str) -> tuple[int, int]:
    positions = np.flatnonzero(token_ids == target_id)
    if positions.size == 0:
        raise GoldenError(f"trimodal prompt missing placeholder tokens for {label} (id={target_id})")
    start = int(positions[0])
    count = int(positions.size)
    if not bool(np.array_equal(positions, np.arange(start, start + count))):
        raise GoldenError(f"trimodal prompt {label} placeholder tokens are not contiguous")
    return start, count


def _collect_trimodal_e2e_shard(
    runtime: _OracleRuntime,
    *,
    seed: int,
    metadata: dict[str, str],
) -> dict[str, np.ndarray]:
    img_h, img_w = TRIMODAL_IMG_SHAPE
    rgb8 = _make_textured_rgb8(img_h, img_w, seed + 401)
    src_audio = _make_audio_signal(TRIMODAL_AUDIO_SRC_LEN, TRIMODAL_AUDIO_ORIG_SR, "speech", seed + 402)
    pcm16k = _resample_to_16k(src_audio, TRIMODAL_AUDIO_ORIG_SR)
    pil_im = _PIL_IMAGE.fromarray(rgb8, mode="RGB")

    # Strictly NO task_prompt on interleaved multimodal inputs.
    batch = runtime.processor(
        text=TRIMODAL_PROMPT_TEXT,
        images=pil_im,
        audio=pcm16k,
        return_tensors="pt",
        images_kwargs={"do_resize": False},
        audio_kwargs={"padding": False, "pad_to_multiple_of": None},
    )
    input_ids_np = np.ascontiguousarray(batch["input_ids"][0].detach().cpu().numpy(), dtype=np.int32)
    attn_mask_np = batch["attention_mask"][0].detach().cpu().numpy()
    mel_f32 = _f32_tensor_to_numpy(batch["input_features"][0])

    img_tok_id = runtime.model.config.image_token_id
    aud_tok_id = runtime.model.config.audio_token_id
    if img_tok_id is None or aud_tok_id is None:
        raise GoldenError("EmbeddingGemma2Config missing image_token_id or audio_token_id")
    img_offset, img_count = _find_contiguous_span(input_ids_np, int(img_tok_id), "image")
    aud_offset, aud_count = _find_contiguous_span(input_ids_np, int(aud_tok_id), "audio")

    captured: dict[str, torch.Tensor] = {}
    handle: RemovableHandle = runtime.model.language_model.ple.register_forward_pre_hook(
        _make_input_hook(captured, "inputs_embeds")
    )
    try:
        with _TORCH.inference_mode():
            out = runtime.model(**_move_batch_to_device(dict(batch), runtime.device))
            projected = out.last_hidden_state
    finally:
        handle.remove()

    mrl = pool_and_mrl_normalize(_f32_tensor_to_numpy(projected[0]), attention_mask=attn_mask_np)

    prefix = f"e2e.{TRIMODAL_CASE_ID}"
    shard: dict[str, np.ndarray] = {
        f"{prefix}.input_ids": input_ids_np,
        f"{prefix}.media_spans": np.asarray(
            [
                [MEDIA_KIND_ID_IMAGE_RGB8, img_offset, img_count],
                [MEDIA_KIND_ID_AUDIO_MEL128, aud_offset, aud_count],
            ],
            dtype=np.int32,
        ),
        f"{prefix}.image_rgb8": np.ascontiguousarray(rgb8, dtype=np.uint8),
        f"{prefix}.audio_pcm16k": pcm16k,
        f"{prefix}.audio_mel128_f32": mel_f32,
        f"{prefix}.inputs_embeds": _bf16_tensor_to_numpy(captured["inputs_embeds"][0]),
    }
    _store_mrl_embeddings(shard, prefix, mrl)

    metadata["e2e_case_ids"] = TRIMODAL_CASE_ID
    metadata[f"{prefix}.prompt"] = TRIMODAL_PROMPT_TEXT
    metadata[f"{prefix}.num_tokens"] = str(int(input_ids_np.shape[0]))
    metadata[f"{prefix}.image_height"] = str(img_h)
    metadata[f"{prefix}.image_width"] = str(img_w)
    metadata[f"{prefix}.image_token_offset"] = str(img_offset)
    metadata[f"{prefix}.image_token_count"] = str(img_count)
    metadata[f"{prefix}.audio_mel_frames"] = str(int(mel_f32.shape[0]))
    metadata[f"{prefix}.audio_token_offset"] = str(aud_offset)
    metadata[f"{prefix}.audio_token_count"] = str(aud_count)
    return shard


def _encode_single_to_mrl(runtime: _OracleRuntime, batch: dict[str, Any]) -> dict[int, np.ndarray]:
    attn_mask_np = batch["attention_mask"][0].detach().cpu().numpy()
    with _TORCH.inference_mode():
        out = runtime.model(**_move_batch_to_device(dict(batch), runtime.device))
        projected = out.last_hidden_state
    return pool_and_mrl_normalize(_f32_tensor_to_numpy(projected[0]), attention_mask=attn_mask_np)


def _build_text_retrieval_section(runtime: _OracleRuntime) -> dict[str, Any]:
    query_mrl_by_dim: dict[int, list[np.ndarray]] = {dim: [] for dim in MRL_DIMS}
    doc_mrl_by_dim: dict[int, list[np.ndarray]] = {dim: [] for dim in MRL_DIMS}
    query_token_ids: list[list[int]] = []
    doc_token_ids: list[list[int]] = []

    for q_spec in RETRIEVAL_QUERIES:
        batch = dict(runtime.processor(text=q_spec.prompt_text, return_tensors="pt"))
        query_token_ids.append([int(tid) for tid in batch["input_ids"][0].detach().cpu().numpy()])
        mrl = _encode_single_to_mrl(runtime, batch)
        for dim in MRL_DIMS:
            query_mrl_by_dim[dim].append(mrl[dim])

    for d_spec in RETRIEVAL_DOCUMENTS:
        batch = dict(runtime.processor(text=d_spec.prompt_text, return_tensors="pt"))
        doc_token_ids.append([int(tid) for tid in batch["input_ids"][0].detach().cpu().numpy()])
        mrl = _encode_single_to_mrl(runtime, batch)
        for dim in MRL_DIMS:
            doc_mrl_by_dim[dim].append(mrl[dim])

    by_dim: dict[str, Any] = {}
    for dim in MRL_DIMS:
        q_mat = np.stack(query_mrl_by_dim[dim], axis=0)
        d_mat = np.stack(doc_mrl_by_dim[dim], axis=0)
        cos_mat, rankings, per_q_ndcg, mean_ndcg = evaluate_retrieval_ndcg(
            q_mat, d_mat, RETRIEVAL_QRELS, k=RETRIEVAL_NDCG_K
        )
        by_dim[str(dim)] = {
            "query_embeddings": [[float(v) for v in row] for row in q_mat],
            "document_embeddings": [[float(v) for v in row] for row in d_mat],
            "cosine_matrix": cos_mat,
            "rankings": rankings,
            "per_query_ndcg_at_10": per_q_ndcg,
            "mean_ndcg_at_10": mean_ndcg,
        }

    return {
        "queries": [
            {
                "id": q.query_id,
                "task": q.task,
                "task_prompt": q.task_prompt,
                "raw_text": q.raw_text,
                "prompt_text": q.prompt_text,
                "input_ids": tids,
            }
            for q, tids in zip(RETRIEVAL_QUERIES, query_token_ids, strict=True)
        ],
        "documents": [
            {
                "id": d.doc_id,
                "task_prompt": d.task_prompt,
                "raw_text": d.raw_text,
                "prompt_text": d.prompt_text,
                "input_ids": tids,
            }
            for d, tids in zip(RETRIEVAL_DOCUMENTS, doc_token_ids, strict=True)
        ],
        "qrels": [list(row) for row in RETRIEVAL_QRELS],
        "by_dim": by_dim,
    }


def _build_multimodal_retrieval_section(
    runtime: _OracleRuntime,
    *,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    shard: dict[str, np.ndarray] = {}
    pairs_meta: list[dict[str, Any]] = []
    text_by_dim: dict[int, list[np.ndarray]] = {dim: [] for dim in MRL_DIMS}
    media_by_dim: dict[int, list[np.ndarray]] = {dim: [] for dim in MRL_DIMS}

    for pair in MULTIMODAL_RETRIEVAL_PAIRS:
        # Multimodal retrieval captions and media strictly omit task_prompt.
        text_batch = runtime.processor(text=pair.caption, return_tensors="pt")
        text_mrl = _encode_single_to_mrl(runtime, dict(text_batch))

        prefix = f"retrieval.{pair.pair_id}"
        shard[f"{prefix}.text_input_ids"] = np.ascontiguousarray(
            text_batch["input_ids"][0].detach().cpu().numpy(), dtype=np.int32
        )

        if pair.modality == "image":
            rgb8 = _make_pattern_rgb8(pair.height, pair.width, pair.pattern, seed + pair.seed_offset)
            pil_im = _PIL_IMAGE.fromarray(rgb8, mode="RGB")
            media_batch = runtime.processor(images=pil_im, return_tensors="pt", images_kwargs={"do_resize": False})
            media_key = f"{prefix}.rgb8"
            shard[media_key] = rgb8
            pair_entry: dict[str, Any] = {
                "id": pair.pair_id,
                "modality": pair.modality,
                "caption": pair.caption,
                "media_tensor_key": media_key,
                "height": pair.height,
                "width": pair.width,
            }
        elif pair.modality == "audio":
            sig_kind = "tone" if pair.pair_id == "mm_aud_low_tone" else "chirp"
            src_pcm = _make_audio_signal(
                pair.src_len, pair.orig_sr, sig_kind, seed + pair.seed_offset, freq_hz=pair.freq_hz
            )
            pcm16k = _resample_to_16k(src_pcm, pair.orig_sr)
            media_batch = runtime.processor(
                audio=pcm16k,
                return_tensors="pt",
                audio_kwargs={"padding": False, "pad_to_multiple_of": None},
            )
            mel_f32 = _f32_tensor_to_numpy(media_batch["input_features"][0])
            media_key = f"{prefix}.mel128_f32"
            shard[f"{prefix}.pcm16k"] = pcm16k
            shard[media_key] = mel_f32
            pair_entry = {
                "id": pair.pair_id,
                "modality": pair.modality,
                "caption": pair.caption,
                "media_tensor_key": media_key,
                "pcm16k_tensor_key": f"{prefix}.pcm16k",
                "orig_sr": pair.orig_sr,
                "mel_frames": int(mel_f32.shape[0]),
            }
        else:
            raise GoldenError(f"unsupported multimodal retrieval modality '{pair.modality}'")

        media_mrl = _encode_single_to_mrl(runtime, dict(media_batch))
        shard[f"{prefix}.media_input_ids"] = np.ascontiguousarray(
            media_batch["input_ids"][0].detach().cpu().numpy(), dtype=np.int32
        )
        pairs_meta.append(pair_entry)

        for dim in MRL_DIMS:
            text_by_dim[dim].append(text_mrl[dim])
            media_by_dim[dim].append(media_mrl[dim])

    by_dim: dict[str, Any] = {}
    for dim in MRL_DIMS:
        t_mat = np.stack(text_by_dim[dim], axis=0)
        m_mat = np.stack(media_by_dim[dim], axis=0)
        cos_mat, rankings, per_q_ndcg, mean_ndcg = evaluate_retrieval_ndcg(
            t_mat, m_mat, MULTIMODAL_QRELS, k=RETRIEVAL_MM_NDCG_K
        )
        by_dim[str(dim)] = {
            "text_embeddings": [[float(v) for v in row] for row in t_mat],
            "media_embeddings": [[float(v) for v in row] for row in m_mat],
            "cosine_matrix": cos_mat,
            "rankings": rankings,
            "per_pair_cosine": [cos_mat[i][i] for i in range(len(MULTIMODAL_RETRIEVAL_PAIRS))],
            "per_query_ndcg_at_4": per_q_ndcg,
            "mean_ndcg_at_4": mean_ndcg,
        }

    return {
        "pairs": pairs_meta,
        "qrels": [list(row) for row in MULTIMODAL_QRELS],
        "by_dim": by_dim,
    }, shard


def capture_embeddinggemma2_package(  # noqa: PLR0913
    output_dir: Path,
    *,
    input_dir: Path | None = None,
    repo_id: str = DEFAULT_EMBEDDINGGEMMA2_REPO_ID,
    revision: str = "",
    seed: int = DEFAULT_EMBEDDINGGEMMA2_SEED,
    device: str = "auto",
) -> dict[str, Any]:
    """Capture bisectable HF PyTorch BF16 google/embeddinggemma-2 golden package and retrieval fixture."""
    _require_embeddinggemma2_hf_deps("capture-embeddinggemma2")
    input_root = (input_dir or resolve_default_embeddinggemma2_snapshot()).resolve()
    if not input_root.is_dir():
        raise GoldenError(f"checkpoint directory does not exist: {input_root}")
    torch_device = _resolve_torch_device(device)
    resolved_revision = revision or _default_revision_from_path(input_root)

    metadata: dict[str, str] = {
        "device": str(torch_device),
        "dtype": "bfloat16",
        "mrl_dims": ",".join(str(d) for d in MRL_DIMS),
        "transformers_version": str(_TRANSFORMERS.__version__),
        "torch_version": str(_TORCH.__version__),
        "torchaudio_version": str(_TORCHAUDIO.__version__),
        "pillow_version": str(_PIL.__version__),
    }

    prev_tf32 = bool(_TORCH.backends.cuda.matmul.allow_tf32)
    _TORCH.backends.cuda.matmul.allow_tf32 = False
    try:
        processor: EmbeddingGemma2Processor = _EMBED_GEMMA2_PROC_MOD.EmbeddingGemma2Processor.from_pretrained(
            input_root
        )
        model: EmbeddingGemma2Model = _EMBED_GEMMA2_MOD.EmbeddingGemma2Model.from_pretrained(
            input_root,
            dtype=_TORCH.bfloat16,
            attn_implementation="eager",
        ).to(torch_device)
        model.train(mode=False)

        runtime = _OracleRuntime(model=model, processor=processor, device=torch_device)
        text_shard = _collect_text_shard(runtime, metadata)
        vision_shard = _collect_vision_shard(runtime, seed=seed, metadata=metadata)
        audio_shard = _collect_audio_shard(runtime, seed=seed, metadata=metadata)
        e2e_shard = _collect_trimodal_e2e_shard(runtime, seed=seed, metadata=metadata)
        text_retrieval = _build_text_retrieval_section(runtime)
        mm_retrieval, retrieval_shard = _build_multimodal_retrieval_section(runtime, seed=seed)
    finally:
        _TORCH.backends.cuda.matmul.allow_tf32 = prev_tf32
        if torch_device.type == "cuda":
            _TORCH.cuda.empty_cache()

    output_dir.mkdir(parents=True, exist_ok=True)
    retrieval_fixture = {
        "schema_version": RETRIEVAL_SCHEMA_VERSION,
        "repo_id": repo_id,
        "revision": resolved_revision,
        "mrl_dims": list(MRL_DIMS),
        "ndcg_k": RETRIEVAL_NDCG_K,
        "text_retrieval": text_retrieval,
        "multimodal_retrieval": mm_retrieval,
    }
    fixture_path = output_dir.resolve() / RETRIEVAL_FIXTURE_FILENAME
    fixture_path.write_text(json.dumps(retrieval_fixture, indent=2) + "\n", encoding="utf-8")

    metadata["retrieval_fixture_file"] = RETRIEVAL_FIXTURE_FILENAME
    metadata["retrieval_fixture_sha256"] = sha256_file(fixture_path)
    metadata["retrieval_text_mean_ndcg_at_10_768"] = f"{text_retrieval['by_dim']['768']['mean_ndcg_at_10']:.6f}"
    metadata["retrieval_mm_mean_ndcg_at_4_768"] = f"{mm_retrieval['by_dim']['768']['mean_ndcg_at_4']:.6f}"

    return write_sharded_package(
        output_dir,
        shards={
            "text.safetensors": text_shard,
            "vision.safetensors": vision_shard,
            "audio.safetensors": audio_shard,
            "e2e.safetensors": e2e_shard,
            "retrieval.safetensors": retrieval_shard,
        },
        repo_id=repo_id,
        revision=resolved_revision,
        metadata=metadata,
    )
