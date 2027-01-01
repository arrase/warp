"""Command-line interface for warp-golden."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from warp_golden.activations import (
    DEFAULT_MAX_LOGIT_ROWS,
    STUDENT_T_SEED,
    capture_activations_package,
    capture_runner_eval_package,
)
from warp_golden.attention import (
    DEFAULT_ATTN_REPO_ID,
    DEFAULT_ATTN_REVISION,
    generate_attention_package,
)
from warp_golden.audio_oracle import (
    DEFAULT_AUDIO_DSP_REPO_ID,
    DEFAULT_AUDIO_DSP_REVISION,
    DEFAULT_AUDIO_SEED,
    generate_audio_dsp_package,
)
from warp_golden.dflash2_oracle import (
    DEFAULT_DFLASH2_SEED,
    capture_dflash2_trace_package,
)
from warp_golden.dflash2_vocab_capture import (
    add_dflash2_vocab_arguments,
    capture_dflash2_vocab,
)
from warp_golden.embeddinggemma2_oracle import (
    DEFAULT_EMBEDDINGGEMMA2_REPO_ID,
    DEFAULT_EMBEDDINGGEMMA2_SEED,
    capture_embeddinggemma2_package,
)
from warp_golden.gdn_oracle import (
    DEFAULT_GDN_REPO_ID,
    DEFAULT_GDN_REVISION,
    DEFAULT_GDN_SEED,
    generate_gdn_ref_package,
)
from warp_golden.hc_oracle import (
    DEFAULT_HC_REPO_ID,
    DEFAULT_HC_REVISION,
    DEFAULT_HC_SEED,
    generate_hc_ref_package,
)
from warp_golden.moe_oracle import (
    DEFAULT_MOE_REPO_ID,
    DEFAULT_MOE_REVISION,
    DEFAULT_MOE_SEED,
    generate_moe_ref_package,
)
from warp_golden.mtp_oracle import (
    DEFAULT_MTP_DRAFT_STEPS,
    capture_mtp_trace_package,
)
from warp_golden.package import (
    DEFAULT_EMBED_ROWS,
    DEFAULT_QAT_REPO_ID,
    GoldenError,
    extract_qat_package,
    generate_synthetic_package,
    verify_package,
)
from warp_golden.ple_oracle import (
    DEFAULT_PLE_REPO_ID,
    DEFAULT_PLE_REVISION,
    DEFAULT_PLE_SEED,
    generate_ple_ref_package,
)
from warp_golden.qsa_oracle import (
    DEFAULT_QSA_REPO_ID,
    DEFAULT_QSA_REVISION,
    DEFAULT_QSA_SEED,
    generate_qsa_ref_package,
)
from warp_golden.quant_oracle import (
    DEFAULT_QUANT_REPO_ID,
    DEFAULT_QUANT_REVISION,
    DEFAULT_QUANT_SEED,
    generate_quant_ref_package,
)
from warp_golden.qwen4_eval_oracle import (
    DEFAULT_QWEN4_EVAL_REPO_ID,
    capture_qwen4_eval_package,
)
from warp_golden.qwen4_tokenizer_oracle import (
    DEFAULT_QWEN4_TOKENIZER_REPO_ID,
    generate_qwen4_tokenizer_parity_fixture,
)
from warp_golden.qwen4_vit_oracle import (
    DEFAULT_QWEN4_VIT_REPO_ID,
    DEFAULT_QWEN4_VIT_REVISION,
    DEFAULT_QWEN4_VIT_SEED,
    generate_qwen4_vit_golden,
)
from warp_golden.unified_embedder_oracle import (
    DEFAULT_UNIFIED_EMBEDDER_REPO_ID,
    DEFAULT_UNIFIED_SEED,
    capture_unified_embedder_package,
)
from warp_golden.vision_oracle import (
    DEFAULT_VISION_DSP_REPO_ID,
    DEFAULT_VISION_DSP_REVISION,
    DEFAULT_VISION_SEED,
    DEFAULT_VISION_VIT_REPO_ID,
    capture_vision_vit_package,
    generate_vision_dsp_package,
)

_HELP_INPUT_DIR = "Local Hugging Face safetensors checkpoint directory."
_HELP_OUTPUT_DIR = "Output package directory (falls back to WARP_GOLDEN_DIR)."
_HELP_REPO_ID = "Repository identifier recorded in manifest.json."
_HELP_REVISION_LOCAL = "Revision identifier recorded in manifest.json (defaults to snapshots/<sha> or 'local')."
_HELP_REVISION_MANIFEST = "Revision identifier recorded in manifest.json."
_HELP_RNG_SEED = "Deterministic RNG seed."
_HELP_PROMPT_IDS = "Comma-separated prompt token IDs (defaults to the pinned 64-token Gemma 4 prompt)."
_HELP_TOKENS_FILE = "Path to a JSON integer array or comma/whitespace-separated token IDs file."
_DEVICE_HELP = "Execution device ('auto', 'cpu', or 'cuda')."


def _add_capture_runner_eval_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    eval_cap = subparsers.add_parser(
        "capture-runner-eval",
        help="Capture Gemma 4 runner stage traces, post-softcap logits, and ref logprobs/top-1.",
    )
    eval_cap.add_argument(
        "--input",
        type=Path,
        required=True,
        help=_HELP_INPUT_DIR,
    )
    eval_cap.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    eval_cap.add_argument(
        "--repo-id",
        default=DEFAULT_QAT_REPO_ID,
        help=_HELP_REPO_ID,
    )
    eval_cap.add_argument(
        "--revision",
        default="",
        help=_HELP_REVISION_LOCAL,
    )
    eval_cap.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer indices or 'all' when stage traces are enabled (e.g. '0,5,29' or 'all').",
    )
    eval_cap.add_argument(
        "--token-ids",
        default=None,
        help=_HELP_PROMPT_IDS,
    )
    eval_cap.add_argument(
        "--tokens-file",
        type=Path,
        default=None,
        help=_HELP_TOKENS_FILE,
    )
    eval_cap.add_argument(
        "--min-tokens",
        type=int,
        default=None,
        help="Deterministically extend the prompt to at least N tokens without duplicating <bos>.",
    )
    eval_cap.add_argument(
        "--max-logit-rows",
        type=int,
        default=DEFAULT_MAX_LOGIT_ROWS,
        help="Number of trailing rows saved in lm_head_logits when stage traces are enabled.",
    )
    eval_cap.add_argument(
        "--no-stage-traces",
        action="store_true",
        help="Omit embed_out, layers.{i}.out, and lm_head_logits for compact long-sequence eval oracles.",
    )
    eval_cap.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Execution device ('cpu' pure-NumPy or 'cuda' layer-streamed PyTorch).",
    )


def _add_capture_mtp_trace_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    mtp_cap = subparsers.add_parser(
        "capture-mtp-trace",
        help="Capture Gemma 4 FROZEN_KV_MTP assistant recurrent draft trace over real target KV.",
    )
    mtp_cap.add_argument(
        "--target",
        type=Path,
        required=True,
        help="Local Hugging Face target model safetensors checkpoint directory.",
    )
    mtp_cap.add_argument(
        "--assistant",
        type=Path,
        required=True,
        help="Local Hugging Face assistant model safetensors checkpoint directory.",
    )
    mtp_cap.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    mtp_cap.add_argument(
        "--repo-id",
        default="",
        help=_HELP_REPO_ID,
    )
    mtp_cap.add_argument(
        "--revision",
        default="",
        help=_HELP_REVISION_LOCAL,
    )
    mtp_cap.add_argument(
        "--token-ids",
        default=None,
        help=_HELP_PROMPT_IDS,
    )
    mtp_cap.add_argument(
        "--tokens-file",
        type=Path,
        default=None,
        help=_HELP_TOKENS_FILE,
    )
    mtp_cap.add_argument(
        "--num-draft-steps",
        type=int,
        default=DEFAULT_MTP_DRAFT_STEPS,
        help="Number of recurrent FROZEN_KV_MTP draft steps to trace (default 7).",
    )
    mtp_cap.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Execution device ('cpu' pure-NumPy or 'cuda' layer-streamed PyTorch).",
    )


def _add_audio_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    gen_adsp = subparsers.add_parser(
        "generate-audio-dsp",
        help="Generate deterministic Audio DSP fixtures with FP64 torchaudio and Gemma4AudioFeatureExtractor.",
    )
    gen_adsp.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    gen_adsp.add_argument("--seed", type=int, default=DEFAULT_AUDIO_SEED, help=_HELP_RNG_SEED)
    gen_adsp.add_argument(
        "--repo-id",
        default=DEFAULT_AUDIO_DSP_REPO_ID,
        help=_HELP_REPO_ID,
    )
    gen_adsp.add_argument(
        "--revision",
        default=DEFAULT_AUDIO_DSP_REVISION,
        help=_HELP_REVISION_MANIFEST,
    )


def _add_vision_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    gen_vdsp = subparsers.add_parser(
        "generate-vision-dsp",
        help="Generate deterministic Vision DSP fixtures with Pillow and torchvision references.",
    )
    gen_vdsp.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    gen_vdsp.add_argument("--seed", type=int, default=DEFAULT_VISION_SEED, help=_HELP_RNG_SEED)
    gen_vdsp.add_argument(
        "--repo-id",
        default=DEFAULT_VISION_DSP_REPO_ID,
        help=_HELP_REPO_ID,
    )
    gen_vdsp.add_argument(
        "--revision",
        default=DEFAULT_VISION_DSP_REVISION,
        help=_HELP_REVISION_MANIFEST,
    )

    cap_vit = subparsers.add_parser(
        "capture-vision-vit",
        help="Capture bisectable HF Gemma4ViT + embed_vision + multimodal prompt logits.",
    )
    cap_vit.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional local HF checkpoint directory (defaults to cached Gemma 4 26B QAT snapshot).",
    )
    cap_vit.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    cap_vit.add_argument(
        "--repo-id",
        default=DEFAULT_VISION_VIT_REPO_ID,
        help=_HELP_REPO_ID,
    )
    cap_vit.add_argument(
        "--revision",
        default="",
        help=_HELP_REVISION_LOCAL,
    )
    cap_vit.add_argument("--seed", type=int, default=DEFAULT_VISION_SEED, help=_HELP_RNG_SEED)
    cap_vit.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help=_DEVICE_HELP,
    )
    cap_vit.add_argument(
        "--max-logit-rows",
        type=int,
        default=DEFAULT_MAX_LOGIT_ROWS,
        help="Number of trailing rows saved in e2e.lm_head_logits.",
    )

    cap_unified = subparsers.add_parser(
        "capture-unified-embedder",
        help="Capture bisectable HF Gemma 4 12B UnifiedEmbedder (vision + audio) and trimodal E2E traces.",
    )
    cap_unified.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional local HF checkpoint directory (defaults to cached Gemma 4 12B QAT snapshot).",
    )
    cap_unified.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    cap_unified.add_argument(
        "--repo-id",
        default=DEFAULT_UNIFIED_EMBEDDER_REPO_ID,
        help=_HELP_REPO_ID,
    )
    cap_unified.add_argument(
        "--revision",
        default="",
        help=_HELP_REVISION_LOCAL,
    )
    cap_unified.add_argument("--seed", type=int, default=DEFAULT_UNIFIED_SEED, help=_HELP_RNG_SEED)
    cap_unified.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help=_DEVICE_HELP,
    )


def _add_capture_embeddinggemma2_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    cap_eg2 = subparsers.add_parser(
        "capture-embeddinggemma2",
        help="Capture bisectable HF BF16 google/embeddinggemma-2 trimodal goldens and retrieval nDCG fixture.",
    )
    cap_eg2.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional local HF checkpoint directory (defaults to cached google/embeddinggemma-2 snapshot).",
    )
    cap_eg2.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    cap_eg2.add_argument(
        "--repo-id",
        default=DEFAULT_EMBEDDINGGEMMA2_REPO_ID,
        help=_HELP_REPO_ID,
    )
    cap_eg2.add_argument(
        "--revision",
        default="",
        help=_HELP_REVISION_LOCAL,
    )
    cap_eg2.add_argument("--seed", type=int, default=DEFAULT_EMBEDDINGGEMMA2_SEED, help=_HELP_RNG_SEED)
    cap_eg2.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help=_DEVICE_HELP,
    )


def _add_qwen4_primitive_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    gen_qsa = subparsers.add_parser(
        "generate-qsa-ref",
        help="Generate clean-room FP64/FP32 Phase 21 QSA sparse attention, M-RoPE, and FWHT-256 oracles.",
    )
    gen_qsa.add_argument("--output", default="", help=_HELP_OUTPUT_DIR)
    gen_qsa.add_argument("--seed", type=int, default=DEFAULT_QSA_SEED, help=_HELP_RNG_SEED)
    gen_qsa.add_argument("--repo-id", default=DEFAULT_QSA_REPO_ID, help=_HELP_REPO_ID)
    gen_qsa.add_argument("--revision", default=DEFAULT_QSA_REVISION, help=_HELP_REVISION_MANIFEST)

    gen_hc = subparsers.add_parser(
        "generate-hc-ref",
        help="Generate clean-room FP64/FP32/BF16 Phase 21 4-HC (GatedResidual) and LayerTapBuffer oracles.",
    )
    gen_hc.add_argument("--output", default="", help=_HELP_OUTPUT_DIR)
    gen_hc.add_argument("--seed", type=int, default=DEFAULT_HC_SEED, help=_HELP_RNG_SEED)
    gen_hc.add_argument("--repo-id", default=DEFAULT_HC_REPO_ID, help=_HELP_REPO_ID)
    gen_hc.add_argument("--revision", default=DEFAULT_HC_REVISION, help=_HELP_REVISION_MANIFEST)

    gen_ple = subparsers.add_parser(
        "generate-ple-ref",
        help="Generate clean-room Phase 21 PLE (SplitMix64, IQ4_NL_ROW, signed-sqrt gate, dilated Conv1d) oracles.",
    )
    gen_ple.add_argument("--output", default="", help=_HELP_OUTPUT_DIR)
    gen_ple.add_argument("--seed", type=int, default=DEFAULT_PLE_SEED, help=_HELP_RNG_SEED)
    gen_ple.add_argument("--repo-id", default=DEFAULT_PLE_REPO_ID, help=_HELP_REPO_ID)
    gen_ple.add_argument("--revision", default=DEFAULT_PLE_REVISION, help=_HELP_REVISION_MANIFEST)


def _add_qwen4_phase22_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    gen_q4_vit = subparsers.add_parser(
        "generate-qwen4-vit-ref",
        help="Generate clean-room Phase 22 QwenViT, smart_resize, DiscardRgb8, and 3D M-RoPE golden package.",
    )
    gen_q4_vit.add_argument("--output", default="", help=_HELP_OUTPUT_DIR)
    gen_q4_vit.add_argument(
        "--hf-model-dir",
        type=Path,
        default=None,
        help="Optional local Qwen4 HF checkpoint directory for real 27L QwenViT trace capture.",
    )
    gen_q4_vit.add_argument("--seed", type=int, default=DEFAULT_QWEN4_VIT_SEED, help=_HELP_RNG_SEED)
    gen_q4_vit.add_argument("--repo-id", default=DEFAULT_QWEN4_VIT_REPO_ID, help=_HELP_REPO_ID)
    gen_q4_vit.add_argument("--revision", default=DEFAULT_QWEN4_VIT_REVISION, help=_HELP_REVISION_MANIFEST)
    gen_q4_vit.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help=_DEVICE_HELP)

    gen_q4_tok = subparsers.add_parser(
        "generate-qwen4-tokenizer-ref",
        help="Generate Qwen4 tiktoken + Qwen4ChatEncoder bit-exact JSON parity fixture.",
    )
    gen_q4_tok.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional local Qwen4 HF checkpoint directory (defaults to cached Qwen/Qwen4-35B-A3B snapshot).",
    )
    gen_q4_tok.add_argument("--output", default="", help=_HELP_OUTPUT_DIR)
    gen_q4_tok.add_argument("--repo-id", default=DEFAULT_QWEN4_TOKENIZER_REPO_ID, help=_HELP_REPO_ID)
    gen_q4_tok.add_argument("--revision", default="", help=_HELP_REVISION_LOCAL)

    cap_q4_eval = subparsers.add_parser(
        "capture-qwen4-eval",
        help="Capture bisectable Qwen4 40L backbone traces, LayerTapBuffer inputs, logits, and ref log-probs.",
    )
    cap_q4_eval.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional local Qwen4 HF checkpoint directory (defaults to cached Qwen/Qwen4-35B-A3B snapshot).",
    )
    cap_q4_eval.add_argument("--output", default="", help=_HELP_OUTPUT_DIR)
    cap_q4_eval.add_argument("--repo-id", default=DEFAULT_QWEN4_EVAL_REPO_ID, help=_HELP_REPO_ID)
    cap_q4_eval.add_argument("--revision", default="", help=_HELP_REVISION_LOCAL)
    cap_q4_eval.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer indices or 'all' (defaults to 0,1,3,20,24,28,32,36,39 on 40L Qwen4).",
    )
    cap_q4_eval.add_argument(
        "--token-ids",
        default=None,
        help="Comma-separated prompt token IDs (defaults to the pinned Qwen4 prompt).",
    )
    cap_q4_eval.add_argument(
        "--tokens-file",
        type=Path,
        default=None,
        help=_HELP_TOKENS_FILE,
    )
    cap_q4_eval.add_argument(
        "--min-tokens",
        type=int,
        default=None,
        help="Deterministically extend the prompt to at least N tokens.",
    )
    cap_q4_eval.add_argument(
        "--max-logit-rows",
        type=int,
        default=DEFAULT_MAX_LOGIT_ROWS,
        help="Number of trailing rows saved in lm_head_logits when stage traces are enabled.",
    )
    cap_q4_eval.add_argument(
        "--no-stage-traces",
        action="store_true",
        help="Omit per-layer traces and lm_head_logits for compact long-sequence eval oracles.",
    )
    cap_q4_eval.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Execution device for untied lm_head evaluation ('cpu' NumPy or 'cuda' PyTorch).",
    )


def _add_dflash2_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    cap_df2 = subparsers.add_parser(
        "capture-dflash2-trace",
        help="Capture bisectable DFlash 2 commit + draft golden trace (synthetic fixture or real checkpoint).",
    )
    cap_df2.add_argument("--output", default="", help=_HELP_OUTPUT_DIR)
    cap_df2.add_argument(
        "--drafter",
        type=Path,
        default=None,
        help="Optional local RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint directory.",
    )
    cap_df2.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Optional local Qwen/Qwen4-35B-A3B target checkpoint directory (for embed_tokens & lm_head).",
    )
    cap_df2.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help="Generate a self-contained tiny synthetic DFlash 2 fixture without external checkpoints.",
    )
    cap_df2.add_argument(
        "--vocab-shortlist",
        type=Path,
        default=None,
        help="Optional '# n_vocab=248320' shortlist text file for real-checkpoint capture.",
    )
    cap_df2.add_argument("--temperature", type=float, default=0.0, help="Candidate selector temperature (0 = greedy).")
    cap_df2.add_argument("--seed", type=int, default=DEFAULT_DFLASH2_SEED, help=_HELP_RNG_SEED)
    cap_df2.add_argument("--repo-id", default="", help=_HELP_REPO_ID)
    cap_df2.add_argument("--revision", default="", help=_HELP_REVISION_LOCAL)

    cap_vocab = subparsers.add_parser(
        "capture-dflash2-vocab",
        help="Calibrate or validate/export a Qwen4 DFlash 2 draft vocabulary shortlist.",
    )
    add_dflash2_vocab_arguments(cap_vocab)


def _add_multimodal_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    _add_vision_parsers(subparsers)
    _add_audio_parsers(subparsers)
    _add_capture_embeddinggemma2_parser(subparsers)
    _add_qwen4_primitive_parsers(subparsers)
    _add_qwen4_phase22_parsers(subparsers)
    _add_dflash2_parsers(subparsers)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warp-golden",
        description="Generate and verify Warp golden reference packages.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate", help="Generate a synthetic golden package.")
    gen.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    gen.add_argument("--seed", type=int, default=42, help=_HELP_RNG_SEED)
    gen.add_argument(
        "--repo-id",
        default="warp/synthetic-layer",
        help=_HELP_REPO_ID,
    )
    gen.add_argument(
        "--revision",
        default="v0.0-s1",
        help=_HELP_REVISION_MANIFEST,
    )

    ext = subparsers.add_parser(
        "extract-qat",
        help="Extract a representative golden package from a local HF QAT checkpoint.",
    )
    ext.add_argument(
        "--input",
        type=Path,
        required=True,
        help=_HELP_INPUT_DIR,
    )
    ext.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    ext.add_argument(
        "--repo-id",
        default=DEFAULT_QAT_REPO_ID,
        help=_HELP_REPO_ID,
    )
    ext.add_argument(
        "--revision",
        default="",
        help=_HELP_REVISION_LOCAL,
    )
    ext.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer indices to extract (e.g. '0,5,47').",
    )
    ext.add_argument(
        "--embed-rows",
        type=int,
        default=DEFAULT_EMBED_ROWS,
        help="Number of leading rows to slice from embed_tokens.weight.",
    )

    cap = subparsers.add_parser(
        "capture-activations",
        help="Capture real Gemma 4 projection input activations and FP64 references.",
    )
    cap.add_argument(
        "--input",
        type=Path,
        required=True,
        help=_HELP_INPUT_DIR,
    )
    cap.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    cap.add_argument(
        "--repo-id",
        default=DEFAULT_QAT_REPO_ID,
        help=_HELP_REPO_ID,
    )
    cap.add_argument(
        "--revision",
        default="",
        help=_HELP_REVISION_LOCAL,
    )
    cap.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer indices to capture (e.g. '0,5,47').",
    )
    cap.add_argument(
        "--token-ids",
        default=None,
        help=_HELP_PROMPT_IDS,
    )
    cap.add_argument(
        "--student-t-seed",
        type=int,
        default=STUDENT_T_SEED,
        help="Deterministic RNG seed for the heavy-tailed Student-t (nu=3) activation fixture.",
    )

    _add_capture_runner_eval_parser(subparsers)
    _add_capture_mtp_trace_parser(subparsers)

    gen_attn = subparsers.add_parser(
        "generate-attn",
        help="Generate synthetic and optional real Gemma 4 FP64/FP32 attention golden oracles.",
    )
    gen_attn.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    gen_attn.add_argument("--seed", type=int, default=42, help=_HELP_RNG_SEED)
    gen_attn.add_argument(
        "--acts-dir",
        type=Path,
        default=None,
        help="Optional captured Gemma 4 activations package directory.",
    )
    gen_attn.add_argument(
        "--warp-file",
        type=Path,
        default=None,
        help="Optional .warp model file providing real Layer 0/5/47 q_norm and k_norm weights.",
    )
    gen_attn.add_argument(
        "--repo-id",
        default=DEFAULT_ATTN_REPO_ID,
        help=_HELP_REPO_ID,
    )
    gen_attn.add_argument(
        "--revision",
        default=DEFAULT_ATTN_REVISION,
        help=_HELP_REVISION_MANIFEST,
    )

    gen_quant = subparsers.add_parser(
        "generate-quant-ref",
        help="Generate clean-room FP64/FP32 Phase 10 quantization, narrow_bf16, SwiGLU, and RMSNorm oracles.",
    )
    gen_quant.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    gen_quant.add_argument("--seed", type=int, default=DEFAULT_QUANT_SEED, help=_HELP_RNG_SEED)
    gen_quant.add_argument(
        "--repo-id",
        default=DEFAULT_QUANT_REPO_ID,
        help=_HELP_REPO_ID,
    )
    gen_quant.add_argument(
        "--revision",
        default=DEFAULT_QUANT_REVISION,
        help=_HELP_REVISION_MANIFEST,
    )

    gen_gdn = subparsers.add_parser(
        "generate-gdn-ref",
        help="Generate clean-room FP64/FP32 Phase 11 GDN and non-paged gated FA2 oracles.",
    )
    gen_gdn.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    gen_gdn.add_argument("--seed", type=int, default=DEFAULT_GDN_SEED, help=_HELP_RNG_SEED)
    gen_gdn.add_argument(
        "--repo-id",
        default=DEFAULT_GDN_REPO_ID,
        help=_HELP_REPO_ID,
    )
    gen_gdn.add_argument(
        "--revision",
        default=DEFAULT_GDN_REVISION,
        help=_HELP_REVISION_MANIFEST,
    )

    gen_moe = subparsers.add_parser(
        "generate-moe-ref",
        help="Generate clean-room FP64/FP32 Phase 14 MoE routing, packing, and hybrid layer oracles.",
    )
    gen_moe.add_argument(
        "--output",
        default="",
        help=_HELP_OUTPUT_DIR,
    )
    gen_moe.add_argument("--seed", type=int, default=DEFAULT_MOE_SEED, help=_HELP_RNG_SEED)
    gen_moe.add_argument(
        "--repo-id",
        default=DEFAULT_MOE_REPO_ID,
        help=_HELP_REPO_ID,
    )
    gen_moe.add_argument(
        "--revision",
        default=DEFAULT_MOE_REVISION,
        help=_HELP_REVISION_MANIFEST,
    )

    _add_multimodal_parsers(subparsers)

    ver = subparsers.add_parser("verify", help="Verify an existing golden package.")
    ver.add_argument("package_dir", type=Path, help="Path to the golden package directory.")

    return parser


def _resolve_output_dir(output_arg: str) -> Path:
    output_raw = output_arg or os.environ.get("WARP_GOLDEN_DIR", "")
    if not output_raw:
        raise GoldenError("--output is required when WARP_GOLDEN_DIR is not set")
    return Path(output_raw)


def _parse_int_csv(raw: str | None, flag_name: str) -> list[int] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",")]
    if not raw.strip() or any(not part for part in parts):
        raise GoldenError(f"invalid {flag_name} value '{raw}': expected comma-separated integers")
    try:
        return [int(part) for part in parts]
    except ValueError as exc:
        raise GoldenError(f"invalid {flag_name} value '{raw}': expected comma-separated integers") from exc


def _run_generate(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_synthetic_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_extract_qat(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = extract_qat_package(
        input_dir=args.input,
        output_dir=output_dir,
        repo_id=args.repo_id,
        revision=args.revision,
        layers=_parse_int_csv(args.layers, "--layers"),
        embed_rows=args.embed_rows,
    )
    print(f"extracted QAT golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_capture_activations(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = capture_activations_package(
        input_dir=args.input,
        output_dir=output_dir,
        repo_id=args.repo_id,
        revision=args.revision,
        layers=_parse_int_csv(args.layers, "--layers"),
        token_ids=_parse_int_csv(args.token_ids, "--token-ids"),
        student_t_seed=args.student_t_seed,
    )
    print(f"captured activation golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _load_tokens_file(path: Path) -> list[int]:
    if not path.is_file():
        raise GoldenError(f"missing --tokens-file: {path}")
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise GoldenError(f"failed to read --tokens-file '{path}': {exc}") from exc
    if not raw:
        raise GoldenError(f"--tokens-file '{path}' is empty")
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GoldenError(f"invalid JSON in --tokens-file '{path}': {exc}") from exc
        if not isinstance(parsed, list) or not parsed or any(type(v) is not int for v in parsed):
            raise GoldenError(f"--tokens-file '{path}' must be a non-empty JSON list of integers")
        return list(parsed)
    parts = raw.replace(",", " ").split()
    try:
        return [int(part) for part in parts]
    except ValueError as exc:
        raise GoldenError(f"invalid integer token ID in --tokens-file '{path}'") from exc


def _parse_layers_arg(raw: str | None) -> list[int] | str | None:
    if raw is None:
        return None
    if raw.strip().lower() == "all":
        return "all"
    return _parse_int_csv(raw, "--layers")


def _resolve_cli_tokens(args: argparse.Namespace) -> list[int] | None:
    if args.token_ids is not None and args.tokens_file is not None:
        raise GoldenError("--token-ids and --tokens-file are mutually exclusive")
    if args.tokens_file is not None:
        return _load_tokens_file(args.tokens_file)
    return _parse_int_csv(args.token_ids, "--token-ids")


def _run_capture_runner_eval(args: argparse.Namespace) -> None:
    tokens = _resolve_cli_tokens(args)
    output_dir = _resolve_output_dir(args.output)
    manifest = capture_runner_eval_package(
        input_dir=args.input,
        output_dir=output_dir,
        repo_id=args.repo_id,
        revision=args.revision,
        layers=_parse_layers_arg(args.layers),
        token_ids=tokens,
        min_tokens=args.min_tokens,
        max_logit_rows=args.max_logit_rows,
        capture_stage_traces=not args.no_stage_traces,
        device=args.device,
    )
    print(f"captured runner eval golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_capture_mtp_trace(args: argparse.Namespace) -> None:
    tokens = _resolve_cli_tokens(args)
    output_dir = _resolve_output_dir(args.output)
    manifest = capture_mtp_trace_package(
        target_dir=args.target,
        assistant_dir=args.assistant,
        output_dir=output_dir,
        repo_id=args.repo_id,
        revision=args.revision,
        token_ids=tokens,
        num_draft_steps=args.num_draft_steps,
        device=args.device,
    )
    print(f"captured MTP trace golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_attn(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_attention_package(
        output_dir=output_dir,
        acts_dir=args.acts_dir,
        warp_file=args.warp_file,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated attention golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_quant_ref(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_quant_ref_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated quantization reference golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_gdn_ref(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_gdn_ref_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated GDN reference golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_moe_ref(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_moe_ref_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated MoE reference golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_qsa_ref(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_qsa_ref_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated QSA reference golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_hc_ref(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_hc_ref_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated 4-HC reference golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_ple_ref(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_ple_ref_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated PLE reference golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_qwen4_vit_ref(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_qwen4_vit_golden(
        output_dir=output_dir,
        hf_model_dir=args.hf_model_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
        device=args.device,
    )
    print(f"generated Qwen4 ViT golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_qwen4_tokenizer_ref(args: argparse.Namespace) -> None:
    output_path = _resolve_output_dir(args.output)
    written, payload = generate_qwen4_tokenizer_parity_fixture(
        output_path=output_path,
        input_dir=args.input,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(
        f"generated Qwen4 tokenizer parity fixture at {written} "
        f"({len(payload['raw_cases'])} raw, {len(payload['chat_cases'])} chat, "
        f"{len(payload['invalid_chat_cases'])} invalid cases)"
    )


def _run_capture_qwen4_eval(args: argparse.Namespace) -> None:
    tokens = _resolve_cli_tokens(args)
    output_dir = _resolve_output_dir(args.output)
    manifest = capture_qwen4_eval_package(
        output_dir=output_dir,
        input_dir=args.input,
        repo_id=args.repo_id,
        revision=args.revision,
        layers=_parse_layers_arg(args.layers),
        token_ids=tokens,
        min_tokens=args.min_tokens,
        max_logit_rows=args.max_logit_rows,
        capture_stage_traces=not args.no_stage_traces,
        device=args.device,
    )
    print(f"captured Qwen4 eval golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_capture_dflash2_trace(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = capture_dflash2_trace_package(
        output_dir=output_dir,
        drafter_dir=args.drafter,
        target_dir=args.target,
        synthetic_fixture=bool(args.synthetic_fixture),
        vocab_shortlist_path=args.vocab_shortlist,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
        temperature=args.temperature,
    )
    print(f"captured DFlash 2 golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_capture_dflash2_vocab(args: argparse.Namespace) -> None:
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


def _run_generate_audio_dsp(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_audio_dsp_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated Audio DSP golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_generate_vision_dsp(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_vision_dsp_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated Vision DSP golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_capture_vision_vit(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = capture_vision_vit_package(
        output_dir=output_dir,
        input_dir=args.input,
        repo_id=args.repo_id,
        revision=args.revision,
        seed=args.seed,
        device=args.device,
        max_logit_rows=args.max_logit_rows,
    )
    print(f"captured Gemma4ViT golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_capture_unified_embedder(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = capture_unified_embedder_package(
        output_dir=output_dir,
        input_dir=args.input,
        repo_id=args.repo_id,
        revision=args.revision,
        seed=args.seed,
        device=args.device,
    )
    print(f"captured UnifiedEmbedder golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_capture_embeddinggemma2(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = capture_embeddinggemma2_package(
        output_dir=output_dir,
        input_dir=args.input,
        repo_id=args.repo_id,
        revision=args.revision,
        seed=args.seed,
        device=args.device,
    )
    print(f"captured EmbeddingGemma2 golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_verify(args: argparse.Namespace) -> None:
    manifest = verify_package(args.package_dir)
    print(f"verified golden package at {args.package_dir} ({len(manifest['tensors'])} tensors)")


def run_cli(argv: list[str]) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "generate": _run_generate,
        "generate-attn": _run_generate_attn,
        "generate-quant-ref": _run_generate_quant_ref,
        "generate-gdn-ref": _run_generate_gdn_ref,
        "generate-moe-ref": _run_generate_moe_ref,
        "generate-qsa-ref": _run_generate_qsa_ref,
        "generate-hc-ref": _run_generate_hc_ref,
        "generate-ple-ref": _run_generate_ple_ref,
        "generate-qwen4-vit-ref": _run_generate_qwen4_vit_ref,
        "generate-qwen4-tokenizer-ref": _run_generate_qwen4_tokenizer_ref,
        "capture-qwen4-eval": _run_capture_qwen4_eval,
        "capture-dflash2-trace": _run_capture_dflash2_trace,
        "capture-dflash2-vocab": _run_capture_dflash2_vocab,
        "generate-vision-dsp": _run_generate_vision_dsp,
        "generate-audio-dsp": _run_generate_audio_dsp,
        "capture-vision-vit": _run_capture_vision_vit,
        "capture-unified-embedder": _run_capture_unified_embedder,
        "capture-embeddinggemma2": _run_capture_embeddinggemma2,
        "extract-qat": _run_extract_qat,
        "capture-activations": _run_capture_activations,
        "capture-runner-eval": _run_capture_runner_eval,
        "capture-mtp-trace": _run_capture_mtp_trace,
        "verify": _run_verify,
    }
    try:
        handlers[args.command](args)
    except GoldenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(run_cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
