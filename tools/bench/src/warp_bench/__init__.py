"""Benchmark comparison, L3 serving, competitive comparator, and suite runner for Warp."""

from warp_bench.bench_compete import CompeteConfig, EngineTarget, render_comparison_markdown, run_compete_async
from warp_bench.bench_diff import compare_runs, is_schema_v1, load_json
from warp_bench.bench_serve import (
    ServeBenchConfig,
    compute_stats,
    format_bench_result_json,
    render_l3_vs_l2_overhead,
    run_l3_bench_async,
)
from warp_bench.bench_suite import (
    MODEL_BENCH_SPECS,
    L3SuiteOptions,
    ModelBenchSpec,
    ProbeEnvironment,
    gemm_ref_filename,
    l3_baseline_filename,
    parse_suites_filter,
    read_warp_model_id,
    reference_matches,
)
from warp_bench.nvml_helper import THROTTLE_MASK, NvmlMonitor, NvmlSnapshot, VramPeakPoller, is_throttled
from warp_bench.sse_client import HttpStatusError, KeepAliveHttpClient, StreamMetrics, parse_sse_frames

__all__ = [
    "MODEL_BENCH_SPECS",
    "THROTTLE_MASK",
    "CompeteConfig",
    "EngineTarget",
    "HttpStatusError",
    "KeepAliveHttpClient",
    "L3SuiteOptions",
    "ModelBenchSpec",
    "NvmlMonitor",
    "NvmlSnapshot",
    "ProbeEnvironment",
    "ServeBenchConfig",
    "StreamMetrics",
    "VramPeakPoller",
    "compare_runs",
    "compute_stats",
    "format_bench_result_json",
    "gemm_ref_filename",
    "is_schema_v1",
    "is_throttled",
    "l3_baseline_filename",
    "load_json",
    "parse_sse_frames",
    "parse_suites_filter",
    "read_warp_model_id",
    "reference_matches",
    "render_comparison_markdown",
    "render_l3_vs_l2_overhead",
    "run_compete_async",
    "run_l3_bench_async",
]
