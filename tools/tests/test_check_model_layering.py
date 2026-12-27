"""Unit and CLI tests for tools/check_model_layering.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_model_layering  # noqa: E402

SCRIPT_PATH = TOOLS_DIR / "check_model_layering.py"


def _run_cli(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


def _write(root: Path, rel_path: str, content: str) -> Path:
    dest = root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest


def test_real_repo_passes() -> None:
    res = _run_cli(REPO_ROOT)
    assert res.returncode == 0, res.stderr
    assert "OK" in res.stdout


def test_shared_file_with_models_include_fails(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/scheduler/scheduler_core.cpp",
        '#include "models/gemma4_12b/runner.hpp"\n',
    )
    res = _run_cli(tmp_path)
    assert res.returncode == 1
    assert "src/scheduler/scheduler_core.cpp:1: no-model-include:" in res.stderr


@pytest.mark.parametrize(
    ("rel_path", "line", "expected_token"),
    [
        ("src/sampling/phase_sampler.cpp", "int gemma4_eos = 106;\n", "gemma4"),
        ("src/sampling/dialect.hpp", 'constexpr const char* kTag = "<|channel>";\n', "<|channel>"),
        ("src/kernels/elem.cu", "// Qwen3_5 tuning note\n", "Qwen3_5"),
        ("include/warp.h", "/* <think> marker */\n", "<think>"),
        ("src/eval/eval_core.cpp", 'constexpr const char* kTag = "<|tool_call>";\n', "<|tool_call>"),
        ("src/eval/eval_core.cpp", 'constexpr const char* kTag = "<tool_call|>";\n', "<tool_call|>"),
        ("src/golden/golden.cpp", 'constexpr const char* kTag = "<tool_response|>";\n', "<tool_response|>"),
        ("src/internal/helper.hpp", 'constexpr const char* kTag = "<|think|>";\n', "<|think|>"),
        ("src/gdn/gdn_layout.cpp", "// pplx layout note\n", "pplx"),
        ("src/gdn/gdn_state_pool.cpp", "// qwen4 state pool\n", "qwen4"),
        ("src/speculative/suffix_drafter.cpp", "// gemma4 suffix tuning\n", "gemma4"),
        ("src/speculative/draft_policy.cpp", 'constexpr const char* kTag = "<|channel>";\n', "<|channel>"),
    ],
)
def test_shared_file_with_model_name_or_dialect_tag_fails(
    tmp_path: Path, rel_path: str, line: str, expected_token: str
) -> None:
    _write(tmp_path, rel_path, line)
    res = _run_cli(tmp_path)
    assert res.returncode == 1
    assert f"{rel_path}:1: no-model-token:" in res.stderr
    assert expected_token in res.stderr


def test_shared_cmake_referencing_warp_model_target_fails(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/scheduler/CMakeLists.txt",
        "target_link_libraries(warp_scheduler PRIVATE warp_model_gemma4_12b)\n",
    )
    res = _run_cli(tmp_path)
    assert res.returncode == 1
    assert "src/scheduler/CMakeLists.txt:1: no-cmake-model-dep:" in res.stderr
    assert "warp_model_gemma4_12b" in res.stderr


def test_shared_cmake_referencing_warp_speculative_mtp_target_fails(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/speculative/CMakeLists.txt",
        "target_link_libraries(warp_speculative_core PRIVATE warp_speculative_mtp)\n",
    )
    res = _run_cli(tmp_path)
    assert res.returncode == 1
    assert "src/speculative/CMakeLists.txt:1: no-cmake-model-dep:" in res.stderr
    assert "warp_speculative_mtp" in res.stderr


def test_shared_cmake_referencing_models_path_fails(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/eval/CMakeLists.txt",
        'target_include_directories(warp_eval_core PRIVATE "${CMAKE_SOURCE_DIR}/src/models/foo")\n',
    )
    res = _run_cli(tmp_path)
    assert res.returncode == 1
    assert "src/eval/CMakeLists.txt:1: no-cmake-model-dep:" in res.stderr
    assert "src/models/" in res.stderr


def test_model_directory_is_allowed_to_reference_model_names_and_tags(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/models/gemma4_12b/runner.cpp",
        'constexpr const char* kModel = "gemma4";\nconstexpr const char* kTag = "<|channel>";\n',
    )
    res = _run_cli(tmp_path)
    assert res.returncode == 0, res.stderr
    assert "OK" in res.stdout


def test_warp_format_allowlist_allows_arch_enum_but_forbids_models_include(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/internal/warp/warp_format.hpp",
        "enum class WarpArchId { GEMMA4_UNIFIED = 1U, QWEN3_5 = 3U };\n",
    )
    _write(
        tmp_path,
        "src/internal/warp/warp_convert.hpp",
        "WarpArchId arch_id = WarpArchId::GEMMA4_UNIFIED;\n",
    )
    res_ok = _run_cli(tmp_path)
    assert res_ok.returncode == 0, res_ok.stderr

    _write(
        tmp_path,
        "src/internal/warp/warp_format.hpp",
        '#include "models/gemma4_12b/runner.hpp"\nenum class WarpArchId { GEMMA4_UNIFIED = 1U };\n',
    )
    res_fail = _run_cli(tmp_path)
    assert res_fail.returncode == 1
    assert "src/internal/warp/warp_format.hpp:1: no-model-include:" in res_fail.stderr


def test_nonexistent_root_returns_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    assert check_model_layering.main(["--root", str(missing)]) == 1
