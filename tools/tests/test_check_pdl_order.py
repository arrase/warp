"""Unit and CLI tests for tools/check_pdl_order.py using verified sm_120 CUDA 13.1 SASS."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_pdl_order  # noqa: E402

SCRIPT_PATH = TOOLS_DIR / "check_pdl_order.py"
DEFAULT_ALLOW_PATH = TOOLS_DIR / "pdl_order.allow"

# Real sm_120 CUDA 13.1 SASS from clean_pdl_consumer(float* y, const float* x, const float* __restrict__ w, int n)
CLEAN_PDL_CONSUMER_SASS = """\
\tcode for sm_120
\t.target\tsm_120

\t\tFunction : _ZN4warp7kernels18clean_pdl_consumerEPfPKfS3_i
\t.headerflags\t@"EF_CUDA_SM120 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM120)"
        /*0000*/                   LDC R1, c[0x0][0x37c] ;                 /* 0x0000df00ff017b82 */
        /*0010*/                   S2R R0, SR_TID.X ;                      /* 0x0000000000007919 */
        /*0020*/                   S2UR UR4, SR_CTAID.X ;                  /* 0x00000000000479c3 */
        /*0030*/                   LDCU UR5, c[0x0][0x398] ;               /* 0x00007300ff0577ac */
        /*0040*/                   LDC R9, c[0x0][0x360] ;                 /* 0x0000d800ff097b82 */
        /*0050*/                   IMAD R9, R9, UR4, R0 ;                  /* 0x0000000409097c24 */
        /*0060*/                   ISETP.GE.AND P0, PT, R9, UR5, PT ;      /* 0x0000000509007c0c */
        /*0070*/               @P0 EXIT ;                                  /* 0x000000000000094d */
        /*0080*/                   LDC.64 R2, c[0x0][0x390] ;              /* 0x0000e400ff027b82 */
        /*0090*/                   LDCU.64 UR4, c[0x0][0x358] ;            /* 0x00006b00ff0477ac */
        /*00a0*/                   ACQBULK ;                               /* 0x000000000000782e */
        /*00b0*/                   LDC.64 R4, c[0x0][0x388] ;              /* 0x0000e200ff047b82 */
        /*00c0*/                   LDC.64 R6, c[0x0][0x380] ;              /* 0x0000e000ff067b82 */
        /*00d0*/                   IMAD.WIDE R2, R9, 0x4, R2 ;             /* 0x0000000409027825 */
        /*00e0*/                   LDG.E.CONSTANT R2, desc[UR4][R2.64] ;   /* 0x0000000402027981 */
        /*00f0*/                   IMAD.WIDE R4, R9, 0x4, R4 ;             /* 0x0000000409047825 */
        /*0100*/                   LDG.E R5, desc[UR4][R4.64] ;            /* 0x0000000404057981 */
        /*0110*/                   IMAD.WIDE R6, R9, 0x4, R6 ;             /* 0x0000000409067825 */
        /*0120*/                   FMUL R9, R2, R5 ;                       /* 0x0000000502097220 */
        /*0130*/                   STG.E desc[UR4][R6.64], R9 ;            /* 0x0000000906007986 */
        /*0140*/                   PREEXIT ;                               /* 0x000000000000782d */
        /*0150*/                   EXIT ;                                  /* 0x000000000000794d */
\t\t..........
"""

# Synthetic negative 1: activation LDG.E.CONSTANT hoisted before ACQBULK from c[0x0][0x380] (p+0)
HOISTED_CONSTANT_LOAD_SASS = """\
\tcode for sm_120
\t.target\tsm_120

\t\tFunction : _ZN4warp7kernels24hoisted_const_activationEPKfPf
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   LDC.64 R2, c[0x0][0x380] ;
        /*0020*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*0030*/                   IMAD.WIDE R2, R0, 0x4, R2 ;
        /*0040*/                   LDG.E.CONSTANT R3, desc[UR4][R2.64] ;
        /*0050*/                   ACQBULK ;
        /*0060*/                   LDC.64 R4, c[0x0][0x388] ;
        /*0070*/                   IMAD.WIDE R4, R0, 0x4, R4 ;
        /*0080*/                   STG.E desc[UR4][R4.64], R3 ;
        /*0090*/                   PREEXIT ;
        /*00a0*/                   EXIT ;
"""

# Real sm_120 CUDA 13.1 SASS with both LDG.E.CONSTANT (w at p+16) and general LDG.E (x at p+8) before ACQBULK
PRE_WAIT_BOTH_LOADS_SASS = """\
\tcode for sm_120
\t.target\tsm_120

\t\tFunction : _ZN4warp7kernels21explicit_pre_wait_ldgEPfPKfS3_i
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   S2UR UR4, SR_CTAID.X ;
        /*0030*/                   LDCU UR5, c[0x0][0x398] ;
        /*0040*/                   LDC R9, c[0x0][0x360] ;
        /*0050*/                   IMAD R9, R9, UR4, R0 ;
        /*0060*/                   ISETP.GE.AND P0, PT, R9, UR5, PT ;
        /*0070*/               @P0 EXIT ;
        /*0080*/                   LDC.64 R2, c[0x0][0x390] ;
        /*0090*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*00a0*/                   LDC.64 R4, c[0x0][0x388] ;
        /*00b0*/                   LDC.64 R6, c[0x0][0x380] ;
        /*00c0*/                   IMAD.WIDE R2, R9, 0x4, R2 ;
        /*00d0*/                   LDG.E.CONSTANT R3, desc[UR4][R2.64] ;
        /*00e0*/                   IMAD.WIDE R4, R9, 0x4, R4 ;
        /*00f0*/                   LDG.E R4, desc[UR4][R4.64] ;
        /*0100*/                   ACQBULK ;
        /*0110*/                   IMAD.WIDE R6, R9, 0x4, R6 ;
        /*0120*/                   FMUL R9, R4, R3 ;
        /*0130*/                   STG.E desc[UR4][R6.64], R9 ;
        /*0140*/                   PREEXIT ;
        /*0150*/                   EXIT ;
"""

# Synthetic negative 2: general LDG.E (non-CONSTANT) hoisted before ACQBULK
HOISTED_GENERAL_LDG_SASS = """\
\tcode for sm_120
\t.target\tsm_120

\t\tFunction : _ZN4warp7kernels19hoisted_general_ldgEPfPKfi
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   LDC.64 R4, c[0x0][0x388] ;
        /*0020*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*0030*/                   IMAD.WIDE R4, R0, 0x4, R4 ;
        /*0040*/                   LDG.E R5, desc[UR4][R4.64] ;
        /*0050*/                   ACQBULK ;
        /*0060*/                   LDC.64 R2, c[0x0][0x380] ;
        /*0070*/                   IMAD.WIDE R2, R0, 0x4, R2 ;
        /*0080*/                   STG.E desc[UR4][R2.64], R5 ;
        /*0090*/                   PREEXIT ;
        /*00a0*/                   EXIT ;
"""

# Real sm_120 CUDA 13.1 SASS missing ACQBULK altogether (producer_only_no_wait)
MISSING_ACQBULK_SASS = """\
\tcode for sm_120
\t.target\tsm_120

\t\tFunction : _ZN4warp7kernels21producer_only_no_waitEPfPKfi
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   S2UR UR4, SR_CTAID.X ;
        /*0030*/                   LDCU UR5, c[0x0][0x390] ;
        /*0040*/                   LDC R7, c[0x0][0x360] ;
        /*0050*/                   IMAD R7, R7, UR4, R0 ;
        /*0060*/                   ISETP.GE.AND P0, PT, R7, UR5, PT ;
        /*0070*/               @P0 EXIT ;
        /*0080*/                   LDC.64 R2, c[0x0][0x388] ;
        /*0090*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*00a0*/                   LDC.64 R4, c[0x0][0x380] ;
        /*00b0*/                   IMAD.WIDE R2, R7, 0x4, R2 ;
        /*00c0*/                   LDG.E R2, desc[UR4][R2.64] ;
        /*00d0*/                   IMAD.WIDE R4, R7, 0x4, R4 ;
        /*00e0*/                   FADD R7, R2, 1 ;
        /*00f0*/                   STG.E desc[UR4][R4.64], R7 ;
        /*0100*/                   PREEXIT ;
        /*0110*/                   EXIT ;
"""


def test_clean_pdl_consumer_passes() -> None:
    report = check_pdl_order.check_sass_text(CLEAN_PDL_CONSUMER_SASS)
    assert report.ok
    assert len(report.kernels) == 1
    assert report.kernels[0].family == "warp::kernels::clean_pdl_consumer"
    assert report.kernels[0].has_acqbulk
    assert report.kernels[0].pre_wait_loads == ()
    assert report.violations == ()


def test_hoisted_constant_load_fails_with_param_offset() -> None:
    report = check_pdl_order.check_sass_text(HOISTED_CONSTANT_LOAD_SASS)
    assert not report.ok
    assert len(report.violations) == 1
    msg = report.violations[0].message
    assert "warp::kernels::hoisted_const_activation" in msg
    assert "LDG.E.CONSTANT" in msg
    assert "/*0040*/" in msg
    assert "p+0" in msg


def test_hoisted_general_ldg_fails() -> None:
    report = check_pdl_order.check_sass_text(HOISTED_GENERAL_LDG_SASS)
    assert not report.ok
    assert len(report.violations) == 1
    msg = report.violations[0].message
    assert "warp::kernels::hoisted_general_ldg" in msg
    assert "LDG.E" in msg
    assert "/*0040*/" in msg
    assert "p+8" in msg


def test_missing_acqbulk_fails_unless_allowlisted() -> None:
    report = check_pdl_order.check_sass_text(MISSING_ACQBULK_SASS)
    assert not report.ok
    assert len(report.violations) == 1
    msg = report.violations[0].message
    assert "warp::kernels::producer_only_no_wait" in msg
    assert "missing ACQBULK" in msg

    allow_rules = check_pdl_order.load_allow_text("warp::kernels::producer_only_no_wait no-acqbulk\n")
    allowed_report = check_pdl_order.check_sass_text(MISSING_ACQBULK_SASS, allow_rules)
    assert allowed_report.ok
    assert allowed_report.violations == ()
    assert allowed_report.unused_rules == ()


def test_allowlist_permits_audited_weight_while_catching_activation() -> None:
    # Allow weight at p+16 (c[0x0][0x390]), but NOT activation at p+8 (c[0x0][0x388]).
    rules = check_pdl_order.load_allow_text("warp::kernels::explicit_pre_wait_ldg p+16\n")
    report = check_pdl_order.check_sass_text(PRE_WAIT_BOTH_LOADS_SASS, rules)
    assert not report.ok
    assert len(report.violations) == 1
    msg = report.violations[0].message
    assert "/*00f0*/" in msg
    assert "LDG.E" in msg
    assert "p+8" in msg
    assert "allowed: p+16" in msg

    # Allowing both p+8 and p+16 passes cleanly.
    both_rules = check_pdl_order.load_allow_text("warp::kernels::explicit_pre_wait_ldg p+8,p+16\n")
    ok_report = check_pdl_order.check_sass_text(PRE_WAIT_BOTH_LOADS_SASS, both_rules)
    assert ok_report.ok
    assert ok_report.violations == ()


def test_branch_bypassing_acqbulk_and_predicated_acqbulk_are_caught() -> None:
    bypass_sass = """\
\t\tFunction : _ZN4warp7kernels12branch_checkEPfPKfi
        /*0000*/                   LDC.64 R2, c[0x0][0x388] ;
        /*0010*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*0020*/               @P0 BRA 0x0040 ;
        /*0030*/                   ACQBULK ;
        /*0040*/                   LDG.E R3, desc[UR4][R2.64] ;
        /*0050*/                   EXIT ;
"""
    report = check_pdl_order.check_sass_text(bypass_sass)
    assert not report.ok
    assert any("/*0040*/" in v.message and "p+8" in v.message for v in report.violations)

    pred_acqbulk_sass = """\
\t\tFunction : _ZN4warp7kernels14pred_wait_onlyEPfPKfi
        /*0000*/                   LDC.64 R2, c[0x0][0x388] ;
        /*0010*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*0020*/               @P0 ACQBULK ;
        /*0030*/                   LDG.E R3, desc[UR4][R2.64] ;
        /*0040*/                   EXIT ;
"""
    pred_report = check_pdl_order.check_sass_text(pred_acqbulk_sass)
    assert not pred_report.ok
    assert any("/*0030*/" in v.message and "p+8" in v.message for v in pred_report.violations)


def test_ldgsts_and_sym_bank_and_dual_reg_addressing() -> None:
    sass = """\
\t\tFunction : _ZN4warp7kernels13complex_loadsEPfPKfS3_
        /*0000*/                   LDCU.64 UR6, c[0x0][0x388] ;
        /*0010*/                   LDC R8, c[0x0][0x390] ;
        /*0020*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*0030*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR4][UR6.64+R8] ;
        /*0040*/                   LDC.64 R2, c[0x3][0x0] ;
        /*0050*/                   LDG.E.CONSTANT R3, desc[UR4][R2.64] ;
        /*0060*/                   ACQBULK ;
        /*0070*/                   EXIT ;
"""
    report = check_pdl_order.check_sass_text(sass)
    assert not report.ok
    assert len(report.violations) == 2
    assert "p+16,p+8" in report.violations[0].message
    assert "LDGSTS.E.BYPASS.128" in report.violations[0].message
    assert "sym" in report.violations[1].message

    allow = check_pdl_order.load_allow_text("warp::kernels::complex_loads p+8,p+16,sym\n")
    assert check_pdl_order.check_sass_text(sass, allow).ok


def test_default_repo_allowlist_is_valid_and_scoped() -> None:
    rules = check_pdl_order.load_allow(DEFAULT_ALLOW_PATH)
    by_name = {rule.pattern_text: rule.tokens for rule in rules}
    assert len(by_name) == len(rules)
    assert by_name["warp::kernels::w4a16_decode_kernel"] == frozenset({"p+0", "p+8", "p+48"})
    assert by_name["warp::kernels::nvfp4_w4a16_window_kernel"] == frozenset({"p+0", "p+8", "p+48", "p+52"})
    assert by_name["warp::kernels::fp8_w8a16_window_kernel"] == frozenset({"p+0", "p+40", "p+44"})

    # Producer-written activation pointers must never appear in pre-ACQBULK prefetch rules.
    assert "p+16" not in by_name["warp::kernels::w4a16_decode_kernel"]
    assert "p+16" not in by_name["warp::kernels::nvfp4_w4a16_window_kernel"]
    assert "p+8" not in by_name["warp::kernels::fp8_w8a16_window_kernel"]

    offline_rules = {k: v for k, v in by_name.items() if k.startswith("warp::convert_gpu::")}
    assert len(offline_rules) == 17
    assert len(by_name) == 3 + len(offline_rules)
    for tokens in offline_rules.values():
        assert tokens == frozenset({"no-acqbulk"})
    for rule in rules:
        assert "?" not in rule.tokens


def test_stale_unused_allowlist_rule_reported_cleanly() -> None:
    rules = check_pdl_order.load_allow_text("warp::kernels::stale_removed_kernel p+0\n")
    report = check_pdl_order.check_sass_text(CLEAN_PDL_CONSUMER_SASS, rules)
    assert report.ok
    assert len(report.unused_rules) == 1
    assert report.unused_rules[0].pattern_text == "warp::kernels::stale_removed_kernel"


@pytest.mark.parametrize(
    "bad_allow",
    [
        "warp::kernels::missing_tokens\n",
        "warp::kernels::[unclosed p+0\n",
        "warp::kernels::bad_token unknown_token\n",
        "warp::kernels::bad_offset p+-4\n",
        "warp::kernels::trailing_comma p+0,\n",
    ],
)
def test_malformed_allowlist_raises_value_error(bad_allow: str) -> None:
    with pytest.raises(ValueError):
        check_pdl_order.load_allow_text(bad_allow, source="test.allow")


def test_family_name_normalization() -> None:
    assert (
        check_pdl_order.family_name(
            "void warp::(anonymous namespace)::w4a8_kernel<128, Tile<64, 32>>(float*, int const*)"
        )
        == "warp::w4a8_kernel"
    )
    assert check_pdl_order.family_name("plain_kernel") == "plain_kernel"


def test_cli_subprocess_exit_codes_and_diagnostics(tmp_path: Path) -> None:
    clean_sass = tmp_path / "clean.sass"
    clean_sass.write_text(CLEAN_PDL_CONSUMER_SASS, encoding="utf-8")

    hoisted_const_sass = tmp_path / "hoisted_const.sass"
    hoisted_const_sass.write_text(HOISTED_CONSTANT_LOAD_SASS, encoding="utf-8")

    hoisted_gen_sass = tmp_path / "hoisted_gen.sass"
    hoisted_gen_sass.write_text(HOISTED_GENERAL_LDG_SASS, encoding="utf-8")

    missing_wait_sass = tmp_path / "missing_wait.sass"
    missing_wait_sass.write_text(MISSING_ACQBULK_SASS, encoding="utf-8")

    empty_sass = tmp_path / "empty.sass"
    empty_sass.write_text("// no kernels here\n", encoding="utf-8")

    stale_allow = tmp_path / "stale.allow"
    stale_allow.write_text("warp::kernels::unused_entry no-acqbulk\n", encoding="utf-8")

    bad_allow = tmp_path / "bad.allow"
    bad_allow.write_text("warp::kernels::broken_entry invalid_tok\n", encoding="utf-8")

    # Clean consumer passes with exit 0.
    res_ok = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(clean_sass), "--require-kernels"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0
    assert "OK" in res_ok.stdout

    # Synthetic negative 1: hoisted LDG.E.CONSTANT -> exit 1.
    res_const = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(hoisted_const_sass)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_const.returncode == 1
    assert "hoisted_const_activation" in res_const.stderr
    assert "LDG.E.CONSTANT" in res_const.stderr
    assert "p+0" in res_const.stderr

    # Synthetic negative 2: hoisted general LDG.E -> exit 1.
    res_gen = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(hoisted_gen_sass)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_gen.returncode == 1
    assert "hoisted_general_ldg" in res_gen.stderr
    assert "LDG.E" in res_gen.stderr
    assert "p+8" in res_gen.stderr

    # Synthetic negative 3: missing ACQBULK -> exit 1.
    res_missing = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(missing_wait_sass)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode == 1
    assert "producer_only_no_wait" in res_missing.stderr
    assert "missing ACQBULK" in res_missing.stderr

    # Empty SASS dump -> exit 1.
    res_empty = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(empty_sass), "--require-kernels"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_empty.returncode == 1
    assert "zero kernels" in res_empty.stderr

    # Unused allowlist rule warns cleanly and still returns 0 on valid SASS.
    res_stale = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(clean_sass), "--allow", str(stale_allow)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_stale.returncode == 0
    assert "warning: unused allowlist rule" in res_stale.stderr

    # Malformed allowlist -> exit 1 with error diagnostic.
    res_bad_allow = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(clean_sass), "--allow", str(bad_allow)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad_allow.returncode == 1
    assert "invalid allowlist token" in res_bad_allow.stderr


def test_utmaldg_before_and_after_acqbulk_and_allowlist(tmp_path: Path) -> None:
    pre_wait_tma_sass = """\
\tcode for sm_120
\t.target\tsm_120

\t\tFunction : _ZN4warp7kernels16pre_wait_tma_ldgEPv
        /*0000*/                   LDCU.64 UR4, c[0x0][0x380] ;
        /*0010*/                   R2UR UR8, R2 ;
        /*0020*/                   UTMALDG.2D [UR8], [UR4] ;
        /*0030*/                   UIADD3.64 UR18, UPT, UPT, UR4, 0x80, URZ ;
        /*0040*/                   UTMALDG.2D [UR12], [UR18] ;
        /*0050*/                   ACQBULK ;
        /*0060*/                   EXIT ;
"""
    report = check_pdl_order.check_sass_text(pre_wait_tma_sass)
    assert not report.ok
    assert len(report.violations) == 2
    assert "UTMALDG.2D" in report.violations[0].message
    assert "/*0020*/" in report.violations[0].message
    assert "p+0" in report.violations[0].message
    assert "UTMALDG.2D" in report.violations[1].message
    assert "/*0040*/" in report.violations[1].message
    assert "p+0" in report.violations[1].message

    tma_sass_path = tmp_path / "pre_wait_tma.sass"
    tma_sass_path.write_text(pre_wait_tma_sass, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(tma_sass_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "UTMALDG.2D" in proc.stderr
    assert "p+0" in proc.stderr

    allow_rules = check_pdl_order.load_allow_text("warp::kernels::pre_wait_tma_ldg p+0\n")
    assert check_pdl_order.check_sass_text(pre_wait_tma_sass, allow_rules).ok

    post_wait_tma_sass = """\
\tcode for sm_120
\t.target\tsm_120

\t\tFunction : _ZN4warp7kernels17post_wait_tma_ldgEPv
        /*0000*/                   LDCU.64 UR4, c[0x0][0x380] ;
        /*0010*/                   ACQBULK ;
        /*0020*/                   UTMALDG.2D [UR8], [UR4] ;
        /*0030*/                   EXIT ;
"""
    assert check_pdl_order.check_sass_text(post_wait_tma_sass).ok


def test_generic_ld_before_acqbulk_fails_unless_allowlisted(tmp_path: Path) -> None:
    pre_wait_ld_sass = """\
\tcode for sm_120
\t.target\tsm_120

\t\tFunction : _ZN4warp7kernels19pre_wait_generic_ldEPfPKfS3_
        /*0000*/                   LDC.64 R2, c[0x0][0x388] ;
        /*0010*/                   LDC R4, c[0x0][0x390] ;
        /*0020*/                   LD.E R3, [R2.64] ;
        /*0030*/                   LD R5, [R4] ;
        /*0040*/                   ACQBULK ;
        /*0050*/                   EXIT ;
"""
    report = check_pdl_order.check_sass_text(pre_wait_ld_sass)
    assert not report.ok
    assert len(report.violations) == 2
    assert "LD.E" in report.violations[0].message
    assert "/*0020*/" in report.violations[0].message
    assert "p+8" in report.violations[0].message
    assert "LD at /*0030*/" in report.violations[1].message
    assert "p+16" in report.violations[1].message

    ld_sass_path = tmp_path / "pre_wait_ld.sass"
    ld_sass_path.write_text(pre_wait_ld_sass, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--sass-file", str(ld_sass_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "LD.E" in proc.stderr

    allow_rules = check_pdl_order.load_allow_text("warp::kernels::pre_wait_generic_ld p+8,p+16\n")
    assert check_pdl_order.check_sass_text(pre_wait_ld_sass, allow_rules).ok


def test_register_tracer_depth_limit_and_cycle_do_not_poison_memo() -> None:
    # 1. Depth-truncated trace must not poison _memo for shallower queries.
    deep_chain: list[tuple[int, str]] = [(0x0, "LDC.64 R2, c[0x0][0x380]")]
    deep_chain.extend((0x10 * i, "MOV R2, R2") for i in range(1, check_pdl_order.MAX_TRACE_DEPTH + 5))
    deep_tracer = check_pdl_order.RegisterTracer(deep_chain)

    assert deep_tracer.before(len(deep_chain), ("R", 2)) == frozenset()
    assert deep_tracer._memo == {}
    assert deep_tracer.before(5, ("R", 2)) == frozenset({"p+0"})

    # 2. Active cycle hit must not poison _memo for subsequent unblocked queries.
    cycle_ins = [
        (0x0, "LDC R2, c[0x0][0x380]"),
        (0x10, "IADD3 R3, R2, c[0x0][0x388]"),
    ]
    cycle_tracer = check_pdl_order.RegisterTracer(cycle_ins)

    partial_roots, complete = cycle_tracer._before(2, ("R", 3), 0, {(0, ("R", 2))})
    assert partial_roots == frozenset({"p+8"})
    assert not complete
    assert (1, ("R", 3)) not in cycle_tracer._memo

    assert cycle_tracer.before(2, ("R", 3)) == frozenset({"p+0", "p+8"})
