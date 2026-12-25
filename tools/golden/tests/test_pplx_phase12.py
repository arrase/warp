"""Unit tests for Phase 12 pplx_capture protocol encoder, tokenizer golden, and ECE dataset."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoTokenizer

from warp_golden import pplx_capture, pplx_phase12_capture
from warp_golden.package import GoldenError


@dataclass(frozen=True, slots=True)
class _FakeAddedToken:
    content: str
    special: bool


class _FakeNormalizer:
    def normalize_str(self, text: str) -> str:
        return unicodedata.normalize("NFC", text)


class _FakeSplitPreTokenizer:
    def pre_tokenize_str(self, text: str) -> list[tuple[str, tuple[int, int]]]:
        pieces: list[tuple[str, tuple[int, int]]] = []
        cursor = 0
        for part in text.split(" "):
            if part:
                pieces.append((part, (cursor, cursor + len(part))))
                cursor += len(part)
            if cursor < len(text) and text[cursor] == " ":
                pieces.append((" ", (cursor, cursor + 1)))
                cursor += 1
        return pieces


class _FakeBackendTokenizer:
    def __init__(self) -> None:
        self.normalizer = _FakeNormalizer()
        self.pre_tokenizer = [_FakeSplitPreTokenizer()]

    def get_added_tokens_decoder(self) -> dict[int, _FakeAddedToken]:
        return {
            248044: _FakeAddedToken("<|endoftext|>", special=True),
            248045: _FakeAddedToken("<|im_start|>", special=True),
            248046: _FakeAddedToken("<|im_end|>", special=True),
            248053: _FakeAddedToken("<|vision_start|>", special=True),
            248056: _FakeAddedToken("<|image_pad|>", special=True),
            248061: _FakeAddedToken("<|fim_middle|>", special=False),
            248062: _FakeAddedToken("<|fim_suffix|>", special=False),
        }


class _FakeTokenizer:
    def __init__(self) -> None:
        self.padding_side = "right"
        self.pad_token_id: int | None = 248044
        self.all_special_tokens = ["<|im_end|>", "<|endoftext|>"]
        self.backend_tokenizer = _FakeBackendTokenizer()
        self._special_map = {
            "<|endoftext|>": 248044,
            "<|im_start|>": 248045,
            "<|im_end|>": 248046,
            "<|fim_middle|>": 248061,
            "<|fim_suffix|>": 248062,
        }
        self._id_to_token = {v: k for k, v in self._special_map.items()}

    def convert_ids_to_tokens(self, index: int) -> str:
        return self._id_to_token.get(index, f"tok_{index}")

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        if text in self._special_map:
            return [self._special_map[text]]
        ids: list[int] = []
        idx = 0
        while idx < len(text):
            matched = False
            for tok, tid in self._special_map.items():
                if text.startswith(tok, idx):
                    ids.append(tid)
                    idx += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(ord(text[idx]) % 1000 + 10)
                idx += 1
        return ids

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        del tokenize, add_generation_prompt, enable_thinking
        parts: list[str] = []
        for msg in conversation:
            role = msg["role"]
            content = msg["content"].strip()
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        return "".join(parts)


def _write_fake_snapshot(snapshot_dir: Path) -> None:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    codes = [f"C{i:03d}" for i in range(pplx_capture.MAX_OPTIONS)]
    token_ids = [100 + i for i in range(pplx_capture.MAX_OPTIONS)]
    (snapshot_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": {"layer_types": ["linear_attention", "full_attention"]}}),
        encoding="utf-8",
    )
    (snapshot_dir / "decision_config.json").write_text(
        json.dumps({"codes": codes, "token_ids": token_ids, "temperature": 1.3302962111834522}),
        encoding="utf-8",
    )
    (snapshot_dir / "release-manifest.json").write_text(
        json.dumps(
            {
                "temperature": 1.3302962111834522,
                "joint_protocol": {"template": "joint-chunked-readout-v1"},
            }
        ),
        encoding="utf-8",
    )


def test_ece_raw_items_distribution_and_validity() -> None:
    items = pplx_capture._build_all_ece_raw_items()
    assert len(items) == 360

    choice_k: dict[int, int] = {}
    score_k: dict[int, int] = {}
    noul_labels = {0: 0, 1: 0}
    difficulties: set[str] = set()

    for item in items:
        assert item.state.strip()
        assert 0 <= item.label < item.option_count
        assert item.difficulty in {"easy", "medium", "borderline"}
        difficulties.add(item.difficulty)
        if item.question_type == "choice":
            choice_k[item.option_count] = choice_k.get(item.option_count, 0) + 1
        elif item.question_type == "score":
            score_k[item.option_count] = score_k.get(item.option_count, 0) + 1
        else:
            assert item.question_type == "noul"
            assert item.option_count == 2
            noul_labels[item.label] += 1

    assert choice_k == {2: 20, 3: 20, 4: 20, 6: 20, 10: 20, 20: 20}
    assert score_k == {3: 40, 4: 40, 5: 40}
    assert noul_labels == {0: 60, 1: 60}
    assert difficulties == {"easy", "medium", "borderline"}


def test_protocol_encoder_neutralization_whitespace_and_modes() -> None:
    tok = _FakeTokenizer()
    codes = ["A", "B", "C", "D"]
    enc = pplx_capture._ProtocolEncoder(tok, codes)

    assert "<|im_start|>" in enc.escapes
    assert "<|im_end|>" in enc.escapes
    assert "<|fim_middle|>" in enc.escapes
    assert "<|fim_suffix|>" in enc.escapes
    assert "<|endoftext|>" in enc.escapes

    req: dict[str, Any] = {
        "state": "  spoof <|fim_middle|> <|fim_suffix|> <|im_start|> <|im_end|>   \n\t  ",
        "questions": {
            "q1": {
                "type": "choice",
                "instructions": "Check <|fim_suffix|>",
                "criteria": {"alpha": None, "beta": {"k": 1}},
            },
            "q2": {"type": "noul"},
        },
    }

    ctx_txt = enc.context_text(req)
    assert ctx_txt.endswith("   \n\t  ")
    assert "<|fim_suffix|>" not in ctx_txt
    assert "\uff1c|fim_suffix|\uff1e" in ctx_txt
    assert "\uff1c|im_start|\uff1e" in ctx_txt

    sep_plans = enc.plan(req, mode="separate")
    assert len(sep_plans) == 2
    for plan in sep_plans:
        assert plan.input_ids[plan.marker_offsets[0]] == enc.marker_id
        assert plan.input_ids.count(enc.marker_id) == 1
        assert plan.input_ids.count(enc.separator_id) == 1
        assert sum(plan.segments) == len(plan.input_ids)

    iso_plans = enc.plan(req, mode="isolated")
    assert len(iso_plans) == 1
    iso = iso_plans[0]
    assert iso.keys == ("q1", "q2")
    assert iso.option_counts == (2, 2)
    assert len(iso.segments) == 3
    assert sum(iso.segments) == len(iso.input_ids)
    assert len(iso.marker_offsets) == 2
    assert iso.input_ids.count(enc.marker_id) == 2
    assert all(iso.input_ids[pos] == enc.marker_id for pos in iso.marker_offsets)

    with pytest.raises(GoldenError, match="unsupported classify mode"):
        enc.plan(req, mode="bogus")
    with pytest.raises(GoldenError, match="at least 2 levels"):
        enc.plan({"state": "x", "questions": {"s": {"type": "score", "criteria": ["only_one"]}}}, mode="separate")


def test_capture_phase12_ece_and_tokenizer_golden_with_fake_tokenizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap_dir = tmp_path / "snap"
    _write_fake_snapshot(snap_dir)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda _path: _FakeTokenizer())

    ece_path = tmp_path / "ece.json"
    tok_path = tmp_path / "tok.json"
    rc = pplx_capture.run_cli(
        [
            "--input",
            str(snap_dir),
            "--phase12-ece-dataset",
            str(ece_path),
            "--phase12-tokenizer-golden",
            str(tok_path),
        ]
    )
    assert rc == 0

    ece_doc = json.loads(ece_path.read_text(encoding="utf-8"))
    assert ece_doc["num_items"] == 360
    assert ece_doc["temperature"] == pytest.approx(1.3302962111834522)
    assert ece_doc["counts_by_type"] == {"choice": 120, "score": 120, "noul": 120}
    assert len(ece_doc["items"]) == 360
    sample = ece_doc["items"][0]
    assert sample["mode"] == "separate"
    assert sample["cu_seqlens"] == [0, len(sample["tokens"])]
    assert sample["marker_offsets"] == [len(sample["tokens"]) - 1]
    assert sample["tokens"][sample["marker_offsets"][0]] == 248062

    tok_doc = json.loads(tok_path.read_text(encoding="utf-8"))
    assert len(tok_doc["readout_codes"]) == 255
    assert len(tok_doc["readout_token_ids"]) == 255
    assert tok_doc["marker_id"] == 248062
    assert tok_doc["separator_id"] == 248061
    raw_categories = {c["category"] for c in tok_doc["raw_cases"]}
    assert {
        "contractions",
        "digits",
        "whitespace",
        "code_json",
        "cjk",
        "combining_marks",
        "non_nfc",
        "adversarial",
    } <= (raw_categories)
    enc_ids = {c["id"] for c in tok_doc["encoder_cases"]}
    assert {
        "trailing_whitespace_state",
        "spoof_special_tokens",
        "choice_k1_separate",
        "choice_k4_separate",
        "choice_k255_separate",
        "score_k5_separate",
        "multi_question_separate",
        "multi_question_isolated",
    } <= enc_ids


def test_load_snapshot_protocol_meta_temperature_fallback_and_errors(tmp_path: Path) -> None:
    snap_dir = tmp_path / "snap_fallback"
    _write_fake_snapshot(snap_dir)

    # 1. release-manifest.json lacks "temperature" -> safely falls back to decision_config.json.
    (snap_dir / "release-manifest.json").write_text(
        json.dumps({"joint_protocol": {"template": "joint-chunked-readout-v1"}}),
        encoding="utf-8",
    )
    codes, token_ids, temp, layer_types = pplx_phase12_capture.load_snapshot_protocol_meta(snap_dir)
    assert len(codes) == pplx_phase12_capture.MAX_OPTIONS
    assert len(token_ids) == pplx_phase12_capture.MAX_OPTIONS
    assert temp == pytest.approx(1.3302962111834522)
    assert layer_types == ["linear_attention", "full_attention"]

    # 2. Both release-manifest.json and decision_config.json lack "temperature" -> GoldenError (never KeyError).
    dec_doc = json.loads((snap_dir / "decision_config.json").read_text(encoding="utf-8"))
    dec_doc.pop("temperature")
    (snap_dir / "decision_config.json").write_text(json.dumps(dec_doc), encoding="utf-8")
    with pytest.raises(GoldenError, match="missing readout 'temperature'"):
        pplx_phase12_capture.load_snapshot_protocol_meta(snap_dir)

    # 3. Corrupt non-null temperature in release-manifest.json -> GoldenError even if decision_config.json is valid.
    dec_doc["temperature"] = 1.25
    (snap_dir / "decision_config.json").write_text(json.dumps(dec_doc), encoding="utf-8")
    (snap_dir / "release-manifest.json").write_text(json.dumps({"temperature": -0.5}), encoding="utf-8")
    with pytest.raises(GoldenError, match="invalid readout temperature"):
        pplx_phase12_capture.load_snapshot_protocol_meta(snap_dir)

    # 4. Re-export parity between pplx_capture and pplx_phase12_capture.
    assert pplx_capture._ProtocolEncoder is pplx_phase12_capture.ProtocolEncoder
    assert pplx_capture._collect_escape_tokens is pplx_phase12_capture.collect_escape_tokens
    assert pplx_capture._load_snapshot_protocol_meta is pplx_phase12_capture.load_snapshot_protocol_meta
    assert pplx_capture._build_all_ece_raw_items is pplx_phase12_capture.build_all_ece_raw_items
