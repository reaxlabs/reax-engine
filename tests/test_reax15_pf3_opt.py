# SPDX-License-Identifier: MIT
"""CPU tests for REAX 1.5 PF3 optimizations (reax-engine-weekly-opt-20261206):
- karpo_contract.Layout.plan(header_questions=...) multi-segment header parity
- karpo_contract.slice_sequences token-for-token identity vs fresh plan(..., header_questions=...)
- qwen_natives.D3UTemplate.encode_request(header_questions=...) header + temperature_by_questions parity
- reax14_core.Ensemble preserve_header & zero-tokenization PartPlan sharing (full + sliced)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "reax14"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import reax14_core as core  # noqa: E402
from engine import karpo_contract as K  # noqa: E402
from engine import qwen_natives as QN  # noqa: E402
from engine.backends.base import Encoded, RequestPlan  # noqa: E402


class _FakeTokenizer:
    """Deterministic byte-level tokenizer supporting chat_template and encode for karpo/d3u contract tests."""

    def __init__(self):
        self.all_special_tokens = ["<bos>", "<eos>"]

    def get_added_vocab(self):
        return {"<mask>": 9999}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        sys_msg = msgs[0]["content"]
        usr_msg = msgs[1]["content"]
        return f"<bos>SYS:{sys_msg}\nUSR:{usr_msg}\nMOD:"

    def encode(self, text: str, add_special_tokens=False):
        # Single-token codes A..Z and '(' so Layout.__post_init__ checks pass cleanly
        if text == "(":
            return [40]
        if text == ") ":
            return [41]
        if len(text) == 1 and "A" <= text <= "Z":
            return [100 + ord(text) - ord("A")]
        out = []
        i = 0
        while i < len(text):
            if text[i] == "(" and i + 2 < len(text) and "A" <= text[i + 1] <= "Z" and text[i + 2] == ")":
                out.append(40)
                out.append(100 + ord(text[i + 1]) - ord("A"))
                i += 2
            elif text[i] == "(":
                out.append(40)
                i += 1
            elif text[i:i + 2] == ") ":
                out.append(41)
                i += 2
            elif i > 0 and text[i - 1] == "(" and "A" <= text[i] <= "Z":
                out.append(100 + ord(text[i]) - ord("A"))
                i += 1
            else:
                out.append(1000 + ord(text[i]))
                i += 1
        return out

    def __call__(self, text: str, add_special_tokens=False, return_offsets_mapping=False):
        ids = []
        offsets = []
        i = 0
        while i < len(text):
            if text[i] == "(" and i + 2 < len(text) and "A" <= text[i + 1] <= "Z" and text[i + 2] == ")":
                ids.extend([40, 100 + ord(text[i + 1]) - ord("A")])
                offsets.extend([(i, i + 1), (i + 1, i + 2)])
                i += 2
            elif text[i] == "(":
                ids.append(40)
                offsets.append((i, i + 1))
                i += 1
            elif text[i:i + 2] == ") ":
                ids.append(41)
                offsets.append((i, i + 2))
                i += 2
            elif i > 0 and text[i - 1] == "(" and "A" <= text[i] <= "Z":
                ids.append(100 + ord(text[i]) - ord("A"))
                offsets.append((i, i + 1))
                i += 1
            else:
                ids.append(1000 + ord(text[i]))
                offsets.append((i, i + 1))
                i += 1
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


class TestKarpoHeaderParityAndSlice(unittest.TestCase):
    def setUp(self):
        self.tok = _FakeTokenizer()
        self.layout = K.Layout(self.tok, ["A", "B", "C", "D"])
        self.state = "Customer order #42 arrived damaged after 9 days in transit."
        self.qs = {
            "q1": {"type": "noul", "instructions": "Is a refund warranted?"},
            "q2": {"type": "choice", "instructions": "Pick severity", "criteria": {"low": "Minor", "high": "Major"}},
            "q3": {"type": "score", "instructions": "Rate urgency", "criteria": ["Low", "Medium", "High"]},
        }

    def test_single_escalated_field_preserves_header_and_multi_segment(self):
        full = self.layout.plan({"state": self.state, "questions": self.qs}, max_length=4096)
        self.assertEqual(len(full), 1)
        sub_qs = {"q2": self.qs["q2"]}
        sub = self.layout.plan({"state": self.state, "questions": sub_qs}, max_length=4096, header_questions=self.qs)
        self.assertEqual(len(sub), 1)
        s_full, s_sub = full[0], sub[0]
        # Shared block (seg == 0) must be identical
        n_shared_full = sum(1 for g in s_full.segments if g == 0)
        n_shared_sub = sum(1 for g in s_sub.segments if g == 0)
        self.assertEqual(n_shared_sub, n_shared_full)
        self.assertEqual(s_sub.input_ids[:n_shared_sub], s_full.input_ids[:n_shared_full])
        # Single escalated field from multi-Q MUST keep seg=1 (not seg=0) so global bidirectional attention matches full!
        self.assertEqual(set(s_sub.segments), {0, 1})
        self.assertEqual(s_sub.keys, ("q2",))
        # Branch tokens and positions must match q2 in full
        q2_idx = [i for i, g in enumerate(s_full.segments) if g == 2]
        sub_idx = [i for i, g in enumerate(s_sub.segments) if g == 1]
        self.assertEqual([s_sub.input_ids[i] for i in sub_idx], [s_full.input_ids[i] for i in q2_idx])
        self.assertEqual([s_sub.positions[i] for i in sub_idx], [s_full.positions[i] for i in q2_idx])

    def test_slice_sequences_matches_fresh_plan_exactly(self):
        full = self.layout.plan({"state": self.state, "questions": self.qs}, max_length=4096)
        for keep in (["q1"], ["q2"], ["q1", "q3"], ["q2", "q3"], ["q1", "q2", "q3"]):
            sub_qs = {k: self.qs[k] for k in keep}
            fresh = self.layout.plan({"state": self.state, "questions": sub_qs}, max_length=4096, header_questions=self.qs)
            sliced = K.slice_sequences(full, keep, max_length=4096)
            self.assertEqual(sliced, fresh, f"mismatch for keep={keep}")

    def test_slice_sequences_across_split_parts(self):
        # Force multi-part split with small max_length
        full_unsplit = self.layout.plan({"state": self.state, "questions": self.qs}, max_length=4096)[0]
        n_shared = sum(1 for g in full_unsplit.segments if g == 0)
        tight = n_shared + 220
        full_split = self.layout.plan({"state": self.state, "questions": self.qs}, max_length=tight)
        self.assertGreater(len(full_split), 1)
        fresh = self.layout.plan({"state": self.state, "questions": {"q1": self.qs["q1"], "q3": self.qs["q3"]}},
                                 max_length=tight, header_questions=self.qs)
        sliced = K.slice_sequences(full_split, ["q1", "q3"], max_length=tight)
        self.assertEqual(sliced, fresh)


class TestD3UHeaderAndTemperatureParity(unittest.TestCase):
    def test_d3u_header_questions_keeps_prompt_and_multiq_temp(self):
        tok = _FakeTokenizer()
        dc = {
            "format_id": "d3-code-readout-v1",
            "prompt": "d3",
            "prompt_layout": "header-v1",
            "attention_mode": "prefix_bidir",
            "pooling": "last",
            "codes": ["A", "B", "C", "D"],
            "temperature": 1.0,
            "temperature_by_questions": {"max_questions": [1], "temperature": [1.046, 1.0]},
            "max_length": 131072,
        }
        tmpl = QN.D3UTemplate(tok, dc)
        state = "Order delayed 5 days."
        qs = {
            "q1": {"type": "noul", "instructions": "Refund?"},
            "q2": {"type": "choice", "instructions": "Tier?", "criteria": {"a": "Low", "b": "High"}},
        }
        full_rows, full_info = tmpl.encode_request(state, qs)
        sub_rows, sub_info = tmpl.encode_request(state, {"q2": qs["q2"]}, header_questions=qs)
        # Temperature must stay 1.0 (multi-Q), NOT 1.046 (single-Q)!
        self.assertEqual(full_info["temperature"], 1.0)
        self.assertEqual(sub_info["temperature"], 1.0)
        self.assertEqual(sub_info["header"], 2)
        # Token IDs and state-block split for q2 must be byte-identical to full!
        self.assertEqual(sub_rows["q2"], full_rows["q2"])


class _SharedPlanFakeBackend:
    """Fake karpo-like backend implementing encode_request(..., header_questions=), plan_signature, slice_request_plan."""

    def __init__(self, probs_map, sig=("karpo", 32768)):
        self.probs_map = probs_map
        self._sig = sig
        self.encodes = 0
        self.slices = 0
        self.seen_headers = []

    def options(self, q):
        return core.canonical_keys(q)

    def plan_signature(self):
        return self._sig

    def encode_request(self, state, questions, *, header_questions=None):
        self.encodes += 1
        self.seen_headers.append((list(questions), list(header_questions) if header_questions is not None else None))
        return RequestPlan([Encoded(payload=list(questions), n_tokens=10 + len(questions), n_options=0)], lambda r: r[0])

    def slice_request_plan(self, prev_rplan, sub_questions):
        self.slices += 1
        return RequestPlan([Encoded(payload=list(sub_questions), n_tokens=10 + len(sub_questions), n_options=0)], lambda r: r[0])

    def run(self, batch):
        return [{k: self.probs_map[k] for k in e.payload} for e in batch]


class TestEnsembleHeaderAndSharedPlan(unittest.TestCase):
    def test_shared_plan_full_and_sliced_with_d3u_header_preserved(self):
        qs = {
            "q1": {"type": "noul", "instructions": "Q1"},
            "q2": {"type": "noul", "instructions": "Q2"},
        }
        # Stage 0 (k78): confident on q1 (margin u=0.10 <= 0.25), uncertain on q2 (margin u=0.80 > 0.25)
        b0 = _SharedPlanFakeBackend({"q1": [0.05, 0.95], "q2": [0.40, 0.60]}, sig=("karpo", 32768))
        # Stage 1 (s784073): same sig! Also uncertain on q2 so it escalates to stage 2
        b1 = _SharedPlanFakeBackend({"q1": [0.10, 0.90], "q2": [0.45, 0.55]}, sig=("karpo", 32768))
        # Stage 2 (d3u): different sig -> must receive header_questions=qs!
        b2 = _SharedPlanFakeBackend({"q1": [0.20, 0.80], "q2": [0.10, 0.90]}, sig=("d3u", 131072))

        ens = core.Ensemble(
            [core.Part("k78", b0, 1.0), core.Part("soup", b1, 1.0), core.Part("d3u", b2, 1.0)],
            gate={"enabled": True, "per_field": True, "uncertainty": "margin",
                  "stages": [{"part": "k78", "tau": 0.25}, {"part": "soup", "tau": 0.35}, {"part": "d3u"}]},
        )
        _, prov = ens("state", qs)
        self.assertEqual(b0.encodes, 1)
        self.assertEqual(b1.encodes, 0)       # sliced from b0's plan -> zero tokenization!
        self.assertEqual(b1.slices, 1)
        self.assertEqual(prov["parts"]["soup"]["plan_reused"], "sliced")
        self.assertEqual(b2.encodes, 1)
        self.assertEqual(b2.seen_headers, [(["q2"], ["q1", "q2"])])   # full header preserved for d3u!

        # Single-Q request that escalates: Stage 1 reuses Stage 0 full plan directly (0 encodes, 0 slices!)
        _, prov1 = ens("state", {"q2": qs["q2"]})
        self.assertEqual(b0.encodes, 2)
        self.assertEqual(b1.encodes, 0)
        self.assertEqual(b1.slices, 1)
        self.assertEqual(prov1["parts"]["soup"]["plan_reused"], "full")


class TestNvfp4QuantizedWrapper(unittest.TestCase):
    def test_nvfp4_quantized_slicing_and_scale_identity(self):
        try:
            import torch
            from engine.nv4_ct import Nvfp4Quantized
        except ImportError:
            self.skipTest("torch unavailable in CPU test env")
        raw = torch.arange(24, dtype=torch.bfloat16).view(1, 6, 4)
        xg = torch.tensor([0.5], dtype=torch.float32)
        q = Nvfp4Quantized(
            xq=torch.zeros((6, 2), dtype=torch.uint8),
            xs=torch.zeros((16,), dtype=torch.uint8),
            xg=xg, xg0=xg.reshape(()), shape=raw.shape, dtype=raw.dtype, raw=raw,
        )
        # Slicing for last_layer_at_markers returns raw BF16 slice
        sliced = q[:, torch.tensor([1, 4])]
        self.assertTrue(torch.equal(sliced, raw[:, [1, 4]]))
        self.assertEqual(q.shape, torch.Size([1, 6, 4]))


if __name__ == "__main__":
    unittest.main()
