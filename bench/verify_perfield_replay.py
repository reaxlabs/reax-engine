# SPDX-License-Identifier: MIT
"""Real-data CPU parity check of reax14_core.Ensemble (per-field selective escalation, multi-stage cascade,
lazy secondary planning) against the ProtoCascadeEngine reference logic on the 1,000-row public uniform
HF DI sample (2,503 fields, including the 6 >32k d3u-only rows)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "reax14"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import reax14_core as core  # noqa: E402


class _Enc:
    def __init__(self, payload, n_tokens):
        self.payload = payload
        self.n_tokens = n_tokens


class _Plan:
    def __init__(self, items, combine):
        self.items = items
        self.combine = combine


class ReplayBackend:
    """Replays exact recorded part_probabilities from a real GPU journal through reax14_core.Ensemble."""

    def __init__(self, name: str, by_id: dict):
        self.name = name
        self.by_id = by_id
        self.max_batch_tokens = 0
        self.plan_calls = 0
        self.field_calls = 0
        self.multi_q_field_calls = 0

    def options(self, question: dict):
        return core.canonical_keys(question)

    def encode_request(self, state, questions: dict):
        rid = state["id"]
        is_multi = state["n_total_q"] > 1
        self.plan_calls += 1
        rec = self.by_id.get(rid)
        if rec is None:
            raise ValueError(f"{self.name}: maximum context length exceeded (>32k)")
        self.field_calls += len(questions)
        if is_multi:
            self.multi_q_field_calls += len(questions)
        payload = {qid: [rec[qid][k] for k in self.options(q)] for qid, q in questions.items()}
        return _Plan([_Enc(payload, len(questions))], lambda results: results[0])

    def run(self, batch):
        return [e.payload for e in batch]


def proto_field_u(ans: dict) -> float:
    if "probabilities" in ans:
        ps = sorted(ans["probabilities"].values(), reverse=True)
        return 1.0 - (ps[0] - (ps[1] if len(ps) > 1 else 0.0))
    return 1.0 - abs(2.0 * ans["noul"] - 1.0)


def proto_mix_ans(q: dict, ans_list: list) -> dict:
    if len(ans_list) == 1:
        return ans_list[0]
    if "probabilities" in ans_list[0]:
        ks = list(ans_list[0]["probabilities"])
        pm = {k: sum(a["probabilities"][k] for a in ans_list) / len(ans_list) for k in ks}
        s = sum(pm.values())
        return core.answer_of(q, {k: v / s for k, v in pm.items()})
    p = sum(a["noul"] for a in ans_list) / len(ans_list)
    return core.answer_of(q, {"false": 1.0 - p, "true": p})


def proto_infer(questions: dict, parts_by_name: dict, rid: str, stages: list) -> dict:
    """Reference implementation matching d11-wave/engine-proto/test_perfield_proto.py (+ >32k fallthrough)."""
    active = list(questions)
    accum = {q: [] for q in active}
    for pname, tau_next in stages:
        if not active:
            break
        rec = parts_by_name[pname].get(rid)
        if rec is None:
            continue
        next_q = []
        for q in active:
            ans = core.answer_of(questions[q], rec[q])
            accum[q].append(ans)
            if tau_next is not None:
                cur = proto_mix_ans(questions[q], accum[q])
                if tau_next <= 0 or proto_field_u(cur) > tau_next:
                    next_q.append(q)
        active = next_q
    if any(not accum[q] for q in questions):
        return None
    return {q: proto_mix_ans(questions[q], accum[q]) for q in questions}


def max_answer_diff(a: dict, b: dict) -> tuple[bool, float]:
    if a["type"] == "noul":
        dp = abs(a["noul"] - b["noul"])
        flip = (a["noul"] >= 0.5) != (b["noul"] >= 0.5)
        return flip, dp
    dp = max(abs(a["probabilities"][k] - b["probabilities"][k]) for k in a["probabilities"])
    if a["type"] == "choice":
        return a["choice"] != b["choice"], dp
    return abs(a["score"] - b["score"]) > 1e-12, dp


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--journal", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows_path, j_path = Path(args.rows), Path(args.journal)
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    jrows = [json.loads(line) for line in j_path.read_text().splitlines() if line.strip()]
    j_by_id = {r["id"]: r for r in jrows}
    assert len(rows) == len(jrows), (len(rows), len(jrows))

    parts_by_name = {"karpo": {}, "utopia": {}, "d3u": {}}
    for r in jrows:
        pp = r["part_probabilities"]
        for pname in parts_by_name:
            if pname in pp:
                parts_by_name[pname][r["id"]] = pp[pname]

    total_rows = len(rows)
    total_fields = sum(len(r["questions"]) for r in rows)
    multi_q_rows = sum(len(r["questions"]) > 1 for r in rows)
    multi_q_fields = sum(len(r["questions"]) for r in rows if len(r["questions"]) > 1)

    # First verify Trio gate-off vs PerField3 tau=0.0
    def run_arm(name: str, part_names: list[str], gate: dict | None, proto_stages: list | None):
        bes = {p: ReplayBackend(p, parts_by_name[p]) for p in part_names}
        ens = core.Ensemble([core.Part(p, bes[p], 1.0, model=p) for p in part_names], gate=gate)
        ok = unsupported = flips = checked_fields = 0
        max_dp = 0.0
        answers_by_id = {}
        for r in rows:
            st = {"id": r["id"], "n_total_q": len(r["questions"])}
            qs = r["questions"]
            try:
                resp, _ = ens(st, qs)
                ok += 1
                answers_by_id[r["id"]] = resp["answers"]
            except core.Unsupported:
                unsupported += 1
                answers_by_id[r["id"]] = None
            if proto_stages is not None:
                ref = proto_infer(qs, parts_by_name, r["id"], proto_stages)
                got = answers_by_id[r["id"]]
                assert (ref is None) == (got is None), (name, r["id"])
                if ref is not None:
                    for qid in qs:
                        fl, dp = max_answer_diff(got[qid], ref[qid])
                        flips += int(fl)
                        max_dp = max(max_dp, dp)
                        checked_fields += 1
        return {
            "arm": name,
            "ok": ok,
            "unsupported": unsupported,
            "checked_fields": checked_fields,
            "flips_vs_proto": flips,
            "max_abs_dp_vs_proto": max_dp,
            "plan_calls": {p: bes[p].plan_calls for p in part_names},
            "plan_skipped_pct": {p: round(100.0 * (1.0 - bes[p].plan_calls / total_rows), 2) for p in part_names},
            "field_calls": {p: bes[p].field_calls for p in part_names},
            "field_pct": {p: round(100.0 * bes[p].field_calls / total_fields, 2) for p in part_names},
            "multi_q_field_calls": {p: bes[p].multi_q_field_calls for p in part_names},
            "multi_q_field_pct": {p: round(100.0 * bes[p].multi_q_field_calls / multi_q_fields, 2) for p in part_names},
        }, answers_by_id

    report = {
        "rows_sha256": sha256_file(rows_path),
        "journal_sha256": sha256_file(j_path),
        "total_rows": total_rows,
        "total_fields": total_fields,
        "multi_q_rows": multi_q_rows,
        "multi_q_fields": multi_q_fields,
        "arms": {},
    }

    trio_res, trio_ans = run_arm("Trio_GateOff", ["karpo", "utopia", "d3u"], None, None)
    report["arms"]["Trio_GateOff"] = trio_res

    pf3_zero_res, pf3_zero_ans = run_arm(
        "PerField3_TauZero",
        ["karpo", "utopia", "d3u"],
        {"enabled": True, "per_field": True, "uncertainty": "margin",
         "stages": [{"part": "karpo", "tau": 0.0}, {"part": "utopia", "tau": 0.0}, {"part": "d3u"}]},
        [("karpo", 0.0), ("utopia", 0.0), ("d3u", None)],
    )
    trio_flips = 0
    trio_max_dp = 0.0
    for r in rows:
        for qid in r["questions"]:
            fl, dp = max_answer_diff(trio_ans[r["id"]][qid], pf3_zero_ans[r["id"]][qid])
            trio_flips += int(fl)
            trio_max_dp = max(trio_max_dp, dp)
    pf3_zero_res["flips_vs_trio_gate_off"] = trio_flips
    pf3_zero_res["max_abs_dp_vs_trio_gate_off"] = trio_max_dp
    report["arms"]["PerField3_TauZero"] = pf3_zero_res

    specs = [
        ("ReqGate2_030", ["karpo", "utopia"],
         {"enabled": True, "per_field": False, "uncertainty": "margin",
          "stages": [{"part": "karpo", "tau": 0.30}, {"part": "utopia"}]}, None),
        ("PerField2_030", ["karpo", "utopia"],
         {"enabled": True, "per_field": True, "uncertainty": "margin",
          "stages": [{"part": "karpo", "tau": 0.30}, {"part": "utopia"}]},
         [("karpo", 0.30), ("utopia", None)]),
        ("PerField2_040", ["karpo", "utopia"],
         {"enabled": True, "per_field": True, "uncertainty": "margin",
          "stages": [{"part": "karpo", "tau": 0.40}, {"part": "utopia"}]},
         [("karpo", 0.40), ("utopia", None)]),
        ("PerField3_25_35", ["karpo", "utopia", "d3u"],
         {"enabled": True, "per_field": True, "uncertainty": "margin",
          "stages": [{"part": "karpo", "tau": 0.25}, {"part": "utopia", "tau": 0.35}, {"part": "d3u"}]},
         [("karpo", 0.25), ("utopia", 0.35), ("d3u", None)]),
        ("PerField3_30_55", ["karpo", "utopia", "d3u"],
         {"enabled": True, "per_field": True, "uncertainty": "margin",
          "stages": [{"part": "karpo", "tau": 0.30}, {"part": "utopia", "tau": 0.55}, {"part": "d3u"}]},
         [("karpo", 0.30), ("utopia", 0.55), ("d3u", None)]),
    ]
    for name, pnames, gate, proto_st in specs:
        res, _ = run_arm(name, pnames, gate, proto_st)
        report["arms"][name] = res

    # Multi-Q savings comparison: PerField2_030 vs ReqGate2_030
    req_mq = report["arms"]["ReqGate2_030"]["multi_q_field_calls"]["utopia"]
    pf_mq = report["arms"]["PerField2_030"]["multi_q_field_calls"]["utopia"]
    report["multi_q_savings_tau30_pct"] = round(100.0 * (1.0 - pf_mq / req_mq), 2) if req_mq else 0.0

    # Strict assertions
    assert trio_flips == 0 and trio_max_dp <= 1e-14, (trio_flips, trio_max_dp)
    for name, res in report["arms"].items():
        if res["checked_fields"] > 0:
            assert res["flips_vs_proto"] == 0, (name, res["flips_vs_proto"])
            assert res["max_abs_dp_vs_proto"] <= 1e-14, (name, res["max_abs_dp_vs_proto"])

    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
