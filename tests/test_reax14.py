# SPDX-License-Identifier: MIT
"""CPU tests of reax14 (reax14/): config-only weights, the coverage rule with provenance, gate on/off equivalence at tau 0,
TTA mapping round-trip, serve.py-equivalent packing, part building through the registry (fake registry and the real
registry's pins), precision mapping, the latency gate harness with a fake backend, the kit adapter and the HTTP server.
No torch, no GPU, no weights."""
from __future__ import annotations

import json
import math
import sys
import threading
import types
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
R14 = ROOT / "reax14"
for p in (str(R14), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import decision_index.engines  # noqa: F401
except ImportError:  # minimal stand-in for the kit's Engine / Unsupported (as reax13/test_bundle.py)
    pkg = types.ModuleType("decision_index")
    eng = types.ModuleType("decision_index.engines")

    class Unsupported(ValueError):
        pass

    class _Engine:
        provenance = {}

        def __init__(self, **options):
            self.options = options

        def warmup(self):
            pass

    eng.Engine, eng.Unsupported = _Engine, Unsupported
    pkg.engines = eng
    sys.modules.setdefault("decision_index", pkg)
    sys.modules.setdefault("decision_index.engines", eng)

import reax14_core as core  # noqa: E402
import reax14_latency as lat  # noqa: E402
import reax14_parts as parts_mod  # noqa: E402
import reax14_precision as prec  # noqa: E402
from reax14_engine import Reax14Engine  # noqa: E402
from decision_index.engines import Unsupported as KitUnsupported  # noqa: E402


# ------------------------------------------------------------------------------------------------ fakes
class Enc:
    def __init__(self, payload, n_tokens, n_options, aux=None):
        self.payload, self.n_tokens, self.n_options, self.aux = payload, n_tokens, n_options, aux


class Plan:
    def __init__(self, items, combine):
        self.items, self.combine = items, combine


def _keys(q):
    return core.canonical_keys(q)


class FakeBackend:
    """Registry-backend stand-in. Probabilities depend on (seed, option key, position): `bias` adds to the logit of the
    option shown FIRST (a position bias, so TTA changes the answer); `max_input_tokens` refuses long requests with
    ValueError at encode (the backend API's "too long input"). request_level=True exposes encode_request (one item per
    request, run() returns {qid: probs}) like karpo's multi-question block."""

    def __init__(self, seed=0, max_input_tokens=10_000, bias=0.0, request_level=False, max_batch_tokens=0, max_batch_items=None):
        self.seed, self.max_input_tokens, self.bias = seed, max_input_tokens, bias
        self.max_batch_tokens, self.runs, self.encodes = max_batch_tokens, [], 0
        if max_batch_items is not None:
            self.max_batch_items = max_batch_items
        if request_level:
            self.encode_request = self._encode_request

    def options(self, question):
        return _keys(question)

    def _tokens(self, state, question):
        return len(json.dumps(state)) // 4 + len(json.dumps(question)) // 4 + 1

    def _probs(self, question):
        keys = self.options(question)
        logits = []
        for pos, k in enumerate(keys):
            h = sum(ord(c) * (i + 1) for i, c in enumerate(str(k))) + 7 * self.seed
            logits.append((h % 97) / 23.0 + (self.bias if pos == 0 else 0.0))
        m = max(logits)
        e = [math.exp(x - m) for x in logits]
        s = sum(e)
        return [v / s for v in e]

    def encode(self, state, question):
        self.encodes += 1
        n = self._tokens(state, question)
        if n > self.max_input_tokens:
            raise ValueError(f"maximum context length exceeded: {n} > {self.max_input_tokens} tokens")
        return Enc(("q", question), n, len(self.options(question)))

    def _encode_request(self, state, questions):
        self.encodes += 1
        n = sum(self._tokens(state, q) for q in questions.values())
        if n > self.max_input_tokens:
            raise ValueError(f"question needs {n} tokens; the limit is {self.max_input_tokens}")
        return Plan([Enc(("block", questions), n, 0)], lambda results: results[0])

    def run(self, batch):
        self.runs.append(len(batch))
        out = []
        for e in batch:
            kind, x = e.payload
            out.append({k: self._probs(q) for k, q in x.items()} if kind == "block" else self._probs(x))
        return out


def choice(*keys, instr="pick"):
    return {"type": "choice", "instructions": instr, "criteria": {k: f"option {k}" for k in keys}}


NOUL = {"type": "noul", "instructions": "is it?"}
SCORE = {"type": "score", "instructions": "rate", "criteria": ["low", "mid", "high"]}
QS = {"a": choice("red", "blue", "green"), "b": NOUL, "c": SCORE}


def part(name, backend, weight=0.5, tta=False):
    return core.Part(name=name, backend=backend, weight=weight, tta=tta, model=name)


def solo(backend, questions, state="s", tta=False):
    return core.execute_part(part("x", backend, tta=tta), core.plan_part(part("x", backend, tta=tta), state, questions), questions)


def base_config(**over):
    cfg = json.loads((R14 / "reax14.json").read_text())
    cfg.update(over)
    return cfg


# ------------------------------------------------------------------------------------------------ weights
class TestWeightsFromConfig(unittest.TestCase):
    def test_mix_uses_config_weights_exactly(self):
        a, b = FakeBackend(seed=1), FakeBackend(seed=2)
        pa, pb = solo(a, QS), solo(b, QS)
        for wa, wb in ((0.5, 0.5), (0.8, 0.2), (3.0, 1.0)):
            ens = core.Ensemble([part("A", FakeBackend(seed=1), wa), part("B", FakeBackend(seed=2), wb)])
            resp, prov = ens("s", QS)
            self.assertEqual(prov["weights_config"], {"A": wa, "B": wb})
            self.assertAlmostEqual(sum(prov["weights_used"].values()), 1.0)
            for k in QS["a"]["criteria"]:
                want = (wa * pa["a"][k] + wb * pb["a"][k]) / (wa + wb)
                self.assertAlmostEqual(resp["answers"]["a"]["probabilities"][k], want, places=12)
            self.assertAlmostEqual(resp["answers"]["b"]["noul"], (wa * pa["b"]["true"] + wb * pb["b"]["true"]) / (wa + wb), places=12)

    def test_default_config_is_plain_mean(self):
        cfg = core.validate_config(base_config())
        self.assertEqual([p["weight"] for p in cfg["parts"]], [0.5, 0.5])

    def test_weight_is_required_and_positive(self):
        for bad in (None, 0, -1, float("nan"), True, "0.5"):
            cfg = base_config()
            if bad is None:
                del cfg["parts"][0]["weight"]
            else:
                cfg["parts"][0]["weight"] = bad
            with self.assertRaises(core.ConfigError, msg=repr(bad)):
                core.validate_config(cfg)
        with self.assertRaises(core.ConfigError):
            core.Ensemble([part("A", FakeBackend(), 0)])

    def test_kit_options_cannot_set_weights(self):
        ens = core.Ensemble([part("A", FakeBackend(seed=1)), part("B", FakeBackend(seed=2))])
        for opt in ({"weights": "0.9,0.1"}, {"weight": "1"}, {"gate": "1"}, {"tta": "1"}):
            with self.assertRaises(ValueError):
                Reax14Engine(config=str(R14 / "reax14.json"), ensemble=ens, **opt)

    def test_no_weight_literals_outside_config(self):
        # weights enter only through Part.weight (built from the config); the core holds no per-part numbers
        src = (R14 / "reax14_core.py").read_text() + (R14 / "reax14_engine.py").read_text()
        self.assertNotIn("0.5 *", src)
        self.assertNotIn(".5*", src)


class StateOnceFake(FakeBackend):
    """A state-once backend stand-in (d3 shared_state + shared_group): item payload ("so", state_key, prefix_len, suffix_len, q);
    plan_shared groups items with the same state key and leaves nothing plain, like qwen35.plan_shared for a shared state
    block; run() records each call's packed tokens and fails like the GPU at `fail_at` packed tokens or more."""
    shared = True

    def __init__(self, prefix=50, suffix=20, fail_at=None, **kw):
        super().__init__(**kw)
        self.prefix, self.suffix, self.fail_at, self.packed, self.plans = prefix, suffix, fail_at, [], 0

    def _encode_request(self, state, questions):
        items = [Enc(("so", state, self.prefix, self.suffix, q), self.prefix + self.suffix, len(self.options(q)))
                 for q in questions.values()]
        keys = list(questions)
        return Plan(items, lambda results: dict(zip(keys, results)))

    def plan_shared(self, batch):
        self.plans += 1
        buckets = {}
        for i, e in enumerate(batch):
            buckets.setdefault(e.payload[1], []).append(i)
        return [], [(["s"] * batch[ix[0]].payload[2], [(["t"] * batch[i].payload[3], i) for i in ix]) for ix in buckets.values()]

    def run(self, batch):
        n = core.packed_tokens(self, batch)
        self.packed.append(n)
        if self.fail_at is not None and n >= self.fail_at:
            raise RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED")
        self.runs.append(len(batch))
        return [self._probs(e.payload[4]) for e in batch]


def _qs(n):
    return {f"q{i}": choice("x", "y", "z", instr=f"pick {i}") for i in range(n)}


class TestPackCap(unittest.TestCase):
    def mk(self, cap, **kw):
        be = StateOnceFake(request_level=True, **kw)
        return be, core.Part("d3u", be, 1.0, pack="request", max_pack_tokens=cap)

    def test_under_cap_is_one_call_without_planning(self):
        be, p = self.mk(1000)
        plan = core.plan_part(p, "s", _qs(5))
        self.assertEqual(plan.groups, [[[0, 1, 2, 3, 4]]])
        self.assertEqual(be.plans, 0)                      # fast path: plain sum (350) <= cap, no extra planning
        be0, p0 = self.mk(0)
        self.assertEqual(core.plan_part(p0, "s", _qs(5)).groups, [[[0, 1, 2, 3, 4]]])

    def test_split_under_cap_same_answers(self):
        qs = _qs(5)                                         # one call would pack 50 + 5*20 = 150 tokens
        be, p = self.mk(120)
        plan = core.plan_part(p, "s", qs)
        self.assertEqual(plan.groups, [[[0, 1, 2], [3, 4]]])   # 50+3*20=110, then 50+2*20=90
        out = core.execute_part(p, plan, qs)
        self.assertEqual(be.runs, [3, 2])
        self.assertTrue(all(n <= 120 for n in be.packed))
        ref_be, ref_p = self.mk(0)
        self.assertEqual(out, core.execute_part(ref_p, core.plan_part(ref_p, "s", qs), qs))
        self.assertEqual(set(out), set(qs))                 # nothing dropped

    def test_cap_prevents_the_failing_forward(self):
        qs = _qs(8)                                         # unsplit: 50 + 8*20 = 210 packed tokens
        be, p = self.mk(0, fail_at=200)
        with self.assertRaises(RuntimeError):
            core.execute_part(p, core.plan_part(p, "s", qs), qs)
        be, p = self.mk(150, fail_at=200)
        out = core.execute_part(p, core.plan_part(p, "s", qs), qs)
        self.assertEqual(len(out), 8)
        self.assertTrue(max(be.packed) <= 150)

    def test_single_item_over_cap_is_unsupported_and_coverage_partial(self):
        be, p = self.mk(60)                                 # one item alone needs 50 + 20 = 70
        with self.assertRaises(ValueError) as cm:
            core.plan_part(p, "s", _qs(3))
        self.assertIn("never truncated", str(cm.exception))
        karpo = FakeBackend(seed=1)
        ens = core.Ensemble([part("karpo", karpo), p])
        resp, prov = ens("s", QS)
        self.assertEqual(prov["coverage"], "partial")
        self.assertEqual(prov["parts"]["d3u"]["status"], "unsupported")
        self.assertIn("per-call cap is 60", prov["parts"]["d3u"]["reason"])
        self.assertEqual(prov["weights_used"], {"karpo": 1.0})
        self.assertEqual(be.runs, [])                       # no model work by the refusing part
        alone = solo(FakeBackend(seed=1), QS)
        for k, v in alone["a"].items():
            self.assertAlmostEqual(resp["answers"]["a"]["probabilities"][k], v, places=12)

    def test_split_logged_in_provenance(self):
        be, p = self.mk(120)
        _, prov = core.Ensemble([p])("s", _qs(5))
        self.assertEqual(prov["parts"]["d3u"]["split_calls"], [2])
        be, p = self.mk(1000)
        _, prov = core.Ensemble([p])("s", _qs(5))
        self.assertNotIn("split_calls", prov["parts"]["d3u"])

    def test_items_without_shared_planner_cost_their_length(self):
        be = FakeBackend()
        items = [Enc(None, 40, 2) for _ in range(5)]
        self.assertEqual(core.pack_request(be, items, 100), [[0, 1], [2, 3], [4]])
        with self.assertRaises(ValueError):
            core.pack_request(be, items, 30)
        self.assertEqual(core.pack_request(FakeBackend(max_batch_items=2), items, 1000), [[0, 1], [2, 3], [4]])

    def test_oversized_request_packs_under_max_item_tokens(self):
        be = FakeBackend()
        items = [Enc(None, 10, 2), Enc(None, 10, 2), Enc(None, 90, 2), Enc(None, 10, 2)]
        with self.assertRaises(ValueError):
            core.pack_request(be, items, 50)
        self.assertEqual(core.pack_request(be, items, 50, "d3u", 100), [[0, 1], [2, 3]])   # the request packs under 100
        with self.assertRaises(ValueError):
            core.pack_request(be, items, 50, "d3u", 80)

    def test_config_and_default(self):
        cfg = base_config()
        d3 = [p for p in cfg["parts"] if p["model"] == "d3-ultra"][0]
        self.assertEqual(d3["max_pack_tokens"], 100000)     # shipped default config sets the cap explicitly
        core.validate_config(cfg)
        for bad in (-1, 1.5, True, "100"):
            c = base_config()
            c["parts"][1]["max_pack_tokens"] = bad
            with self.assertRaises(core.ConfigError):
                core.validate_config(c)
        c = base_config()
        c["parts"][0]["max_pack_tokens"] = 1000             # karpo packs like serve.py: a cap there is a config error
        with self.assertRaises(core.ConfigError):
            core.validate_config(c)
        self.assertEqual(parts_mod.max_pack_tokens("d3-ultra", {"pack": "request"}), 100000)
        self.assertEqual(parts_mod.max_pack_tokens("d3-ultra", {"pack": "request", "max_pack_tokens": 0}), 0)
        self.assertEqual(parts_mod.max_pack_tokens("d3-ultra", {"pack": "serve"}), 0)
        self.assertEqual(parts_mod.max_pack_tokens("karpo-decision-31b", {"pack": "request"}), 0)

    def test_matches_registry_plan_shared(self):
        try:
            from engine.backends.qwen35 import Qwen35Backend
        except Exception as exc:  # engine deps missing on this host
            self.skipTest(f"qwen35 backend not importable: {exc}")
        be = Qwen35Backend.__new__(Qwen35Backend)
        be.shared, be.shared_group, be.shared_min, be.max_batch_items = True, True, 4, 0
        state = list(range(100, 140))                       # 40-token state block shared by every item
        items = [Enc(state + [7, i, i, 9] * (3 + i), 40 + 4 * (3 + i), 2, 40) for i in range(6)]
        self.assertEqual(core.packed_tokens(be, items), 40 + sum(4 * (3 + i) for i in range(6)))
        groups = core.pack_request(be, items, 100)
        self.assertGreater(len(groups), 1)
        self.assertEqual(sorted(i for g in groups for i in g), list(range(6)))
        for g in groups:
            self.assertLessEqual(core.packed_tokens(be, [items[i] for i in g]), 100)
        with self.assertRaises(ValueError):
            core.pack_request(be, items, 50)                # item 5 alone: 40 + 32 = 72 > 50


# ------------------------------------------------------------------------------------------------ coverage
class TestCoverage(unittest.TestCase):
    def setUp(self):
        self.short = FakeBackend(seed=1, max_input_tokens=200)   # "karpo" with a small limit
        self.long = FakeBackend(seed=2, max_input_tokens=100_000)
        self.ens = core.Ensemble([part("karpo", self.short), part("d3u", self.long)])

    def test_both_support(self):
        resp, prov = self.ens("short state", QS)
        self.assertEqual(prov["coverage"], "all")
        self.assertEqual({n: r["status"] for n, r in prov["parts"].items()}, {"karpo": "used", "d3u": "used"})
        self.assertEqual(prov["weights_used"], {"karpo": 0.5, "d3u": 0.5})

    def test_one_refuses_other_answers_alone(self):
        state = "x" * 4000
        resp, prov = self.ens(state, QS)
        self.assertEqual(prov["coverage"], "partial")
        self.assertEqual(prov["parts"]["karpo"]["status"], "unsupported")
        self.assertIn("maximum context length", prov["parts"]["karpo"]["reason"])
        self.assertEqual(prov["parts"]["d3u"]["status"], "used")
        self.assertEqual(prov["weights_used"], {"d3u": 1.0})
        alone = solo(FakeBackend(seed=2, max_input_tokens=100_000), QS, state)
        for k, v in alone["a"].items():
            self.assertAlmostEqual(resp["answers"]["a"]["probabilities"][k], v, places=12)
        self.assertEqual(self.short.runs, [])          # the refusing part did no model work

    def test_none_supports_is_refused_without_model_work(self):
        state = "x" * 800_000
        with self.assertRaises(core.Unsupported) as cm:
            self.ens(state, QS)
        self.assertIn("never truncated", str(cm.exception))
        self.assertEqual(self.short.runs + self.long.runs, [])

    def test_run_errors_are_not_refusals(self):
        class Boom(FakeBackend):
            def run(self, batch):
                raise RuntimeError("CUDA error")
        ens = core.Ensemble([part("karpo", Boom()), part("d3u", FakeBackend(seed=2))])
        with self.assertRaises(RuntimeError):
            ens("s", QS)

    def test_kit_maps_refusal_and_http_provenance(self):
        eng = Reax14Engine(config=str(R14 / "reax14.json"), ensemble=self.ens)
        with self.assertRaises(KitUnsupported):
            eng("x" * 800_000, QS)
        resp, prov = eng("x" * 4000, QS)
        self.assertEqual(prov["coverage"], "partial")


# ------------------------------------------------------------------------------------------------ gate
class TestGate(unittest.TestCase):
    def build(self, gate):
        return core.Ensemble([part("karpo", FakeBackend(seed=1)), part("d3u", FakeBackend(seed=2))], gate=gate)

    def test_tau_zero_equals_gate_off(self):
        off, _ = self.build(None)("s", QS)
        on, prov = self.build({"enabled": True, "tau": 0.0, "base": "karpo"})("s", QS)
        self.assertEqual(off, on)
        self.assertTrue(prov["gate"]["open"])
        self.assertEqual(prov["weights_used"], {"karpo": 0.5, "d3u": 0.5})

    def test_tau_zero_open_even_for_certain_base(self):
        class Certain(FakeBackend):
            def _probs(self, q):
                n = len(self.options(q))
                return [1.0] + [0.0] * (n - 1)
        ens = core.Ensemble([part("karpo", Certain()), part("d3u", FakeBackend(seed=2))], gate={"enabled": True, "tau": 0, "base": "karpo"})
        off = core.Ensemble([part("karpo", Certain()), part("d3u", FakeBackend(seed=2))])
        self.assertEqual(ens("s", QS)[0], off("s", QS)[0])

    def test_high_tau_skips_partner(self):
        d3u = FakeBackend(seed=2)
        ens = core.Ensemble([part("karpo", FakeBackend(seed=1)), part("d3u", d3u)], gate={"enabled": True, "tau": 1.0, "base": "karpo"})
        resp, prov = ens("s", QS)
        self.assertFalse(prov["gate"]["open"])
        self.assertEqual(prov["parts"]["d3u"]["status"], "skipped_by_gate")
        self.assertEqual(d3u.encodes, 0)       # lazy secondary planning: skipped part is never tokenized
        self.assertEqual(d3u.runs, [])
        alone = solo(FakeBackend(seed=1), QS)
        self.assertAlmostEqual(resp["answers"]["a"]["probabilities"]["red"], alone["a"]["red"], places=12)

    def test_threshold_on_max_field_uncertainty(self):
        base = solo(FakeBackend(seed=1), QS)
        u = max(1 - max(d.values()) for d in base.values())
        below = core.Ensemble([part("karpo", FakeBackend(seed=1)), part("d3u", FakeBackend(seed=2))],
                              gate={"enabled": True, "tau": u - 1e-9, "base": "karpo"})("s", QS)[1]
        above = core.Ensemble([part("karpo", FakeBackend(seed=1)), part("d3u", FakeBackend(seed=2))],
                              gate={"enabled": True, "tau": u + 1e-9, "base": "karpo"})("s", QS)[1]
        self.assertTrue(below["gate"]["open"])
        self.assertFalse(above["gate"]["open"])
        self.assertAlmostEqual(below["gate"]["max_field_uncertainty"], u)

    def test_gate_config_validation(self):
        cfg = base_config(gate={"enabled": True, "tau": 0.1, "base": "nope"})
        with self.assertRaises(core.ConfigError):
            core.validate_config(cfg)
        cfg = base_config(gate={"enabled": True, "tau": "x", "base": "karpo"})
        with self.assertRaises(core.ConfigError):
            core.validate_config(cfg)
        for bad_gate in (
            {"enabled": True, "per_field": "yes", "base": "karpo", "tau": 0.3},
            {"enabled": True, "uncertainty": "entropy", "base": "karpo", "tau": 0.3},
            {"enabled": True, "stages": [{"part": "karpo"}]},
            {"enabled": True, "stages": [{"part": "karpo", "tau": 0.3}, {"part": "karpo"}]},
            {"enabled": True, "stages": [{"part": "karpo", "tau": 0.3}, {"part": "d3u", "tau": 0.4}]},
            {"enabled": True, "stages": [{"part": "karpo", "tau": True}, {"part": "d3u"}]},
            {"enabled": True, "stages": [{"part": "nope", "tau": 0.3}, {"part": "d3u"}]},
        ):
            with self.assertRaises(core.ConfigError, msg=repr(bad_gate)):
                core.validate_config(base_config(gate=bad_gate))

    def test_margin_vs_max_uncertainty(self):
        d_choice = {"a": 0.55, "b": 0.35, "c": 0.05, "d": 0.05}
        self.assertAlmostEqual(core.question_uncertainty(d_choice, "max"), 0.45, places=12)
        self.assertAlmostEqual(core.question_uncertainty(d_choice, "margin"), 0.80, places=12)
        d_noul = {"false": 0.30, "true": 0.70}
        self.assertAlmostEqual(core.question_uncertainty(d_noul, "max"), 0.30, places=12)
        self.assertAlmostEqual(core.question_uncertainty(d_noul, "margin"), 0.60, places=12)

    def test_per_field_three_stage_selective_escalation_and_lazy_plan(self):
        class FixedBackend(FakeBackend):
            def __init__(self, table, **kw):
                super().__init__(request_level=True, **kw)
                self.table = table
                self.seen_qids = []

            def _encode_request(self, state, questions):
                self.seen_qids.append(list(questions))
                return super()._encode_request(state, questions)

            def _probs(self, q):
                return list(self.table[q["instructions"]])

        qs = {
            "easy": choice("x", "y", "z", instr="easy"),
            "mid": choice("x", "y", "z", instr="mid"),
            "hard": {"type": "noul", "instructions": "hard"},
        }
        # margin u = 1 - (p1 - p2):
        # easy: karpo [0.95, 0.03, 0.02] -> u=0.08 <= 0.25 -> stops at karpo
        # mid:  karpo [0.55, 0.40, 0.05] -> u=0.85 > 0.25 -> escalates to soup
        #       soup  [0.98, 0.01, 0.01] -> mix(2:1) [0.6933, 0.27, 0.0367] -> u=0.5767;
        #       with tau1=0.60 stops at soup!
        # hard: karpo [0.45, 0.55] -> u=0.90 > 0.25 -> escalates to soup
        #       soup  [0.52, 0.48] -> mix(2:1) [0.4733, 0.5267] -> u=0.9467 > 0.60 -> escalates to d3u
        b_k = FixedBackend({"easy": [0.95, 0.03, 0.02], "mid": [0.55, 0.40, 0.05], "hard": [0.45, 0.55]})
        b_s = FixedBackend({"easy": [0.10, 0.80, 0.10], "mid": [0.98, 0.01, 0.01], "hard": [0.52, 0.48]})
        b_d = FixedBackend({"easy": [0.10, 0.10, 0.80], "mid": [0.10, 0.80, 0.10], "hard": [0.10, 0.90]})
        gate = {
            "enabled": True,
            "per_field": True,
            "uncertainty": "margin",
            "stages": [
                {"part": "karpo", "tau": 0.25},
                {"part": "soup", "tau": 0.60},
                {"part": "d3u"},
            ],
        }
        ens = core.Ensemble([part("karpo", b_k, 2.0), part("soup", b_s, 1.0), part("d3u", b_d, 1.0)], gate=gate)
        resp, prov = ens("s", qs)
        self.assertEqual(b_k.seen_qids, [["easy", "mid", "hard"]])
        self.assertEqual(b_s.seen_qids, [["mid", "hard"]])         # easy NOT re-encoded or run by soup
        self.assertEqual(b_d.seen_qids, [["hard"]])                # ONLY hard escalated to d3u
        self.assertEqual(prov["field_parts"], {"easy": ["karpo"], "mid": ["karpo", "soup"], "hard": ["karpo", "soup", "d3u"]})
        self.assertEqual(prov["parts"]["soup"]["fields"], 2)
        self.assertEqual(prov["parts"]["d3u"]["fields"], 1)
        self.assertAlmostEqual(resp["answers"]["easy"]["probabilities"]["x"], 0.95, places=12)
        self.assertAlmostEqual(resp["answers"]["mid"]["probabilities"]["x"], (2 * 0.55 + 1 * 0.98) / 3, places=12)
        self.assertAlmostEqual(resp["answers"]["hard"]["noul"], (2 * 0.55 + 1 * 0.48 + 1 * 0.90) / 4, places=12)

        # When all fields resolve by stage 1, stage 2 (d3u) is skipped with ZERO encodes and ZERO runs
        b_k2 = FixedBackend({"easy": [0.95, 0.03, 0.02], "mid": [0.55, 0.40, 0.05]})
        b_s2 = FixedBackend({"easy": [0.95, 0.03, 0.02], "mid": [0.98, 0.01, 0.01]})
        b_d2 = FixedBackend({"easy": [0.10, 0.10, 0.80], "mid": [0.10, 0.80, 0.10]})
        ens2 = core.Ensemble([part("karpo", b_k2, 1.0), part("soup", b_s2, 1.0), part("d3u", b_d2, 1.0)], gate=gate)
        _, prov2 = ens2("s", {"easy": qs["easy"], "mid": qs["mid"]})
        self.assertEqual(b_d2.encodes, 0)
        self.assertEqual(b_d2.runs, [])
        self.assertEqual(prov2["parts"]["d3u"]["status"], "skipped_by_gate")

    def test_per_field_three_stage_tau_zero_equals_gate_off(self):
        parts_off = [part("karpo", FakeBackend(seed=1), 1.0), part("soup", FakeBackend(seed=2), 1.0), part("d3u", FakeBackend(seed=3), 1.0)]
        parts_on = [part("karpo", FakeBackend(seed=1), 1.0), part("soup", FakeBackend(seed=2), 1.0), part("d3u", FakeBackend(seed=3), 1.0)]
        gate = {"enabled": True, "per_field": True, "stages": [{"part": "karpo", "tau": 0.0}, {"part": "soup", "tau": 0.0}, {"part": "d3u"}]}
        off, _ = core.Ensemble(parts_off)("s", QS)
        on, prov = core.Ensemble(parts_on, gate=gate)("s", QS)
        self.assertEqual(off, on)
        self.assertTrue(prov["gate"]["open"])

    def test_cascade_unsupported_stage_fallthrough(self):
        # >32k request: karpo and soup both refuse at plan time -> falls through to d3u
        k = FakeBackend(seed=1, max_input_tokens=200)
        s = FakeBackend(seed=2, max_input_tokens=200)
        d = FakeBackend(seed=3, max_input_tokens=100_000)
        gate = {"enabled": True, "per_field": True, "stages": [{"part": "karpo", "tau": 0.25}, {"part": "soup", "tau": 0.35}, {"part": "d3u"}]}
        ens = core.Ensemble([part("karpo", k, 1.0), part("soup", s, 1.0), part("d3u", d, 1.0)], gate=gate)
        state = "x" * 4000
        resp, prov = ens(state, QS)
        self.assertEqual(prov["coverage"], "partial")
        self.assertEqual(prov["parts"]["karpo"]["status"], "unsupported")
        self.assertEqual(prov["parts"]["soup"]["status"], "unsupported")
        self.assertEqual(prov["parts"]["d3u"]["status"], "used")
        self.assertEqual(k.runs + s.runs, [])
        alone = solo(FakeBackend(seed=3, max_input_tokens=100_000), QS, state)
        for key, val in alone["a"].items():
            self.assertAlmostEqual(resp["answers"]["a"]["probabilities"][key], val, places=12)
        # All stages refuse -> Unsupported with zero runs
        with self.assertRaises(core.Unsupported):
            ens("x" * 800_000, QS)
        # Stage 0 succeeds, Stage 1 refuses on escalated field (2-stage) -> Stage 0 answer kept, partial coverage
        k2 = FakeBackend(seed=1, max_input_tokens=100_000)
        s2 = FakeBackend(seed=2, max_input_tokens=10)
        ens2 = core.Ensemble([part("karpo", k2, 1.0), part("soup", s2, 1.0)],
                             gate={"enabled": True, "per_field": True, "stages": [{"part": "karpo", "tau": 0.0}, {"part": "soup"}]})
        resp2, prov2 = ens2("x" * 100, QS)
        self.assertEqual(prov2["coverage"], "partial")
        self.assertEqual(prov2["parts"]["soup"]["status"], "unsupported")
        self.assertEqual(prov2["weights_used"], {"karpo": 1.0})
        self.assertEqual(s2.runs, [])


# ------------------------------------------------------------------------------------------------ TTA
class TestTTA(unittest.TestCase):
    def test_reverse_round_trip(self):
        qs = {"a": choice("w", "x", "y", "z"), "b": NOUL, "c": SCORE}
        rev = core.reverse_choices(qs)
        self.assertEqual(list(rev["a"]["criteria"]), ["z", "y", "x", "w"])
        self.assertEqual(rev["a"]["criteria"]["x"], "option x")
        self.assertIs(rev["b"], qs["b"])
        self.assertIs(rev["c"], qs["c"])
        self.assertEqual(core.reverse_choices(rev), qs)
        self.assertEqual(list(qs["a"]["criteria"]), ["w", "x", "y", "z"])     # input not mutated

    def test_mapping_back_by_key(self):
        # position-free backend: both reads give the same per-key distribution, so TTA == one read exactly
        for rl in (False, True):
            one = solo(FakeBackend(seed=3, request_level=rl), QS)
            two = solo(FakeBackend(seed=3, request_level=rl), QS, tta=True)
            for qid in QS:
                for k in one[qid]:
                    self.assertAlmostEqual(one[qid][k], two[qid][k], places=12)

    def test_position_bias_is_averaged(self):
        q = {"a": choice("p", "q")}
        be = FakeBackend(seed=0, bias=2.0)
        first = solo(be, q)["a"]
        rev = solo(FakeBackend(seed=0, bias=2.0), core.reverse_choices(q))["a"]
        tta = solo(FakeBackend(seed=0, bias=2.0), q, tta=True)["a"]
        for k in ("p", "q"):
            self.assertAlmostEqual(tta[k], (first[k] + rev[k]) / 2, places=12)
        self.assertNotAlmostEqual(first["p"], rev["p"])

    def test_tta_runs_two_reads_and_logs(self):
        be = FakeBackend(seed=1)
        ens = core.Ensemble([core.Part("karpo", be, 0.5, tta=True), part("d3u", FakeBackend(seed=2))])
        _, prov = ens("s", QS)
        self.assertEqual(prov["parts"]["karpo"]["reads"], 2)
        self.assertEqual(prov["parts"]["d3u"]["reads"], 1)
        self.assertEqual(len(be.runs), 2 * len(QS))   # per-question path, two variants

    def test_no_second_read_without_choices(self):
        be = FakeBackend(seed=1)
        solo(be, {"b": NOUL}, tta=True)
        self.assertEqual(len(be.runs), 1)


# ------------------------------------------------------------------------------------------------ driving a backend
class TestDriving(unittest.TestCase):
    def test_pack_like_serve_scheduler(self):
        be = FakeBackend(max_batch_tokens=0)
        items = [Enc(None, 10, 2) for _ in range(3)]
        self.assertEqual(core.pack(be, items), [[0], [1], [2]])
        be = FakeBackend(max_batch_tokens=25)
        self.assertEqual(core.pack(be, items), [[0, 1], [2]])
        be = FakeBackend(max_batch_tokens=1000, max_batch_items=1)
        self.assertEqual(core.pack(be, items), [[0], [1], [2]])
        be = FakeBackend(max_batch_tokens=5)
        self.assertEqual(core.pack(be, items), [[0], [1], [2]])      # an item longer than the budget still runs alone

    def test_pack_request_mode(self):
        items = [Enc(None, 10_000, 2) for _ in range(5)]
        self.assertEqual(core.pack_request(FakeBackend(max_batch_tokens=16384), items), [[0, 1, 2, 3, 4]])
        self.assertEqual(core.pack_request(FakeBackend(max_batch_tokens=16384, max_batch_items=2), items), [[0, 1], [2, 3], [4]])
        be = FakeBackend(max_batch_tokens=10)
        p = core.Part("d3u", be, 1.0, pack="request")
        out = core.execute_part(p, core.plan_part(p, "s", QS), QS)
        self.assertEqual(be.runs, [3])
        ref = solo(FakeBackend(max_batch_tokens=10), QS)
        self.assertEqual(out, ref)                       # packing changes the calls, not the per-item answers
        cfg = base_config()
        cfg["parts"][1]["pack"] = "bogus"
        with self.assertRaises(core.ConfigError):
            core.validate_config(cfg)

    def test_request_level_hook_used(self):
        be = FakeBackend(request_level=True)
        out = solo(be, QS)
        self.assertEqual(be.runs, [1])
        self.assertEqual(set(out), set(QS))

    def test_bad_part_outputs_raise(self):
        class Short(FakeBackend):
            def run(self, batch):
                return [[1.0] for _ in batch]
        with self.assertRaises(RuntimeError):
            solo(Short(), {"a": choice("x", "y")})

        class Unnorm(FakeBackend):
            def run(self, batch):
                return [[0.3, 0.3] for _ in batch]
        with self.assertRaises(RuntimeError):
            solo(Unnorm(), {"a": choice("x", "y")})

        class WrongKeys(FakeBackend):
            def options(self, q):
                return ["A", "B"] if q["type"] == "choice" else _keys(q)
        with self.assertRaises(RuntimeError):
            solo(WrongKeys(), {"a": choice("x", "y")})

    def test_answer_shapes(self):
        resp, _ = core.Ensemble([part("A", FakeBackend(seed=1)), part("B", FakeBackend(seed=2))])("s", QS)
        a, b, c = (resp["answers"][k] for k in "abc")
        self.assertEqual(a["choice"], max(sorted(a["probabilities"]), key=a["probabilities"].get))
        self.assertAlmostEqual(sum(a["probabilities"].values()), 1.0, places=12)
        self.assertEqual(set(b), {"type", "noul"})
        self.assertAlmostEqual(c["score"], sum(int(k) * v for k, v in c["probabilities"].items()), places=12)
        self.assertEqual(resp["model"], "reax14")

    def test_parallel_hook_same_result(self):
        seq = core.Ensemble([part("A", FakeBackend(seed=1)), part("B", FakeBackend(seed=2))])("s", QS)[0]
        par = core.Ensemble([part("A", FakeBackend(seed=1)), part("B", FakeBackend(seed=2))],
                            parallel=lambda calls: [c() for c in reversed(calls)][::-1])("s", QS)[0]
        self.assertEqual(seq, par)


# ------------------------------------------------------------------------------------------------ config / registry / precision
class FakeSpec:
    def __init__(self, id, revision, production_opts=None):
        self.id, self.revision, self.hf_repo, self.production_opts = id, revision, "org/" + id, production_opts or {}


class FakeRegistry:
    def __init__(self):
        self.built = []
        self.specs = {"karpo-decision-31b": FakeSpec("karpo-decision-31b", "b8e6fd7463cea8662c556d6257955d7ef9c10d19"),
                      "d3-ultra": FakeSpec("d3-ultra", "37fee01926f3de396620e794201b074fb427ac2d",
                                           {"linear": "bf16", "budget": 16384, "max_input_tokens": 131072, "warm_steps": 200})}

    def get(self, mid):
        return self.specs[mid]

    def build(self, mid, d, **opts):
        self.built.append((mid, d, opts))
        return FakeBackend(seed=len(self.built))


class TestConfigAndParts(unittest.TestCase):
    def test_shipped_configs_validate_and_pin_registry_revisions(self):
        from engine import registry
        for name in (
            "reax14.json",
            "reax14-knowline.json",
            "reax14-copernicus.json",
            "reax14-release.json",
            "reax15-perfield2-nv4-fp8.json",
            "reax15-perfield2-dual-nv4.json",
            "reax15-perfield3-nv4-fp8-d3u.json",
            "reax15-perfield2-crossarch-nv4-d3u.json",
            "reax15-pf3-30-55-calnv4.json",
            "reax15-pf3-25-35-calnv4.json",
            "reax15-pf2-s40-calnv4.json",
            "reax15-pf2-s40-nv4mlp.json",
        ):
            cfg = core.validate_config(json.loads((R14 / name).read_text()))
            for p in cfg["parts"]:
                spec = registry.get(p["model"])
                self.assertEqual(p["revision"], spec.revision, (name, p["name"]))
                self.assertEqual(spec.factory is not None, True)
                prec.build_options(spec.id, p["precision"], p.get("opts", {}))   # every shipped precision has a mapping

    def test_build_parts_uses_registry_unchanged_in_order(self):
        import tempfile
        reg = FakeRegistry()
        with tempfile.TemporaryDirectory() as d:
            for sub in ("part-karpo", "part-d3u"):
                Path(d, sub).mkdir()
            logs, swaps = [], []
            orig = parts_mod.P.after_load
            parts_mod.P.after_load = lambda mid, precision, be: swaps.append((mid, precision)) or {}
            try:
                ps = parts_mod.build_parts(base_config(), d, registry=reg, log=logs.append)
            finally:
                parts_mod.P.after_load = orig
        self.assertEqual(swaps, [("karpo-decision-31b", "fp8"), ("d3-ultra", "fp8")])
        self.assertEqual([b[0] for b in reg.built], ["karpo-decision-31b", "d3-ultra"])
        self.assertEqual(reg.built[0][2], {"dtype": "bf16"})          # karpo fp8 = bf16 load + after-load swap (GPU only)
        self.assertEqual(reg.built[1][2], {"linear": "fp8", "budget": 16384, "max_input_tokens": 131072, "warm_steps": 200,
                                           "shared_state": True, "shared_group": True, "shared_until": 64, "shared_mixq": False})
        self.assertEqual([p.pack for p in ps], ["serve", "request"])
        self.assertEqual([p.weight for p in ps], [0.5, 0.5])
        self.assertEqual(ps[1].info["weights_revision"], "3ac9ff15579ca9193a0d44f4fa9056f2ea62731d")
        self.assertEqual(len(logs), 2)

    def test_revision_mismatch_refused(self):
        import tempfile
        cfg = base_config()
        cfg["parts"][0]["revision"] = "0" * 40
        with tempfile.TemporaryDirectory() as d:
            for sub in ("part-karpo", "part-d3u"):
                Path(d, sub).mkdir()
            with self.assertRaises(ValueError):
                parts_mod.build_parts(cfg, d, registry=FakeRegistry(), log=lambda r: None)
        cfg = base_config()
        cfg["parts"][0]["precision"] = "bf16"
        del cfg["parts"][1]["weights_revision_note"]
        with tempfile.TemporaryDirectory() as d:
            for sub in ("part-karpo", "part-d3u"):
                Path(d, sub).mkdir()
            with self.assertRaises(ValueError):
                parts_mod.build_parts(cfg, d, registry=FakeRegistry(), log=lambda r: None)

    def test_opt_in_precisions_and_gated_models(self):
        for p in ("fp8_mlp", "nvfp4"):
            cfg = base_config()
            cfg["parts"][0]["precision"] = p
            with self.assertRaises(core.ConfigError):
                core.validate_config(cfg)
            cfg["allow_unverified_precision"] = True
            core.validate_config(cfg)
        cfg = base_config()
        cfg["parts"][1]["model"] = "bison-1"
        with self.assertRaises(core.ConfigError):
            core.validate_config(cfg)
        cfg["parts"][1]["model"] = "plumb-4b"
        with self.assertRaises(core.ConfigError):
            core.validate_config(cfg)

    def test_precision_mapping(self):
        self.assertEqual(prec.build_options("karpo-decision-31b", "fp8", {}), {"dtype": "bf16"})
        self.assertEqual(prec.build_options("d3-ultra", "bf16", {"linear": "fp8"}), {"linear": "bf16"})
        self.assertEqual(prec.build_options("d3-ultra", "fp8", {}), {"linear": "fp8"})
        self.assertEqual(prec.build_options("knowline-31b-gen2", "fp8", {"extra_args": ["--x"]}),
                         {"extra_args": ["--x", "--quantization", "fp8"]})
        with self.assertRaises(ValueError):                # karpo nvfp4 only via the packed streamed NVFP4 checkpoint path
            prec.build_options("karpo-decision-31b", "nvfp4", {})
        self.assertEqual(prec.build_options("karpo-decision-31b", "nvfp4", {"kernel": "packed", "stream_precision": "nvfp4",
                                                                             "nvfp4_dir": "x"})["dtype"], "bf16")
        with self.assertRaises(NotImplementedError):
            prec.build_options("d3-ultra", "fp8_mlp", {})
        with self.assertRaises(ValueError):
            prec.build_options("d3-ultra", "nvfp4", {})
        self.assertEqual(prec.after_load("d3-ultra", "fp8", object()), {})


# ------------------------------------------------------------------------------------------------ latency gate harness
class SlowEngine:
    """Fake backend for the latency harness: each request 'takes' a fixed number of ms on a fake clock."""

    def __init__(self, ms_by_id):
        self.ms, self.now = ms_by_id, 0.0

    def clock(self):
        return self.now / 1000.0

    def __call__(self, state, questions):
        self.now += abs(self.ms[state])
        if self.ms[state] < 0:
            raise KitUnsupported("too long")
        return {"answers": {}}, {}


class TestLatency(unittest.TestCase):
    def test_stats_and_gate(self):
        ms = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        s = lat.stats(ms)
        self.assertEqual(s["median_ms"], 550)
        self.assertEqual(s["mean_ms"], 550)
        self.assertAlmostEqual(s["p80_ms"], 820)
        self.assertEqual(s["p80_nearest_rank_ms"], 800)
        g = lat.gate(s)
        self.assertTrue(g["hf_rule_pass"] and g["budget_mean_pass"] and g["pass"])
        g = lat.gate(lat.stats([900, 900, 950, 1200, 1300]))
        self.assertFalse(g["hf_rule_pass"])
        g = lat.gate(lat.stats([850] * 10))
        self.assertTrue(g["hf_rule_pass"])
        self.assertFalse(g["budget_mean_pass"])
        self.assertFalse(g["pass"])

    def test_measure_with_fake_backend(self):
        rows = [{"id": f"r{i}", "state": f"s{i}", "questions": {}} for i in range(5)]
        eng = SlowEngine({"s0": 250, "s1": 420, "s2": 300, "s3": 900, "s4": -1})
        res = lat.measure(eng, rows, clock=eng.clock)
        self.assertEqual([round(ms) for _, ms, _ in res], [250, 420, 300, 900, 1])
        self.assertEqual(res[4][2], "unsupported:Unsupported")
        rep = lat.report(res)
        self.assertEqual(rep["n_ok"], 4)
        self.assertEqual(rep["n_unsupported"], 1)
        self.assertAlmostEqual(rep["stats"]["mean_ms"], 467.5)
        self.assertTrue(rep["gate"]["pass"])

    def test_measure_real_ensemble_with_fake_parts(self):
        ens = core.Ensemble([part("karpo", FakeBackend(seed=1)), part("d3u", FakeBackend(seed=2))])
        eng = Reax14Engine(config=str(R14 / "reax14.json"), ensemble=ens)
        rows = [{"id": str(i), "state": "s" * i, "questions": QS} for i in range(1, 30)]
        rep = lat.report(lat.measure(eng, rows))
        self.assertEqual(rep["n_ok"], 29)
        self.assertTrue(rep["gate"]["pass"])

    def test_proportional_sample_fixed(self):
        rows = [{"id": f"{t}{i}", "_evaluation": {"track": t}} for t, n in (("A", 600), ("B", 300), ("C", 100)) for i in range(n)]
        s1 = lat.proportional_sample(rows, 50, seed=7)
        s2 = lat.proportional_sample(rows, 50, seed=7)
        self.assertEqual([r["id"] for r in s1], [r["id"] for r in s2])
        counts = {t: sum(r["_evaluation"]["track"] == t for r in s1) for t in "ABC"}
        self.assertEqual(counts, {"A": 30, "B": 15, "C": 5})

    def test_percentile_matches_numpy_definition(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy absent")
        xs = [3.1, 9.0, 1.0, 4.4, 7.7, 2.2, 8.8]
        for q in (50, 80, 95):
            self.assertAlmostEqual(lat.percentile(xs, q), float(np.percentile(xs, q)))


# ------------------------------------------------------------------------------------------------ HTTP
class TestServe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util   # by path: other suites import engine/serve.py as top-level "serve"
        spec = importlib.util.spec_from_file_location("reax14_serve", R14 / "serve.py")
        reax14_serve = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reax14_serve)
        ens = core.Ensemble([part("karpo", FakeBackend(seed=1, max_input_tokens=200)), part("d3u", FakeBackend(seed=2, max_input_tokens=100_000))])
        cls.engine = Reax14Engine(config=str(R14 / "reax14.json"), ensemble=ens)
        cls.server = reax14_serve.build_server(cls.engine, "127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def post(self, body):
        req = Request(f"http://127.0.0.1:{self.port}/v1/systemone", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health(self):
        with urlopen(f"http://127.0.0.1:{self.port}/healthz", timeout=5) as r:
            self.assertEqual(json.loads(r.read())["model"], "reax14")

    def test_post_with_provenance(self):
        code, body = self.post({"state": "short", "questions": QS})
        self.assertEqual(code, 200)
        self.assertEqual(body["model"], "reax14")
        self.assertEqual(body["provenance"]["coverage"], "all")
        self.assertEqual(set(body["answers"]["b"]["probabilities"]), {"false", "true"})
        code, body = self.post({"state": "x" * 4000, "questions": QS})
        self.assertEqual(code, 200)
        self.assertEqual(body["provenance"]["coverage"], "partial")
        self.assertEqual(body["provenance"]["parts"]["karpo"]["status"], "unsupported")
        self.assertEqual(body["provenance"]["weights_used"], {"d3u": 1.0})

    def test_unsupported_is_422(self):
        code, body = self.post({"state": "x" * 800_000, "questions": QS})
        self.assertEqual(code, 422)
        self.assertEqual(body["error"]["code"], "unsupported")

    def test_wrong_model_name(self):
        code, _ = self.post({"model": "reax13", "state": "s", "questions": QS})
        self.assertEqual(code, 422)

    def test_public_provenance_per_field_exposes_only_metadata(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("reax14_serve_pf", R14 / "serve.py")
        reax14_serve = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reax14_serve)
        gate = {"enabled": True, "per_field": True, "stages": [{"part": "karpo", "tau": 0.5}, {"part": "d3u"}]}
        ens = core.Ensemble([part("karpo", FakeBackend(seed=1)), part("d3u", FakeBackend(seed=2))], gate=gate)
        _, prov = ens("s", QS)
        pub = reax14_serve.public_provenance(prov)
        self.assertIn("gate", pub)
        self.assertIn("field_parts", pub)
        self.assertNotIn("part_probabilities", pub)
        self.assertEqual(pub["parts"]["karpo"]["fields"], len(QS))


class TestPretagHardening(unittest.TestCase):
    def test_reax15_rc_configs_invariants_and_sha256sums(self):
        import hashlib
        for name in (
            "reax15-pf3-30-55-calnv4.json",
            "reax15-pf3-25-35-calnv4.json",
            "reax15-pf2-s40-calnv4.json",
            "reax15-pf2-s40-nv4mlp.json",
        ):
            cfg = core.validate_config(json.loads((R14 / name).read_text()))
            self.assertTrue(cfg["allow_unverified_precision"])
            self.assertTrue(cfg["gate"]["enabled"] and cfg["gate"]["per_field"])
            self.assertTrue(cfg["gate"]["preserve_header"] and cfg["gate"]["share_plan"])
            for p in cfg["parts"]:
                if p["model"] == "d3-ultra":
                    self.assertEqual(p["max_pack_tokens"], 24576)
                    self.assertEqual(p["max_item_tokens"], 131072)
                elif p["model"] == "karpo-decision-31b":
                    self.assertFalse(p["opts"].get("nvfp4_gelu_fused", False))
                    self.assertEqual(p["opts"].get("embed_host_group"), "karpo-group")
                    self.assertEqual(p["opts"].get("graph_pool"), "karpo-group")
                    self.assertEqual(p["opts"].get("graphs_max_tokens"), 2048)
        # Frozen REAX 1.4 release config untouched
        rel_sha = hashlib.sha256((R14 / "reax14-release.json").read_bytes()).hexdigest()
        self.assertEqual(rel_sha, "6cc90fa166a647ed61805269c258bec3a91891a88945bef19c9e3ba6f70d2bf9")
        # Every entry in reax14/SHA256SUMS matches disk
        lines = [l.strip() for l in (R14 / "SHA256SUMS").read_text().splitlines() if l.strip()]
        self.assertGreaterEqual(len(lines), 30)
        for line in lines:
            digest, fname = line.split("  ", 1)
            self.assertEqual(hashlib.sha256((R14 / fname).read_bytes()).hexdigest(), digest, fname)

    def test_e3_nvfp4_linear_rejects_invalid_global_scales(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch absent")
        from unittest.mock import patch
        stub = {} if "triton" in sys.modules else {"engine.fp4_triton": types.ModuleType("engine.fp4_triton")}
        with patch.dict(sys.modules, stub):
            from engine.nv4_ct import Nvfp4Linear
            packed = torch.zeros((16, 16), dtype=torch.uint8)
            scale = torch.ones((16, 2), dtype=torch.uint8)
            ok_s = torch.tensor(1.0, dtype=torch.float32)
            mod = Nvfp4Linear(packed, scale, ok_s, ok_s, "cpu")
            self.assertTrue(bool(torch.isfinite(mod.wg0) and torch.isfinite(mod.xg0)))
            bad_values = [0.0, -1.0, float("nan"), float("inf"), float("-inf"), 1e-45]
            for bad in bad_values:
                bv = torch.tensor(bad, dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, "invalid input global scale"):
                    Nvfp4Linear(packed, scale, ok_s, bv, "cpu")
                with self.assertRaisesRegex(ValueError, "invalid weight global scale"):
                    Nvfp4Linear(packed, scale, bv, ok_s, "cpu")

    def test_e1_host_embed_pool_weak_references(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch absent")
        import gc
        import weakref
        from unittest.mock import patch
        from engine import host_embed
        from engine.backends import karpo_packed as kp

        class FakeHostTable:
            def __init__(self, weight, device):
                self.table = weight.detach().clone()

            def probe(self):
                return {"path": "fake"}

            def lookup(self, ids):
                return self.table[ids]

        self.assertIsInstance(kp._HOST_EMBED_POOLS, weakref.WeakValueDictionary)
        with patch.object(host_embed, "HostTable", FakeHostTable), \
             patch.object(torch.cuda, "memory_allocated", return_value=0), \
             patch.object(torch.cuda, "empty_cache", return_value=None), \
             patch.object(kp, "_HOST_EMBED_POOLS", weakref.WeakValueDictionary()):
            def make_be(group, val):
                be = kp.KarpoPackedBackend.__new__(kp.KarpoPackedBackend)
                be._torch, be.device, be.embed_host_group = torch, "cpu", group
                w = torch.full((8, 4), val, dtype=torch.bfloat16)
                be.model = types.SimpleNamespace(embed_tokens=types.SimpleNamespace(weight=w))
                be.packed = types.SimpleNamespace(embed=lambda idx, t=w: t[idx][None])
                rec = be._move_embed_to_host()
                return be, rec

            b1, r1 = make_be("grp", 1.0)
            b2, r2 = make_be("grp", 1.0)
            self.assertFalse(r1["embed_host_shared"])
            self.assertTrue(r2["embed_host_shared"])
            self.assertIs(b1._host_w, b2._host_w)
            tref = weakref.ref(b1._host_w)
            del b1, b2
            gc.collect()
            self.assertIsNone(tref())

    def test_e2_engine_close_detaches_ensemble_and_shuts_down_pools(self):
        import gc
        import weakref
        from concurrent.futures import ThreadPoolExecutor

        closed = []

        class CloseBackend(FakeBackend):
            def __init__(self, name, fail=False):
                super().__init__(seed=1)
                self._name, self._fail = name, fail

            def close(self):
                closed.append(self._name)
                if self._fail:
                    raise RuntimeError("boom")

        b1, b2 = CloseBackend("a", fail=True), CloseBackend("b")
        par_pool = ThreadPoolExecutor(max_workers=1)
        par_fn = parts_mod.thread_parallel(par_pool)
        par_fn._pool = par_pool
        ens = core.Ensemble([part("a", b1), part("b", b2)], parallel=par_fn)
        ens.plan_threads = True
        eng = Reax14Engine(config=str(R14 / "reax14.json"), ensemble=ens)
        eng("s", QS)
        plan_threads = list(ens._pool._threads)
        r_b1, r_b2 = weakref.ref(b1), weakref.ref(b2)
        del b1, b2, ens, par_pool, par_fn
        with self.assertRaisesRegex(RuntimeError, "boom"):
            eng.close()
        self.assertEqual(set(closed), {"a", "b"})
        self.assertIsNone(eng.ensemble)
        self.assertEqual(eng.runtime(), {"parts": [], "closed": True})
        with self.assertRaisesRegex(RuntimeError, "engine closed"):
            eng("s", QS)
        gc.collect()
        self.assertFalse(any(t.is_alive() for t in plan_threads))
        self.assertIsNone(r_b1())
        self.assertIsNone(r_b2())
        eng.close()  # idempotent

    def test_s1_http_server_drains_inflight_request_on_shutdown(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("reax14_serve_s1", R14 / "serve.py")
        reax14_serve = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reax14_serve)
        self.assertFalse(reax14_serve.ReaxHTTPServer.daemon_threads)
        self.assertEqual(reax14_serve.ReaxHandler.timeout, 30)

        started, release, finished = threading.Event(), threading.Event(), threading.Event()

        class SlowEngine:
            def __call__(self, state, questions):
                started.set()
                release.wait(5)
                try:
                    return {"model": "reax14", "answers": {"q": {"type": "noul", "noul": 0.7}}}, {"coverage": "all", "parts": {}, "weights_used": {}}
                finally:
                    finished.set()

        srv = reax14_serve.build_server(SlowEngine(), "127.0.0.1", 0)
        port = srv.server_address[1]
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        replies = []

        def do_req():
            req = Request(
                f"http://127.0.0.1:{port}/v1/systemone",
                data=json.dumps({"state": "s", "questions": {"q": {"type": "noul", "instructions": "ok?"}}}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=10) as r:
                replies.append(r.status)

        t_cli = threading.Thread(target=do_req)
        t_cli.start()
        self.assertTrue(started.wait(3))
        timer = threading.Timer(0.25, release.set)
        timer.start()
        try:
            srv.shutdown()
            srv.server_close()
            drained = finished.is_set()
        finally:
            release.set()
            timer.cancel()
            t_cli.join(timeout=5)
            t_srv.join(timeout=5)
        self.assertTrue(drained)
        self.assertEqual(replies, [200])

    def test_cie_lazy_load_restored_after_build_parts(self):
        import os
        import tempfile
        from unittest.mock import patch

        seen_during_build = []

        class RecordingRegistry(FakeRegistry):
            def build(self, mid, d, **opts):
                seen_during_build.append((mid, os.environ.get("CIE_LAZY_LOAD")))
                return super().build(mid, d, **opts)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CIE_LAZY_LOAD", None)
            with tempfile.TemporaryDirectory() as d:
                for sub in ("part-karpo", "part-d3u"):
                    Path(d, sub).mkdir()
                orig = parts_mod.P.after_load
                parts_mod.P.after_load = lambda mid, precision, be: {}
                try:
                    ps = parts_mod.build_parts(base_config(), d, registry=RecordingRegistry(), log=lambda r: None)
                finally:
                    parts_mod.P.after_load = orig
            self.assertEqual(seen_during_build, [("karpo-decision-31b", None), ("d3-ultra", "1")])
            self.assertEqual(ps[1].info["cie_lazy_load"], "1")
            self.assertNotIn("CIE_LAZY_LOAD", os.environ)


if __name__ == "__main__":
    unittest.main()
