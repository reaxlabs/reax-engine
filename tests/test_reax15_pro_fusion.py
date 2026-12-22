# SPDX-License-Identifier: MIT
"""CPU tests for the REAX 1.5 Pro configs and the optional log-odds fusion (no GPU, no weights)."""
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "reax14"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import reax14_core as core  # noqa: E402

Q = {"type": "choice", "instructions": "x", "criteria": {"a": "", "b": "", "c": ""}}
D = {"p": {"a": .7, "b": .2, "c": .1}, "q": {"a": .1, "b": .6, "c": .3}, "r": {"a": .5, "b": .5, "c": 0.0}}
W = {"p": 1.0, "q": 1.0, "r": 1.0}


class Fusion(unittest.TestCase):
    def test_matches_geometric_mean_with_floor(self):
        got = core.mix_dist(Q, D, W, "log_odds")
        raw = {k: math.prod(max(1e-6, D[n][k]) for n in D) ** (1 / 3) for k in "abc"}
        for k in "abc":
            self.assertAlmostEqual(got[k], raw[k] / sum(raw.values()), places=12)

    def test_noul_is_mean_log_odds(self):
        q = {"type": "noul", "instructions": "x"}
        d = {"p": {"false": .2, "true": .8}, "q": {"false": .6, "true": .4}}
        got = core.mix_dist(q, d, W, "log_odds")
        lo = (math.log(.8 / .2) + math.log(.4 / .6)) / 2
        self.assertAlmostEqual(got["true"], 1 / (1 + math.exp(-lo)), places=12)

    def test_default_is_linear_and_unchanged(self):
        self.assertAlmostEqual(core.mix_dist(Q, D, W)["a"], 1.3 / 3, places=12)

    def test_one_part_passes_through(self):
        self.assertEqual(core.mix_dist(Q, {"p": D["p"]}, W, "log_odds"), core.mix_dist(Q, {"p": D["p"]}, W))

    def test_config(self):
        for name, fusion in (("reax15-pro.json", "linear"), ("reax15-pro-logodds.json", "log_odds")):
            cfg = json.loads((ROOT / "reax14" / name).read_text())
            core.validate_config(cfg)
            self.assertEqual(cfg["fusion"], fusion)
            self.assertFalse(cfg["gate"]["enabled"])
        cfg["fusion"] = "nope"
        with self.assertRaises(core.ConfigError):
            core.validate_config(cfg)


if __name__ == "__main__":
    unittest.main()
