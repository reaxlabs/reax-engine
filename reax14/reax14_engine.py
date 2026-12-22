# SPDX-License-Identifier: MIT
"""Decision Index kit adapter for reax14: `python -m decision_index run --engine reax14_engine:Reax14Engine
--option config=/engine/reax14.json [--option model=/model] [--option warmup_rows=...]`.

All parts are loaded in this one process on GPU0 (registry backends; a vLLM-backed part runs its own vLLM server process,
as its registry backend does). Weights, gate and TTA come only from the config file; kit --option can only point at the
config, the model root and warm-up rows."""
from __future__ import annotations

from contextlib import ExitStack
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_index.engines import Engine, Unsupported  # noqa: E402

import reax14_core as core  # noqa: E402

PROXY_MODEL = "jev-1.13.0"
KIT_OPTIONS = ("config", "model", "warmup_rows")
KIT_REVISION = "25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"


def proxy_tokens(state, questions):
    """reax13's size proxy: characters of the compact request JSON // 4 (no tokenizer, no clock)."""
    return max(1, len(json.dumps({"model": PROXY_MODEL, "state": state, "questions": questions},
                                 ensure_ascii=False, separators=(",", ":"))) // 4)


def check_request(questions, max_proxy, state=None):
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 64:
        raise Unsupported("supports 1..64 questions per request")
    for q in questions.values():
        if not isinstance(q, dict) or q.get("type") not in core.QUESTION_TYPES:
            raise Unsupported("unsupported question type " + str(q.get("type") if isinstance(q, dict) else q))
        if q["type"] == "choice" and not 2 <= len(q.get("criteria") or {}) <= 255:
            raise Unsupported("options per choice must be 2..255")
    if state is not None:
        size = proxy_tokens(state, questions)
        if size > max_proxy:
            raise Unsupported("request of %d proxy tokens exceeds the declared maximum of %d proxy tokens; input is never truncated"
                              % (size, max_proxy))


def _cuda():
    """torch.cuda when torch is already loaded by a GPU part (never imports torch itself), else None."""
    torch = sys.modules.get("torch")
    try:
        return torch.cuda if torch is not None and torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


class Reax14Engine(Engine):
    name = "reax14"
    latency = ("Synchronous in-process request wall time: every part's native prompt rendering and tokenization, each part's "
               "registry forward(s) on GPU0, CUDA synchronization inside each part, and the config-weighted probability mix; "
               "excludes loading and warmup. One external request at a time.")

    def __init__(self, config=None, model=None, ensemble=None, **options):
        super().__init__(**options)
        bad = set(options) - set(KIT_OPTIONS)
        if bad:
            raise ValueError("reax14 takes weights, gate and TTA only from the config file; unknown option(s): " + ", ".join(sorted(bad)))
        self.config_path = Path(config or ROOT / "reax14.json")
        self.config = core.validate_config(json.loads(self.config_path.read_text()))
        self.max_input_proxy_tokens = int(self.config.get("max_input_proxy_tokens", 160000))
        self.warmup_rows = options.get("warmup_rows")
        self.lock = threading.Lock()
        model_root = model or self.config.get("model_root", "/model")
        if ensemble is None:
            from reax14_parts import build_ensemble
            ensemble = build_ensemble(self.config, model_root)
        self.ensemble = ensemble
        self.provenance = {"mode": "reax14", "config_file": str(self.config_path), "config": self.config,
                           "parts": {p.name: p.info for p in ensemble.parts},
                           "mix": ("softmax over options of sum_i w_i * ln(max(1e-6, p_i(option))) / sum_i w_i over the parts used, w from config only"
                                   if self.config.get("fusion", "linear") == "log_odds" else
                                   "sum_i w_i * p_i(option) / sum_i w_i over the parts used, w from config only; normalize roundoff"),
                           "coverage": "a part refusing a request (ValueError at encode: too long / unsupported) leaves the others "
                                       "to answer alone; refused only if no part supports it; never truncated",
                           "kit_revision": KIT_REVISION}

    def __call__(self, state, questions):
        check_request(questions, self.max_input_proxy_tokens, state)
        with self.lock:
            if self.ensemble is None:
                raise RuntimeError("engine closed")
            cuda = _cuda()
            if cuda:
                cuda.reset_peak_memory_stats()
            try:
                response, prov = self.ensemble(state, questions)
            except core.Unsupported as exc:
                raise Unsupported(str(exc)) from None
            if cuda:
                prov["peak_allocated_bytes"] = cuda.max_memory_allocated()
                prov["peak_reserved_bytes"] = cuda.max_memory_reserved()
        return response, prov

    def warmup(self):
        super().warmup()
        if self.warmup_rows:
            rows = [json.loads(line) for line in Path(self.warmup_rows).read_text().splitlines() if line.strip()]
            fits = [r for r in rows if proxy_tokens(r["state"], r["questions"]) <= self.max_input_proxy_tokens]
            for row in sorted(fits, key=lambda r: len(json.dumps(r)), reverse=True)[:3] + fits[:10]:
                try:
                    self(row["state"], row["questions"])
                except Unsupported:
                    pass

    def runtime(self):
        ens = self.ensemble
        if ens is None:
            return {"parts": [], "closed": True}
        out = {"parts": [p.name for p in ens.parts]}
        try:
            import torch
            if torch.cuda.is_available():
                out.update(gpu=torch.cuda.get_device_name(0), allocated=torch.cuda.memory_allocated(),
                           reserved=torch.cuda.memory_reserved(), peak_load_bytes=torch.cuda.max_memory_allocated())
        except ImportError:
            pass
        return out

    def close(self):
        with self.lock, ExitStack() as cleanup:
            ens, self.ensemble = self.ensemble, None
            if ens is None:
                return
            for part in ens.parts:
                closer = getattr(part.backend, "close", None)
                if callable(closer):
                    cleanup.callback(closer)
            plan_pool = getattr(ens, "_pool", None)
            if plan_pool is not None:
                cleanup.callback(plan_pool.shutdown, wait=True, cancel_futures=True)
            par_pool = getattr(getattr(ens, "parallel", None), "_pool", None)
            if par_pool is not None:
                cleanup.callback(par_pool.shutdown, wait=True, cancel_futures=True)
