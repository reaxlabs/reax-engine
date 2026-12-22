# SPDX-License-Identifier: MIT
"""reax14 ensemble core: N registry backends ("parts") answer one request; per-option probabilities are mixed with
weights taken ONLY from the config. Torch-free: GPU work happens inside each part's own registry backend.

A part is an unchanged registry backend (engine/backends/base.py): `encode` / optional `encode_request`, `run`,
`options`, `max_batch_tokens`, optional `max_batch_items`. This module drives it the way engine/serve.py does
(request-level plan if the backend has one, else one item per question; items packed into run() calls by
max_batch_tokens / max_batch_items; `combine` maps item results back to the questions), so a part answers exactly as
its own registry engine would.

Coverage rule (per request, logged in provenance): a part whose encode/encode_request raises ValueError (the backend
API's "bad or too long input", e.g. karpo's 32,768-token limit) declares the request unsupported. If at least one other
part supports it, the supporting parts answer alone (their config weights renormalized); if no part supports it the
request is refused (Unsupported). Nothing is truncated. Errors raised by run() are real failures and propagate.

Packed-forward cap (pack=request parts, `max_pack_tokens`): the items of a request are split into consecutive run() calls
so that no call's packed forward (for a state-once backend: each shared state block once + every item's suffix, exactly as
the backend's plan_shared groups them) exceeds the cap. Measured 23 Nov 2026: d3-ultra's FP8 MLP GEMM fails with a CUDA
error (CUBLAS_STATUS_EXECUTION_FAILED / illegal address, poisoning the context) once one forward packs >= ~133k tokens; it
ran fine up to 130k. A request whose total item tokens fit under the cap is packed exactly as before (one call). Nothing is
truncated or dropped: an item that alone exceeds the cap makes the part declare the request unsupported (ValueError at
plan time), and the coverage rule answers with the other parts.

Options (all from config, defaults off):
  gate  request-level or per-field multi-stage cascade with lazy secondary planning (secondary/tertiary parts are
        tokenized only when the gate escalates at least one field to them):
          legacy binary: {"enabled": true, "base": part, "tau": float} (uncertainty "max": 1 - p_1; tau <= 0 always open)
          cascade / per-field: {"enabled": true, "per_field": bool, "uncertainty": "margin"|"max",
                                "stages": [{"part": name, "tau": float}, ..., {"part": name}]}
        With per_field=true only questions whose current mixed distribution has uncertainty > tau are planned and run
        on the next stage; an unsupported stage (ValueError at plan time, e.g. >32k) passes its active questions to the
        next stage without truncating. "margin" uncertainty = 1 - (p_1 - p_2) (for binary/noul equals 1 - |2p - 1|).
  fusion  "linear" (default, arithmetic mean of probabilities) or "log_odds" (weighted mean of log-probabilities, renormalized).
  tta   per part: a second read of the request with every choice question's options in reversed order, mapped back by
        option key and averaged (equal weight) with the first read. noul and score keep their order (their option
        order carries meaning); in multi-question layouts they are read in both requests and averaged too.
"""
from __future__ import annotations

import inspect
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

QUESTION_TYPES = ("choice", "noul", "score")
NOUL_KEYS = ("false", "true")
NORM_TOL = 0.01          # a part's distribution must sum to 1 within this (rounding only); same tolerance as reax13


class Unsupported(ValueError):
    """No part supports the request (refused before any model work)."""


class ConfigError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ question helpers
def canonical_keys(question: dict) -> list:
    kind = question.get("type")
    if kind == "choice":
        return list(question["criteria"])
    if kind == "score":
        return [str(i) for i in range(len(question["criteria"]))]
    if kind == "noul":
        return list(NOUL_KEYS)
    raise ValueError(f"unsupported question type {kind!r}")


def reverse_choices(questions: dict) -> dict:
    """The TTA variant: every choice question's criteria in reversed order (same keys, same texts); others unchanged."""
    out = {}
    for qid, q in questions.items():
        if q.get("type") == "choice" and isinstance(q.get("criteria"), dict) and len(q["criteria"]) > 1:
            q = dict(q, criteria=dict(reversed(list(q["criteria"].items()))))
        out[qid] = q
    return out


def has_reversible(questions: dict) -> bool:
    return any(q.get("type") == "choice" and isinstance(q.get("criteria"), dict) and len(q["criteria"]) > 1
               for q in questions.values())


def check_distribution(part: str, qid: str, keys: list, probs) -> dict:
    """{key: p} from a part's probability list in its own option order; validated, renormalized for rounding only."""
    values = [float(p) for p in probs]
    if len(values) != len(keys):
        raise RuntimeError(f"part {part}: question {qid!r}: {len(values)} probabilities for {len(keys)} options")
    if any(not math.isfinite(v) or v < 0 or v > 1 + 1e-6 for v in values):
        raise RuntimeError(f"part {part}: question {qid!r}: invalid option probability")
    total = math.fsum(values)
    if total <= 0 or abs(total - 1) > NORM_TOL:
        raise RuntimeError(f"part {part}: question {qid!r}: probabilities sum to {total}, not 1")
    return {k: v / total for k, v in zip(keys, values)}


def answer_of(question: dict, dist: dict) -> dict:
    """Decision Index answer shape (as reax13): choice {choice, probabilities}, score {score, probabilities}, noul {noul}."""
    kind = question["type"]
    if kind == "noul":
        return {"type": "noul", "noul": dist["true"]}
    out = {"type": kind, "probabilities": dist}
    if kind == "choice":
        out["choice"] = max(sorted(dist), key=dist.get)
    else:
        out["score"] = math.fsum(int(k) * v for k, v in dist.items())
    return out


# ------------------------------------------------------------------------------------------------ one part
@dataclass
class Part:
    name: str
    backend: Any
    weight: float
    tta: bool = False
    model: str = ""                      # registry id
    precision: str = "bf16"
    info: dict = field(default_factory=dict)
    stream: Callable | None = None       # () -> context manager around this part's GPU work (CUDA stream); None = none
    pack: str = "serve"                  # "serve" = engine/serve.py packing (max_batch_tokens / max_batch_items); "request" = all
    #                                      items of one request in one run() call (max_batch_items still caps it), so a
    #                                      state-once backend (d3 shared_state + shared_group) encodes the shared state once
    max_pack_tokens: int = 0             # pack=request only: cap on one run() call's packed tokens (0 = no cap); see module doc
    max_item_tokens: int = 0             # pack=request only: an item ALONE above max_pack_tokens but <= this runs as its own call
    #                                      instead of making the part refuse the request (0 = refuse, the old behaviour)


@dataclass
class PartPlan:
    variants: list                       # [(questions variant, RequestPlan-like with .items / .combine)]
    n_tokens: int
    groups: list | None = None           # pack=request: per variant, the item-index groups (one run() call each); None = pack()
    oversize: bool = False               # an item alone above max_pack_tokens runs as its own call (max_item_tokens)


class _PerQuestionPlan:
    """serve.py's per-question path for a backend without encode_request: one item per question, request order."""

    def __init__(self, backend, state, questions):
        self.keys = list(questions)
        self.items = [backend.encode(state, questions[k]) for k in self.keys]

    def combine(self, results):
        return dict(zip(self.keys, results))


def _accepts_header_questions(hook) -> bool:
    try:
        return "header_questions" in inspect.signature(hook).parameters
    except (TypeError, ValueError):
        return False


def plan_part(part: Part, state, questions: dict, header_questions: dict | None = None) -> PartPlan:
    """CPU only. Raises ValueError when the part declares the request unsupported (bad or too long input)."""
    be = part.backend
    variants = [(questions, header_questions)]
    if part.tta and has_reversible(questions):
        variants.append((reverse_choices(questions), reverse_choices(header_questions) if header_questions is not None else None))
    plans = []
    hook = getattr(be, "encode_request", None)
    use_hook = callable(hook)
    pass_hdr = use_hook and header_questions is not None and _accepts_header_questions(hook)
    for qs, hdr in variants:
        if use_hook:
            plan = hook(state, qs, header_questions=hdr) if pass_hdr else hook(state, qs)
        else:
            plan = _PerQuestionPlan(be, state, qs)
        if not plan.items:
            raise RuntimeError(f"part {part.name}: encode_request returned no items")
        plans.append((qs, plan))
    groups = None
    if part.pack == "request":   # ValueError (-> unsupported) when one item alone exceeds max_pack_tokens
        groups = [pack_request(be, plan.items, part.max_pack_tokens, part.name, part.max_item_tokens) for _, plan in plans]
    over = bool(part.max_item_tokens) and any(int(e.n_tokens) > part.max_pack_tokens for _, p in plans for e in p.items)
    return PartPlan(plans, sum(int(e.n_tokens) for _, p in plans for e in p.items), groups, over)


def item_costs(backend, items: list):
    """(fixed, costs): packed-forward token cost of a set of items = sum(fixed[g] for every shared group g it touches) +
    sum(costs[i]). For a state-once backend (callable plan_shared and .shared true) this follows plan_shared exactly:
    a group's state block is encoded once, each item adds its suffix; plain items add their full length. Otherwise every
    item costs its own n_tokens. -> (dict item -> (group key or None, own cost), dict group key -> fixed cost)."""
    plan = getattr(backend, "plan_shared", None)
    if not (callable(plan) and getattr(backend, "shared", False)):
        return {i: (None, int(e.n_tokens)) for i, e in enumerate(items)}, {}
    plain, groups = plan(items)
    own, fixed = {i: (None, int(items[i].n_tokens)) for i in plain}, {}
    for g, (prefix, suffixes) in enumerate(groups):
        fixed[g] = len(prefix)
        for suffix, i in suffixes:
            own[i] = (g, len(suffix))
    return own, fixed


def packed_tokens(backend, items: list) -> int:
    """Tokens of the packed forward of one run(items) call (see item_costs)."""
    own, fixed = item_costs(backend, items)
    return sum(c for _, c in own.values()) + sum(fixed[g] for g in {g for g, _ in own.values() if g is not None})


def _release_cached_gpu_memory():
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def pack_request(backend, items: list, max_tokens: int = 0, name: str = "part", max_item_tokens: int = 0) -> list:
    """All items of the request in one run() call, at most max_batch_items per call (when the backend sets a positive int).
    max_tokens > 0: a call whose packed forward would exceed max_tokens is split into consecutive calls under the cap
    (greedy, request order); an item that alone exceeds it raises ValueError (the part does not support the request).
    max_item_tokens > max_tokens: a request with an item that alone (with its shared block) exceeds max_tokens is packed
    under max_item_tokens instead (the whole request: its items share a large state, so one call per item would re-encode
    that state per item); an item above max_item_tokens still makes the part refuse the request."""
    own = getattr(backend, "max_batch_items", None)
    cap = int(own) if isinstance(own, int) and not isinstance(own, bool) and own > 0 else len(items)
    idx = list(range(len(items)))
    chunks = [idx[i:i + cap] for i in range(0, len(idx), cap)]
    if not max_tokens or max_tokens <= 0 or sum(int(e.n_tokens) for e in items) <= max_tokens:
        return chunks                    # fast path: unchanged packing (the packed size never exceeds the plain sum)
    if max_item_tokens and max_item_tokens > max_tokens:
        biggest = 0
        for chunk in chunks:
            cost, fixed = item_costs(backend, [items[i] for i in chunk])
            biggest = max([biggest] + [c + (fixed[g] if g is not None else 0) for g, c in cost.values()])
        if biggest > max_tokens:         # oversized request: the larger cap for all of its calls
            return pack_request(backend, items, max_item_tokens, name)
    out = []
    for chunk in chunks:
        sub = [items[i] for i in chunk]
        cost, fixed = item_costs(backend, sub)
        cur, seen, n = [], set(), 0
        for j in range(len(chunk)):
            g, c = cost[j]
            add = c + (fixed[g] if g is not None and g not in seen else 0)
            alone = c + (fixed[g] if g is not None else 0)
            if alone > max_tokens:
                raise ValueError(f"{name}: one item needs {alone} packed tokens; the per-call cap is "
                                 f"{max(max_tokens, max_item_tokens)} (input is never truncated)")
            if cur and n + add > max_tokens:
                out.append(cur)
                cur, seen, n = [], set(), 0
                add = alone
            cur.append(chunk[j])
            n += add
            if g is not None:
                seen.add(g)
        if cur:
            out.append(cur)
    for grp in out:                      # the backend re-plans each call on its own: check the real packed size
        t = packed_tokens(backend, [items[i] for i in grp])
        if t > max_tokens:
            raise RuntimeError(f"{name}: split call still packs {t} > {max_tokens} tokens")
    return out


def pack(backend, items: list) -> list:
    """Consecutive groups of item indices per run() call, as engine/serve.py's scheduler packs one request's items:
    max_batch_tokens 0 = one item per run(); else items up to that many tokens (the first item always goes); at most
    max_batch_items items (when the backend sets a positive int)."""
    limit = int(getattr(backend, "max_batch_tokens", 0) or 0)
    own = getattr(backend, "max_batch_items", None)
    cap = int(own) if isinstance(own, int) and not isinstance(own, bool) and own > 0 else 256
    if limit == 0:
        return [[i] for i in range(len(items))]
    groups, cur, n = [], [], 0
    for i, e in enumerate(items):
        t = int(e.n_tokens)
        if cur and (n + t > limit or len(cur) >= cap):
            groups.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += t
    if cur:
        groups.append(cur)
    return groups


def execute_part(part: Part, plan: PartPlan, questions: dict) -> dict:
    """GPU work of one part -> {qid: {key: p}} (TTA reads averaged by key)."""
    be = part.backend
    reads = []
    with (part.stream() if part.stream else nullcontext()):
        for v, (qs, rplan) in enumerate(plan.variants):
            results = [None] * len(rplan.items)
            for group in (plan.groups[v] if plan.groups is not None else pack(be, rplan.items)):
                out = be.run([rplan.items[i] for i in group])
                if len(out) != len(group):
                    raise RuntimeError(f"part {part.name}: run() returned {len(out)} results for {len(group)} items")
                for i, r in zip(group, out):
                    results[i] = r
            probs = rplan.combine(results)
            if not isinstance(probs, dict) or set(probs) != set(questions):
                raise RuntimeError(f"part {part.name}: combine must return probabilities for exactly the request's questions")
            read = {}
            for qid, q in qs.items():
                keys = list(be.options(q))
                if set(keys) != set(canonical_keys(q)):
                    raise RuntimeError(f"part {part.name}: question {qid!r}: options {keys[:4]}.. are not the request's options")
                read[qid] = check_distribution(part.name, qid, keys, _as_list(probs[qid]))
            reads.append(read)
    if len(reads) == 1:
        return reads[0]
    return {qid: {k: math.fsum(r[qid][k] for r in reads) / len(reads) for k in reads[0][qid]} for qid in questions}


def _as_list(p):
    return p.tolist() if hasattr(p, "tolist") else list(p)


# ------------------------------------------------------------------------------------------------ mixing
UNCERTAINTY_METRICS = ("max", "margin")
FUSIONS = ("linear", "log_odds")
LOG_FLOOR = 1e-6         # log_odds fusion: probabilities are floored here so one part's hard zero cannot veto an option


def mix_dist(question: dict, dists_for_q: dict, weights: dict, fusion: str = "linear") -> dict:
    """Weighted mean distribution for one question over the parts in dists_for_q (weights renormalized).
    'linear':   arithmetic mean of the probabilities.
    'log_odds': softmax of the mean log-probabilities (for binary/noul: the mean of the parts' log-odds)."""
    keys = canonical_keys(question)
    if len(dists_for_q) == 1:
        only = next(iter(dists_for_q.values()))
        s = math.fsum(only[k] for k in keys)
        return {k: only[k] / s for k in keys}
    total_w = math.fsum(weights[n] for n in dists_for_q)
    if fusion == "log_odds":
        logs = {k: math.fsum(weights[n] * math.log(max(LOG_FLOOR, dists_for_q[n][k])) for n in dists_for_q) / total_w
                for k in keys}
        top = max(logs.values())
        e = {k: math.exp(v - top) for k, v in logs.items()}
        s = math.fsum(e.values())
        return {k: v / s for k, v in e.items()}
    p = {k: math.fsum(weights[n] * dists_for_q[n][k] for n in dists_for_q) / total_w for k in keys}
    s = math.fsum(p.values())
    return {k: v / s for k, v in p.items()}


def mix(questions: dict, dists: dict, weights: dict, fusion: str = "linear") -> dict:
    """Per-option weighted mean of the parts' distributions; weights renormalized over the parts given."""
    return {qid: answer_of(q, mix_dist(q, {n: dists[n][qid] for n in dists}, weights, fusion))
            for qid, q in questions.items()}


def question_uncertainty(dist: dict, metric: str = "max") -> float:
    """Per-question uncertainty in [0, 1].
    'max':    1 - p_1 (legacy request-level gate).
    'margin': 1 - (p_1 - p_2); for binary/noul equals 1 - |2p - 1| (REAX 1.5 cascade)."""
    if metric == "margin":
        ps = sorted(dist.values(), reverse=True)
        return 1.0 - (ps[0] - (ps[1] if len(ps) > 1 else 0.0))
    if metric == "max":
        return 1.0 - max(dist.values())
    raise ConfigError(f"gate.uncertainty must be one of {UNCERTAINTY_METRICS}")


def field_uncertainty(dist_by_qid: dict, metric: str = "max") -> float:
    """Largest per-question uncertainty across a request's questions."""
    return max(question_uncertainty(d, metric) for d in dist_by_qid.values())


def _parse_gate(gate: dict | None, names: list) -> dict:
    """Validate and normalize gate config for both validate_config() and Ensemble.__init__()."""
    g = dict(gate or {})
    if not g.get("enabled"):
        return {"enabled": False}
    name_set = set(names)
    per_field = g.get("per_field", False)
    if not isinstance(per_field, bool):
        raise ConfigError("gate.per_field must be a boolean")
    preserve_header = g.get("preserve_header", per_field)
    if not isinstance(preserve_header, bool):
        raise ConfigError("gate.preserve_header must be a boolean")
    share_plan = g.get("share_plan", True)
    if not isinstance(share_plan, bool):
        raise ConfigError("gate.share_plan must be a boolean")
    has_stages = "stages" in g and g["stages"] is not None
    default_metric = "margin" if (per_field or has_stages) else "max"
    metric = g.get("uncertainty", default_metric)
    if metric not in UNCERTAINTY_METRICS:
        raise ConfigError(f"gate.uncertainty must be one of {UNCERTAINTY_METRICS}")
    if has_stages:
        raw = g["stages"]
        if not isinstance(raw, list) or len(raw) < 2:
            raise ConfigError("gate.stages must be a list of at least 2 stages")
        seen = set()
        stages = []
        for i, st in enumerate(raw):
            if not isinstance(st, dict):
                raise ConfigError(f"gate.stages[{i}] must be an object")
            pname = st.get("part")
            if pname not in name_set:
                raise ConfigError(f"gate.stages[{i}].part must name a configured part")
            if pname in seen:
                raise ConfigError(f"gate.stages[{i}].part {pname!r} is repeated")
            seen.add(pname)
            tau = st.get("tau")
            if i == len(raw) - 1:
                if tau is not None:
                    raise ConfigError("gate.stages last stage must not set tau (or set tau to null)")
            else:
                if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau):
                    raise ConfigError(f"gate.stages[{i}].tau must be a finite number")
                tau = float(tau)
            stages.append(([pname], tau))
        if seen != name_set:
            raise ConfigError(f"gate.stages must name every configured part once: {sorted(seen)} vs {sorted(name_set)}")
        return {"enabled": True, "per_field": per_field, "preserve_header": preserve_header, "share_plan": share_plan,
                "uncertainty": metric, "stages": stages, "legacy": False}
    base = g.get("base")
    if base not in name_set:
        raise ConfigError("gate.base must name a part")
    tau = g.get("tau")
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau):
        raise ConfigError("gate.tau must be a number")
    rest = [n for n in names if n != base]
    stages = [([base], float(tau))] + ([(rest, None)] if rest else [])
    return {"enabled": True, "per_field": per_field, "preserve_header": preserve_header, "share_plan": share_plan,
            "uncertainty": metric, "stages": stages,
            "base": base, "tau": float(tau), "legacy": not per_field and "uncertainty" not in g}


# ------------------------------------------------------------------------------------------------ ensemble
class Ensemble:
    def __init__(self, parts: list, gate: dict | None = None, model_name: str = "reax14", parallel: Callable | None = None,
                 fusion: str = "linear"):
        if fusion not in FUSIONS:
            raise ConfigError(f"fusion must be one of {FUSIONS}")
        if not parts:
            raise ConfigError("at least one part")
        names = [p.name for p in parts]
        if len(set(names)) != len(names):
            raise ConfigError("part names must be unique")
        for p in parts:
            if not isinstance(p.weight, (int, float)) or isinstance(p.weight, bool) or not math.isfinite(p.weight) or p.weight <= 0:
                raise ConfigError(f"part {p.name}: weight must be a positive number from the config")
        self.fusion = fusion
        self.parts = list(parts)
        self.by_name = {p.name: p for p in parts}
        self.gate = dict(gate or {})
        self._gate = _parse_gate(self.gate, names)
        self.model_name = model_name
        self.parallel = parallel     # parallel(list of zero-arg callables) -> list of results; None = sequential
        self.plan_threads = False    # set by the config (parallel_plan): plan the parts in a thread pool
        self._pool = None

    @property
    def weights(self) -> dict:
        return {p.name: float(p.weight) for p in self.parts}

    def _plan_pool(self):
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=len(self.parts), thread_name_prefix="reax14-plan")
        return self._pool

    def __call__(self, state, questions: dict):
        """-> (response {"model", "answers"}, provenance). Raises Unsupported if no part supports the request."""
        t0 = time.perf_counter()
        prov = {"parts": {}, "weights_config": self.weights}
        if self.fusion != "linear":
            prov["fusion"] = self.fusion
        if self._gate["enabled"]:
            return self._call_gated(state, questions, t0, prov)
        plans = {}

        def _plan(p):
            try:
                return plan_part(p, state, questions)
            except ValueError as exc:   # the backend API's "bad or too long input": this part does not support the request
                return exc

        # CPU planning (tokenization) of the parts, concurrently when the config asks for it (parallel_plan: the fast
        # tokenizers release the GIL; each part plans with its own backend, results identical to the sequential loop)
        if self.plan_threads and len(self.parts) > 1:
            results = list(self._plan_pool().map(_plan, self.parts))
        else:
            results = [_plan(p) for p in self.parts]
        for p, res in zip(self.parts, results):
            if isinstance(res, ValueError):
                prov["parts"][p.name] = {"status": "unsupported", "reason": str(res)[:500]}
                continue
            plans[p.name] = res
            prov["parts"][p.name] = {"status": "supported", "tokens": res.n_tokens, "tta": bool(p.tta),
                                     "reads": len(res.variants), "pack": p.pack}
            if res.groups is not None and any(len(g) > 1 for g in res.groups):
                prov["parts"][p.name]["split_calls"] = [len(g) for g in res.groups]   # cap split (rare)
        supported = [p for p in self.parts if p.name in plans]
        if not supported:
            prov["coverage"] = "none"
            reasons = "; ".join(f"{n}: {v['reason']}" for n, v in prov["parts"].items())
            raise Unsupported("no part supports this request (" + reasons + "); input is never truncated")
        prov["coverage"] = "all" if len(supported) == len(self.parts) else "partial"
        if any(plans[p.name].oversize for p in supported):
            _release_cached_gpu_memory()   # rare huge item: hand every stream's cached-but-free blocks back before its call
        t_plan = time.perf_counter()
        timings = {"encode_ms": 1000 * (t_plan - t0)}

        def run(p):
            t = time.perf_counter()
            d = execute_part(p, plans[p.name], questions)
            timings[p.name + "_ms"] = 1000 * (time.perf_counter() - t)
            return d

        dists = self._run_many(supported, run)
        for n in dists:
            prov["parts"][n]["status"] = "used"
        used_w = {n: self.weights[n] for n in dists}
        s = math.fsum(used_w.values())
        prov["weights_used"] = {n: w / s for n, w in used_w.items()}
        answers = mix(questions, dists, self.weights, self.fusion)
        timings["total_ms"] = 1000 * (time.perf_counter() - t0)
        prov["timings_ms"] = timings
        prov["part_probabilities"] = dists
        return {"model": self.model_name, "answers": answers}, prov

    def _call_gated(self, state, questions: dict, t0: float, prov: dict):
        """Staged cascade with lazy secondary planning, optional per-field selective escalation, full-header parity,
        and zero-tokenization PartPlan sharing across identical-tokenizer stages."""
        g = self._gate
        per_field = g["per_field"]
        preserve_header = g.get("preserve_header", per_field)
        share_plan = g.get("share_plan", True)
        metric = g["uncertainty"]
        stages = g["stages"]
        active_qids = list(questions)
        accum = {qid: {} for qid in active_qids}
        part_dists = {}
        timings = {}
        encode_s = 0.0
        stage_log = []
        any_unsupported = False
        full_plans_by_sig = {}   # plan_signature() -> PartPlan (pack == "serve", not tta, full questions)

        def _sig(p):
            fn = getattr(p.backend, "plan_signature", None)
            if not callable(fn) or p.tta or p.pack != "serve":
                return None
            return fn()

        def _plan_for(p, qs, hdr_qs):
            sig = _sig(p) if share_plan else None
            if sig is not None and sig in full_plans_by_sig:
                prev = full_plans_by_sig[sig]
                if len(qs) == len(questions):
                    return prev, "full"
                if hdr_qs is not None:
                    slicer = getattr(p.backend, "slice_request_plan", None)
                    if callable(slicer):
                        try:
                            rplan = slicer(prev.variants[0][1], qs)
                            ntok = sum(int(e.n_tokens) for e in rplan.items)
                            return PartPlan([(qs, rplan)], ntok, None, False), "sliced"
                        except (ValueError, KeyError):
                            pass
            try:
                return plan_part(p, state, qs, header_questions=hdr_qs), None
            except ValueError as exc:
                return exc, None

        for stage_names, tau_next in stages:
            stage_parts = [self.by_name[n] for n in stage_names]
            if not active_qids:
                for p in stage_parts:
                    prov["parts"][p.name] = {"status": "skipped_by_gate"}
                continue
            is_subset = len(active_qids) < len(questions)
            sub_qs = {qid: questions[qid] for qid in active_qids} if is_subset else questions
            hdr_qs = questions if (is_subset and preserve_header) else None
            tp0 = time.perf_counter()
            if self.plan_threads and len(stage_parts) > 1:
                results = list(self._plan_pool().map(lambda p: _plan_for(p, sub_qs, hdr_qs), stage_parts))
            else:
                results = [_plan_for(p, sub_qs, hdr_qs) for p in stage_parts]
            encode_s += time.perf_counter() - tp0
            stage_plans = {}
            for p, (res, reused) in zip(stage_parts, results):
                if isinstance(res, ValueError):
                    any_unsupported = True
                    prov["parts"][p.name] = {"status": "unsupported", "reason": str(res)[:500]}
                    continue
                stage_plans[p.name] = res
                if not is_subset and share_plan:
                    sig = _sig(p)
                    if sig is not None and sig not in full_plans_by_sig:
                        full_plans_by_sig[sig] = res
                entry = {"status": "supported", "tokens": res.n_tokens, "tta": bool(p.tta),
                         "reads": len(res.variants), "pack": p.pack, "fields": len(sub_qs)}
                if reused:
                    entry["plan_reused"] = reused
                prov["parts"][p.name] = entry
                if res.groups is not None and any(len(gr) > 1 for gr in res.groups):
                    prov["parts"][p.name]["split_calls"] = [len(gr) for gr in res.groups]
            stage_supported = [p for p in stage_parts if p.name in stage_plans]
            if not stage_supported:
                stage_log.append({"parts": stage_names, "fields": len(active_qids), "supported": False,
                                  "tau": tau_next, "escalated_fields": len(active_qids)})
                continue
            if any(stage_plans[p.name].oversize for p in stage_supported):
                _release_cached_gpu_memory()

            def _exec(p, _plans=stage_plans, _qs=sub_qs):
                t = time.perf_counter()
                d = execute_part(p, _plans[p.name], _qs)
                timings[p.name + "_ms"] = 1000 * (time.perf_counter() - t)
                return d

            stage_out = self._run_many(stage_supported, _exec)
            for pname, d_by_qid in stage_out.items():
                prov["parts"][pname]["status"] = "used"
                part_dists[pname] = d_by_qid
                for qid, dist in d_by_qid.items():
                    accum[qid][pname] = dist

            if tau_next is not None:
                cur_u = {qid: question_uncertainty(mix_dist(questions[qid], accum[qid], self.weights, self.fusion), metric)
                         for qid in active_qids}
                max_u = max(cur_u.values())
                if per_field:
                    next_qids = [qid for qid in active_qids if tau_next <= 0 or cur_u[qid] > tau_next]
                    open_ = bool(next_qids)
                else:
                    open_ = tau_next <= 0 or max_u > tau_next
                    next_qids = active_qids if open_ else []
                stage_log.append({"parts": stage_names, "fields": len(active_qids), "supported": True,
                                  "tau": tau_next, "max_field_uncertainty": max_u, "open": open_,
                                  "escalated_fields": len(next_qids)})
                active_qids = next_qids
            else:
                stage_log.append({"parts": stage_names, "fields": len(active_qids), "supported": True,
                                  "tau": None, "escalated_fields": 0})
                active_qids = []

        if any(not accum[qid] for qid in questions):
            prov["coverage"] = "none"
            reasons = "; ".join(f"{n}: {v['reason']}" for n, v in prov["parts"].items() if "reason" in v)
            raise Unsupported("no part supports this request (" + reasons + "); input is never truncated")

        prov["coverage"] = "partial" if any_unsupported else "all"
        if g.get("legacy"):
            s0 = stage_log[0] if stage_log else None
            if s0 and s0["supported"] and len(stages) > 1:
                prov["gate"] = {"base": g["base"], "tau": g["tau"],
                                "max_field_uncertainty": s0["max_field_uncertainty"], "open": s0["open"]}
        else:
            prov["gate"] = {"per_field": per_field, "uncertainty": metric, "stages": stage_log,
                            "open": any(bool(s.get("open")) for s in stage_log)}
        if per_field:
            prov["field_parts"] = {qid: list(accum[qid]) for qid in questions}
        used_w = {n: self.weights[n] for n in part_dists}
        s = math.fsum(used_w.values())
        prov["weights_used"] = {n: w / s for n, w in used_w.items()}
        answers = {qid: answer_of(q, mix_dist(q, accum[qid], self.weights, self.fusion)) for qid, q in questions.items()}
        timings["encode_ms"] = 1000 * encode_s
        timings["total_ms"] = 1000 * (time.perf_counter() - t0)
        prov["timings_ms"] = timings
        prov["part_probabilities"] = part_dists
        return {"model": self.model_name, "answers": answers}, prov

    def _run_many(self, parts, run):
        if self.parallel and len(parts) > 1:
            groups = getattr(self.parallel, "stream_groups", None)
            if groups:
                # parts of one stream group run one after another on that group's stream/thread; groups run in parallel
                chains = [[p for p in parts if p.name in g] for g in groups]
                chains = [c for c in chains if c]
                done = self.parallel([(lambda c=c: [run(p) for p in c]) for c in chains])
                return {p.name: r for c, rs in zip(chains, done) for p, r in zip(c, rs)}
            results = self.parallel([(lambda p=p: run(p)) for p in parts])
            return {p.name: r for p, r in zip(parts, results)}
        return {p.name: run(p) for p in parts}


# ------------------------------------------------------------------------------------------------ config
PRECISIONS = ("bf16", "fp8", "fp8_rowwise", "fp8_mlp", "nvfp4")
OPT_IN_PRECISIONS = ("fp8_mlp", "nvfp4")     # need their own GPU parity before they can be a default
ALLOWED_MODELS = ("karpo-decision-31b", "knowline-31b-gen2", "copernicus-31b", "d3-ultra", "jeffan-27b-1211", "jeffan-31b-1710")
GATED_MODELS = {"bison-1": "only after Build's G1 PASS (allow_models_pending_gate)"}


def validate_config(cfg: dict) -> dict:
    """Checks the reax14 config; returns it. Weights come only from here (no defaults hidden in code beyond 'required')."""
    if cfg.get("mode") != "reax14":
        raise ConfigError("mode must be 'reax14'")
    parts = cfg.get("parts")
    if not isinstance(parts, list) or not 1 <= len(parts) <= 3:
        raise ConfigError("parts: a list of 1..3 parts")
    names = []
    for p in parts:
        for key in ("name", "model", "dir", "weight", "precision"):
            if key not in p:
                raise ConfigError(f"part {p.get('name', '?')}: missing {key!r}")
        if p["name"] in names:
            raise ConfigError("part names must be unique")
        names.append(p["name"])
        w = p["weight"]
        if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(w) or w <= 0:
            raise ConfigError(f"part {p['name']}: weight must be a positive number")
        if p["precision"] not in PRECISIONS:
            raise ConfigError(f"part {p['name']}: precision must be one of {PRECISIONS}")
        if p["precision"] in OPT_IN_PRECISIONS and not cfg.get("allow_unverified_precision"):
            raise ConfigError(f"part {p['name']}: precision {p['precision']} is opt-in (set allow_unverified_precision: true); "
                              "it needs its own GPU parity before it can be a default")
        if p["model"] in GATED_MODELS and p["model"] not in cfg.get("allow_models_pending_gate", []):
            raise ConfigError(f"part {p['name']}: {p['model']} {GATED_MODELS[p['model']]}")
        if p["model"] not in ALLOWED_MODELS and p["model"] not in GATED_MODELS and not cfg.get("allow_other_registry_models"):
            raise ConfigError(f"part {p['name']}: model {p['model']} is not a reax14 part ({', '.join(ALLOWED_MODELS)})")
        if "revision" not in p:
            raise ConfigError(f"part {p['name']}: pin the registry revision ('revision')")
        if not isinstance(p.get("opts", {}), dict):
            raise ConfigError(f"part {p['name']}: opts must be an object")
        if p.get("pack", "serve") not in ("serve", "request"):
            raise ConfigError(f"part {p['name']}: pack must be 'serve' or 'request'")
        m = p.get("max_pack_tokens", 0)
        if not isinstance(m, int) or isinstance(m, bool) or m < 0:
            raise ConfigError(f"part {p['name']}: max_pack_tokens must be a non-negative integer (0 = no cap)")
        if m and p.get("pack", "serve") != "request":
            raise ConfigError(f"part {p['name']}: max_pack_tokens applies to pack 'request' only")
        mi = p.get("max_item_tokens", 0)
        if not isinstance(mi, int) or isinstance(mi, bool) or mi < 0 or (mi and (not m or mi < m)):
            raise ConfigError(f"part {p['name']}: max_item_tokens must be 0 or an integer >= max_pack_tokens")
    if cfg.get("fusion", "linear") not in FUSIONS:
        raise ConfigError(f"fusion must be one of {FUSIONS}")
    _parse_gate(cfg.get("gate", {"enabled": False}), names)
    if int(cfg.get("max_input_proxy_tokens", 1)) <= 0:
        raise ConfigError("max_input_proxy_tokens must be positive")
    return cfg
