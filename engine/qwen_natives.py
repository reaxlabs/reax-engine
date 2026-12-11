# SPDX-License-Identifier: Apache-2.0
"""Native setups of three round-2 Qwen3.8-27B checkpoints for the PplxEngine path (torch-free, so CI can test it).

Each setup reproduces the serving the Decision Index ran for that checkpoint ("the author's serving"): prompt, attention
mode, readout rows, temperature, built-in re-reads, input limits. One request at a time; one forward pass per question.

  family "jeffan27"  tattrongvu/Jeffan-27B-1211 @ f0ce7043   author engine: inference/jeffan_engine (engine.py, render.py)
      prompt     Jeffan "state_first" code layout (= the read-1 prompt of the existing jeffan-31b template, JeffanRenderer):
                 chat template with thinking off; system line; "State:\\n{state}\\n\\nQuestion:\\n{q}\\n\\nOptions:" then
                 "\\n{code}:" + " {option}" per option, request order; "\\n\\nReply with only the code of the best option."
      attention  full-attention layers bidirectional over the whole prompt, Gated DeltaNet causal (dm_config attention=noncausal)
      readout    final hidden state of the last prompt token (bf16) . float() @ lm_head.weight[code ids].float().T; softmax over
                 the question's codes, T = 1; one read (dm_config reads=1); no option permutation
      loop       config.json jeffan_loop {"blocks": "24-35,36-47", "passes": 1}: P = 1 is the plain model (no hooks installed)
      limits     65,536 prompt tokens (engine max_len), 255 codes; nothing truncated
  family "cerno"     apertixai/cerno-27b-v1.1 @ 9dc1b3b3     author engine: inference/evals/decision_index/engine_vllm.py
                                                                    (VllmEngine on vLLM 0.31.0) + third_party/decider
      prompt     decider "state_first" prompt WITHOUT chat template: "Context:\\n{state}\\n\\nQuestion: {q}\\nOptions:" +
                 "\\n(A) {opt}" ... (<= 10 options, the whole prompt tokenised as one string) or "\\n(" + label + ") {opt}" from
                 ids (> 10 options) + "\\nAnswer: ("; one row per question; JSON states with arrays of >= 8 items get "_index"
      read twice requests whose CHARACTER estimate (len(json(state)) + len(json(questions))) / 3.5 is <= 3,000 replace the
                 state by "{state}\\n\\nQuestions:\\n- ...\\n\\nRead the same input again before answering:\\n\\n{state}"
      attention  causal (stock Qwen3.5 mask; decider_config.json attention=causal)
      readout    vLLM logprobs of the label tokens (A..Z, then single-token two-letter codes) at the last position, from bf16
                 logits; a label outside the top 300 of the whole vocabulary counts 0; renormalised; p^(1/T), T = 1.059
                 (= softmax(logit / T) over the labels in the top 300)
      weights    FP8 W8A8 as published (compressed-tensors: per-channel weight scales, dynamic per-token activations;
                 lm_head bf16)
      limits     state truncated to 16,384 tokens ("Context:\\n" + state, token level); a row over 20,479 tokens is refused
  family "d3u"       vllm-sr/d3-ultra @ 37fee019              author engine: the repo's own d3_runtime.py (+ d3_format.py)
      prompt     d3-code-readout-v1 (engine/d3_contract.py) with prompt_layout "header-v1": the user turn starts with
                 "Questions in this request:" and every valid question of the request, numbered, choice options listed
                 ("   - text"), then an empty line, then the d3 prompt. The header is part of the state block.
      attention  prefix_bidir (state block bidirectional on itself, question block reads all; DeltaNet causal)
      readout    readout.safetensors [255, 5120] in fp32 at the last position (as d3)
      temperature temperature_by_questions: a request with n valid choice/noul/score questions takes T = 1.046 for n <= 1,
                 else 1.0
      loop       none: d3_runtime.py of this revision runs every layer once (no loop code, no loop key in any config)

vllm-sr d3 v3.1.x checkpoints such as Rover00/WeMM-JEV need no new code: they are the existing family "d3" (registry).
"""
from __future__ import annotations

import json
import string
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import d3_contract

N_CODES = 255

# ------------------------------------------------------------------------------------------------ common checks
# Values of Qwen/Qwen3.8-27B text_config (engine/stock_qwen.py TEXT_CONFIG); every round-2 Qwen checkpoint shares them.
QWEN38_TEXT = {
    "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 64, "num_attention_heads": 24,
    "num_key_value_heads": 4, "head_dim": 256, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
    "vocab_size": 248320,
}


def check_text_stack(config: dict) -> None:
    text = config.get("text_config", config)
    bad = [f"{k}={text.get(k)!r} (need {v!r})" for k, v in QWEN38_TEXT.items() if text.get(k) != v]
    if text.get("tie_word_embeddings", config.get("tie_word_embeddings")) is not False:
        bad.append("tie_word_embeddings must be false (the readout rows come from lm_head.weight)")
    if bad:
        raise ValueError("not the Qwen3.8-27B text stack: " + "; ".join(bad))


def head_config(token_ids, *, temperature: float, attention_mode: str, readout_dtype: str = "float32",
                readout_topk: int = 0) -> dict:
    """decision_config equivalent handed to PplxEngine(decision_cfg=...) for an LM-head-row readout ("slot_lm")."""
    ids = [int(i) for i in token_ids]
    if len(ids) != N_CODES or len(set(ids)) != N_CODES or min(ids) < 0:
        raise ValueError(f"need {N_CODES} distinct answer-code token ids, got {len(ids)} ({len(set(ids))} distinct)")
    if attention_mode not in ("causal", "noncausal_full_attention"):
        raise ValueError(attention_mode)
    if readout_dtype not in ("float32", "bfloat16"):
        raise ValueError(readout_dtype)
    return {"temperature": float(temperature), "attention_mode": attention_mode, "pooling": "last", "readout": "slot_lm",
            "slot_ids": ids, "readout_dtype": readout_dtype, "readout_topk": int(readout_topk)}


# ================================================================================================ Jeffan-27B-1211
JEFFAN27_DM = {"attention": "noncausal", "readout": "code", "layout": "state_first", "reads": 1}
JEFFAN27_MAX_LEN = 65536


def jeffan27_check_dm(dm: dict) -> None:
    """The head file dm_config.json (author engine: _model_file(model, "dm_config.json"), every key below required)."""
    for k, v in JEFFAN27_DM.items():
        if dm.get(k) != v:
            raise ValueError(f"dm_config.json {k}={dm.get(k)!r}: the jeffan27 setup serves {k}={v!r} only")
    loop = dm.get("loop")
    if loop is not None and (not isinstance(loop, dict) or isinstance(loop.get("passes", 1), bool)
                             or not isinstance(loop.get("passes", 1), int)):
        raise ValueError(f"dm_config.json loop={loop!r}: must be an object with an integer passes")


def jeffan27_check(model_dir, dm: dict | None = None) -> dict:
    """Refuse a checkpoint the jeffan27 setup does not describe (reads config.json + dm_config.json only). `dm`: the
    dm_config.json head file the backend resolved (engine/head_files.py); None = the model dir's own file."""
    d = Path(model_dir)
    config = json.loads((d / "config.json").read_text())
    if dm is None:
        dm = json.loads((d / "dm_config.json").read_text())
    jeffan27_check_dm(dm)
    passes = int((config.get("jeffan_loop") or dm.get("loop") or {}).get("passes", 1))
    if passes != 1:
        raise ValueError(f"layer loop with {passes} passes: the jeffan27 setup serves the published default of 1 pass")
    if config.get("architectures") != ["Qwen3_5ForCausalLM"]:
        raise ValueError(f"architectures={config.get('architectures')}: expected Qwen3_5ForCausalLM")
    check_text_stack(config)
    return {"loop_passes": passes, "dm_config": dm}


class Jeffan27Template:
    """Prompt ids of one question (the author's CodeRenderer, reads=1) and the head config of the setup."""

    family = "jeffan27"
    attention_mode = "noncausal_full_attention"
    temperature = 1.0

    def __init__(self, tok, max_len: int = JEFFAN27_MAX_LEN):
        from .backends.vllm_readout import JeffanRenderer
        self.r = JeffanRenderer(tok)
        self.codes, self.code_ids = self.r.codes, self.r.code_ids
        self.max_len = int(max_len)

    def options(self, question) -> list[str]:
        from .backends.vllm_readout import jeffan_options
        return jeffan_options(question)[1]

    def encode(self, state, question) -> tuple[list[int], int]:
        """-> (token ids, number of options). ValueError: malformed question or a prompt over max_len (never truncated)."""
        kind, keys, one, _ = self.r.render(state, question)
        if not 1 <= len(keys) <= len(self.codes):
            raise ValueError(f"a question needs 1 to {len(self.codes)} options")
        if len(one) > self.max_len:
            raise ValueError(f"maximum context length exceeded: {len(one)} > {self.max_len} tokens (nothing is truncated)")
        return one, len(keys)

    def head(self) -> dict:
        return head_config(self.code_ids, temperature=self.temperature, attention_mode=self.attention_mode)


def jeffan27_answer(question, probs) -> dict:
    """jeffan_engine.engine.answer: choice -> argmax + probabilities, noul -> P(true), score -> expected level + probabilities."""
    from .backends.vllm_readout import jeffan_options
    kind, keys, _ = jeffan_options(question)
    p = [float(v) for v in probs]
    s = sum(p)
    probs_k = {k: v / s for k, v in zip(keys, p)}
    if kind == "choice":
        return {"type": "choice", "choice": max(probs_k, key=probs_k.get), "probabilities": probs_k}
    if kind == "noul":
        return {"type": "noul", "noul": probs_k["true"]}
    return {"type": "score", "score": sum(i * v for i, v in enumerate(probs_k.values())), "probabilities": probs_k}


# ================================================================================================ Cerno 27B v1.1
# decider recipe (Apache-2.0) as vendored in apertixai/cerno-27b-v1.1 inference/third_party/decider (commit 1c15a48),
# with the Cerno local change JOINT_FIRST_PIECE; request handling of inference/evals/decision_index/engine*.py.
CERNO_LETTERS = "ABCDEFGHIJ"
CERNO_NARROW = len(CERNO_LETTERS)
CERNO_MAX_OPTIONS = 255
CERNO_MAX_LEVELS = 10
CERNO_NEUTRAL_NONE = "not listed here"
CERNO_MAX_STATE_TOKENS = 16384        # VllmEngine default max_state_tokens
CERNO_MAX_MODEL_LEN = 20480           # VllmEngine default max_model_len (a row needs len + 1 <= this)
CERNO_TOPK = 300                      # SamplingParams(logprobs=300)
CERNO_ANNOTATE_MIN = 8
CERNO_READ_AGAIN = "Read the same input again before answering:"


class Unsupported(ValueError):
    """The author engine's decision_index Unsupported (counted as unanswered): served as a 4xx refusal."""


def cerno_label_table(tok) -> tuple[list[str], list[int], list[int]]:
    """decider.prompt.label_table: (labels, label token ids, ids of "\\n("); A..Z then single-token two-letter strings."""
    U = string.ascii_uppercase
    out = []
    for n in list(U) + [a + b for a in U for b in U]:
        t = tok.encode(n, add_special_tokens=False)
        if len(t) == 1:
            out.append((n, t[0]))
        if len(out) == CERNO_MAX_OPTIONS:
            break
    if len(out) != CERNO_MAX_OPTIONS or len({i for _, i in out}) != CERNO_MAX_OPTIONS:
        raise ValueError("tokenizer does not give 255 distinct single-token labels")
    return [n for n, _ in out], [i for _, i in out], tok.encode("\n(", add_special_tokens=False)


def _txt(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def cerno_annotate(x, min_len: int = CERNO_ANNOTATE_MIN):
    """decider.systemone.annotate_indices."""
    if isinstance(x, list):
        if len(x) >= min_len:
            return [({"_index": i, **cerno_annotate(v, min_len)} if isinstance(v, dict) else {"_index": i, "value": cerno_annotate(v, min_len)})
                    for i, v in enumerate(x)]
        return [cerno_annotate(v, min_len) for v in x]
    if isinstance(x, dict):
        return {k: cerno_annotate(v, min_len) for k, v in x.items()}
    return x


def cerno_render_state(state) -> str:
    return state if isinstance(state, str) else json.dumps(cerno_annotate(state), ensure_ascii=False)


def cerno_render_question(spec: Mapping) -> dict:
    """decider.systemone.render_question (ValueError as there)."""
    t = spec.get("type", "choice")
    ins = _txt(spec.get("instructions", spec.get("question", "")))
    crit = spec.get("criteria", spec.get("options"))
    if not ins:
        raise ValueError("question without instructions")
    if t == "choice":
        if isinstance(crit, (list, tuple)):
            crit = {str(c): None for c in crit}
        if not isinstance(crit, dict) or not 2 <= len(crit) <= CERNO_MAX_OPTIONS:
            raise ValueError(f"choice criteria: a map of 2..{CERNO_MAX_OPTIONS} options")
        names = list(crit)
        opts = [n if crit[n] in (None, "") else f"{n}: {_txt(crit[n])}" for n in names]
    elif t == "score":
        if isinstance(crit, dict):
            crit = [crit[k] for k in sorted(crit, key=float)]
        if not isinstance(crit, (list, tuple)) or not 2 <= len(crit) <= CERNO_MAX_LEVELS:
            raise ValueError(f"score criteria: an ordered list of 2..{CERNO_MAX_LEVELS} level descriptions")
        names = list(range(len(crit)))
        opts = [f"{i}: {_txt(c)}" for i, c in enumerate(crit)]
    elif t in ("noul", "bool"):
        names = [False, True]
        c = crit or {}
        f, tr = c.get("false", c.get(False)), c.get("true", c.get(True))
        opts = ["no" if f in (None, "") else f"no: {_txt(f)}", "yes" if tr in (None, "") else f"yes: {_txt(tr)}"]
    else:
        raise ValueError(f"unknown question type {t!r}")
    return {"question": ins, "options": opts, "type": "noul" if t == "bool" else t, "names": names,
            "legend": [_txt(c) for c in crit] if t == "score" else None}


def cerno_neutralize(options) -> list[str]:
    """decider.infer.neutralize_options (the shown texts only; answers map back by position)."""
    out = []
    for o in options:
        key = o.strip().lower()
        out.append(CERNO_NEUTRAL_NONE if key.startswith("none of the above") or key in ("none of the above", "none", "n/a", "none of these") else o)
    return out


def cerno_filter(questions: Mapping) -> dict:
    """CernoEngine.__call__ checks (Unsupported) and the {type, instructions, criteria} copy it works on."""
    qs = {}
    for k, q in questions.items():
        if not isinstance(q, Mapping):
            raise ValueError("a question is an object with a type")
        t = q.get("type")
        if t == "choice":
            n = len(q.get("criteria") or {})
            if n < 2:
                raise Unsupported("a choice needs at least two options")
            if n > 255:
                raise Unsupported(f"choice with {n} options per choice exceeds the 255 the readout supports")
        elif t == "score":
            if len(q.get("criteria") or []) < 2:
                raise Unsupported("a score needs at least two levels")
        elif t != "noul":
            raise Unsupported("Unsupported question type " + str(t))
        qs[k] = {kk: q[kk] for kk in ("type", "instructions", "criteria") if kk in q}
    return qs


def cerno_est_tokens(tok, state, qs) -> float:
    """CernoEngine._est_tokens: a character estimate below 24,000 characters, else the tokenizer count x 1.08."""
    txt = json.dumps(state, ensure_ascii=False) + json.dumps(qs, ensure_ascii=False)
    if len(txt) < 24000:
        return len(txt) / 3.5
    return len(tok(txt, add_special_tokens=False)["input_ids"]) * 1.08


def cerno_read_twice(state, qs) -> str:
    """CernoEngine._read_twice (layout of KnowLine Gen5.5 / FlexDM after RE2): the f-strings format non-string values with
    Python's str(), exactly as the author code does."""
    st = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    lines = []
    for q in qs.values():
        if q["type"] == "choice":
            c = q.get("criteria") or {}
            opts = "; ".join(f"{k}: {v}" if v and v != k else str(k) for k, v in (c.items() if isinstance(c, dict) else ((x, "") for x in c)))
            lines.append(f"- {q.get('instructions', '')} Options: {opts}")
        elif q["type"] == "score":
            lines.append(f"- {q.get('instructions', '')} Levels: " + "; ".join(str(x) for x in (q.get("criteria") or [])))
        else:
            lines.append(f"- {q.get('instructions', '')} (yes or no)")
    return f"{st}\n\nQuestions:\n" + "\n".join(lines) + f"\n\n{CERNO_READ_AGAIN}\n\n{st}"


class CernoTemplate:
    """Request -> one prompt row per question, exactly as VllmEngine(model=apertixai/cerno-27b-v1.1) builds them."""

    family = "cerno"
    attention_mode = "causal"

    def __init__(self, tok, config: dict | None = None, *, max_state_tokens: int = CERNO_MAX_STATE_TOKENS,
                 max_model_len: int = CERNO_MAX_MODEL_LEN):
        cfg = config or {}
        if cfg.get("attention", "causal") != "causal":
            raise ValueError(f"decider_config.json attention={cfg.get('attention')!r}: the cerno setup serves causal checkpoints only")
        self.tok = tok
        self.temperature = float(cfg.get("temperature", 1.0))
        self.read_twice_tokens = int(cfg.get("read_twice_tokens", 0))
        self.neutralize = bool(cfg.get("neutralize_none", True))
        self.max_state_tokens, self.max_model_len = int(max_state_tokens), int(max_model_len)
        self.labels, self.label_ids, self.open_ids = cerno_label_table(tok)

    def _enc(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False)

    def build(self, context: str, question: str, options: list[str]) -> list[int]:
        """decider.prompt.build(layout="state_first") for ONE question (k = 0, not multi), options in request order."""
        ctx_text = "Context:\n" + context
        ctx_ids = self._enc(ctx_text)
        if len(ctx_ids) > self.max_state_tokens:  # truncate at the token level, then back to text (Cerno)
            ctx_ids = ctx_ids[:self.max_state_tokens]
            ctx_text = self.tok.decode(ctx_ids)
        head = f"\n\nQuestion: {question}\nOptions:"
        tail = "\nAnswer: ("
        if len(options) <= CERNO_NARROW:  # JOINT_FIRST_PIECE: context + first question tokenised as one string
            joint = ctx_text + "".join([head] + [f"\n({CERNO_LETTERS[j]}) {o}" for j, o in enumerate(options)] + [tail])
            return list(self.tok(joint, add_special_tokens=False)["input_ids"])
        ids = list(ctx_ids) + self._enc(head)
        for j, o in enumerate(options):
            ids += self.open_ids + [self.label_ids[j]] + self._enc(f") {o}")
        return ids + self._enc(tail)

    def rows(self, state, qs: dict) -> dict:
        """VllmEngine._run rows: {qid: (ids, rendered question)}."""
        ctx = cerno_render_state(state)
        out = {}
        for k, spec in qs.items():
            r = cerno_render_question(spec)
            opts = cerno_neutralize(r["options"]) if self.neutralize else list(r["options"])
            out[k] = (self.build(ctx, r["question"], opts), r)
        return out

    def encode_request(self, state, questions: Mapping) -> tuple[dict, dict]:
        """-> ({qid: (ids, n_options)}, info). Raises Unsupported / ValueError like the author engine."""
        qs = cerno_filter(questions)
        twice = bool(self.read_twice_tokens) and cerno_est_tokens(self.tok, state, qs) <= self.read_twice_tokens
        rows = self.rows(cerno_read_twice(state, qs) if twice else state, qs)
        if max(len(ids) for ids, _ in rows.values()) + 1 > self.max_model_len:
            if not twice:
                raise Unsupported(f"maximum context length exceeded: a row exceeds the served context ({self.max_model_len} tokens)")
            twice = False  # VllmEngine.__call__: a read-twice prompt the served context cannot hold is read once
            rows = self.rows(state, qs)
            if max(len(ids) for ids, _ in rows.values()) + 1 > self.max_model_len:
                raise Unsupported(f"maximum context length exceeded: a row exceeds the served context ({self.max_model_len} tokens)")
        return {k: (ids, len(r["options"])) for k, (ids, r) in rows.items()}, {"read_twice": twice}

    def options(self, question) -> list[str]:
        """Answer keys in option order: choice keys, "false"/"true", score level indices."""
        r = cerno_render_question(question)
        if r["type"] == "noul":
            return ["false", "true"]
        return [str(n) for n in r["names"]]

    def head(self) -> dict:
        return head_config(self.label_ids, temperature=self.temperature, attention_mode=self.attention_mode,
                           readout_dtype="bfloat16", readout_topk=CERNO_TOPK)

    @staticmethod
    def answer(question, probs, nd: int = 4) -> dict:
        """decider.systemone.format_answer (rounded as the author's response) + CernoEngine's answer shaping."""
        rq = cerno_render_question(question)
        p = [float(x) for x in probs[:len(rq["options"])]]
        s = sum(p) or 1.0
        p = [x / s for x in p]
        if rq["type"] == "noul":
            v = round(p[1], nd)
            return {"type": "noul", "noul": v if v == v else 0.5}
        if rq["type"] == "choice":
            pr = {n: round(x, nd) for n, x in zip(rq["names"], p)}
            return {"type": "choice", "choice": max(pr, key=pr.get), "probabilities": pr}
        return {"type": "score", "score": float(round(sum(i * x for i, x in enumerate(p)), 2)),
                "probabilities": {str(i): round(x, nd) for i, x in enumerate(p)}}


def cerno_check_decider(cfg: dict) -> dict:
    """The head file decider_config.json (author: VllmEngine reads temperature and read_twice_tokens from it)."""
    if cfg.get("attention", "causal") != "causal":
        raise ValueError("decider_config.json: attention must be causal")
    t = cfg.get("temperature", 1.0)
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not (t > 0 and t != float("inf")):
        raise ValueError(f"decider_config.json temperature={t!r}: must be a positive number")
    r = cfg.get("read_twice_tokens", 0)
    if isinstance(r, bool) or not isinstance(r, int) or r < 0:
        raise ValueError(f"decider_config.json read_twice_tokens={r!r}: must be a non-negative integer")
    if not isinstance(cfg.get("neutralize_none", True), bool):
        raise ValueError("decider_config.json neutralize_none must be true or false")
    return cfg


def cerno_check(model_dir, cfg: dict | None = None) -> dict:
    """`cfg`: the decider_config.json head file the backend resolved; None = the model dir's own file."""
    d = Path(model_dir)
    config = json.loads((d / "config.json").read_text())
    if config.get("architectures") != ["Qwen3_5ForCausalLM"] or "auto_map" in config:
        raise ValueError("the cerno setup serves a plain Qwen3_5ForCausalLM checkpoint (no remote code)")
    check_text_stack(config)
    q = config.get("quantization_config") or {}
    g = next(iter((q.get("config_groups") or {}).values()), {})
    w, a = g.get("weights") or {}, g.get("input_activations") or {}
    ok = (q.get("quant_method") == "compressed-tensors" and q.get("format") == "float-quantized"
          and w.get("num_bits") == 8 and w.get("strategy") == "channel" and w.get("dynamic") is False
          and a.get("num_bits") == 8 and a.get("strategy") == "token" and a.get("dynamic") is True
          and q.get("ignore") == ["lm_head"])
    if not ok:
        raise ValueError("the cerno setup serves the published FP8 export (compressed-tensors W8A8, per-channel weights, "
                         "dynamic per-token activations, lm_head unquantised)")
    if cfg is None:
        cfg = json.loads((d / "decider_config.json").read_text())
    return cerno_check_decider(cfg)


# ================================================================================================ d3 head files (d3-ultra, WeMM-JEV)
# registry id -> the attention mode of the start's decision_config.json (the setup); d3-ultra additionally header-v1 (D3UTemplate)
D3_HEAD_ATTENTION = {"d3-ultra": "prefix_bidir", "wemm-jev-27b": "noncausal_full_attention"}


def check_d3_decision_config(dc: dict, attention_mode: str) -> dict:
    """The head file decision_config.json of a d3-code-readout-v1 setup: the start's format and attention, 255 distinct codes
    (and token ids, when given), a positive temperature, last-token pooling, an fp32 readout (as every d3 start)."""
    if dc.get("format_id") != d3_contract.FORMAT_ID or dc.get("prompt") != "d3":
        raise ValueError("decision_config.json: not a d3-code-readout-v1 checkpoint")
    if dc.get("attention_mode") != attention_mode:
        raise ValueError(f"decision_config.json attention_mode={dc.get('attention_mode')!r}: this setup serves {attention_mode}")
    if dc.get("pooling", "last") != "last" or dc.get("readout_dtype", "float32") != "float32":
        raise ValueError("decision_config.json: this setup serves pooling=last with a float32 readout")
    codes = dc.get("codes")
    if (not isinstance(codes, list) or len(codes) != N_CODES or len(set(codes)) != N_CODES
            or not all(isinstance(c, str) and c for c in codes)):
        raise ValueError(f"decision_config.json codes: need {N_CODES} distinct non-empty strings")
    ids = dc.get("token_ids")
    if ids is not None and (not isinstance(ids, list) or len(ids) != N_CODES
                            or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids)):
        raise ValueError(f"decision_config.json token_ids: need {N_CODES} non-negative integers")
    t = dc.get("temperature")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not (t > 0 and t != float("inf")):
        raise ValueError(f"decision_config.json temperature={t!r}: must be a positive number")
    return dc


# ================================================================================================ d3-ultra (header-v1)
D3U_HEADER_TITLE = "Questions in this request:"
D3U_DECISION_KINDS = ("choice", "noul", "score")


def d3u_header_lines(header) -> list[str]:
    """d3_format.header_lines of vllm-sr/d3-ultra@37fee019."""
    if not header:
        raise ValueError("a header needs at least one question")
    lines = [D3U_HEADER_TITLE]
    for number, item in enumerate(header, 1):
        lines.append(f"{number}. {d3_contract.describe(item.get('instructions') or 'Choose the best matching option.')}")
        if item["type"] == "choice":
            _, texts = d3_contract.options(item)
            lines += [f"   - {text}" for text in texts]
    lines.append("")
    return lines


def d3u_user_prompt(state, question, codes, header=None) -> str:
    """d3_format.user_prompt with the header-v1 block (header=None: byte-identical to d3_contract.user_prompt)."""
    body = d3_contract.user_prompt(state, question, codes)
    if header is None:
        return body
    return "\n".join(d3u_header_lines(header) + [body])


def d3u_render(tokenizer, state, question, codes, header=None) -> str:
    msgs = [{"role": "system", "content": d3_contract.SYSTEM_PROMPT},
            {"role": "user", "content": d3u_user_prompt(state, question, codes, header)}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def d3u_header(questions: Mapping) -> list[dict]:
    """d3_runtime.prepare (header-v1): the rendered form of every question that validates, in request order."""
    header = []
    for q in questions.values():
        try:
            header.append(d3_contract.normalize_question(q).rendered)
        except ValueError:
            continue
    return header


def temperature_table(value):
    """d3_runtime.temperature_table: None or (bounds, temps); ValueError on a malformed table."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"max_questions", "temperature"}:
        raise ValueError("temperature_by_questions must hold max_questions and temperature only")
    bounds, temps = value["max_questions"], value["temperature"]
    if (not isinstance(bounds, list) or not isinstance(temps, list) or len(temps) != len(bounds) + 1
            or any(isinstance(b, bool) or not isinstance(b, int) or b < 1 for b in bounds)
            or any(a >= b for a, b in zip(bounds, bounds[1:]))
            or any(isinstance(t, bool) or not isinstance(t, (int, float)) or not t > 0 or t != t or t == float("inf") for t in temps)):
        raise ValueError("temperature_by_questions needs strictly increasing positive max_questions and one more positive temperature")
    return tuple(bounds), tuple(float(t) for t in temps)


def temperature_for(table, base: float, n_questions: int) -> float:
    if table is None:
        return base
    bounds, temps = table
    return next((t for b, t in zip(bounds, temps) if n_questions <= b), temps[-1])


class D3UTemplate:
    """d3-ultra text path: per request the header of all valid questions, per question the d3 prompt, prefix_bidir split."""

    family = "d3u"

    def __init__(self, tok, decision_config: dict):
        dc = decision_config
        if dc.get("format_id") != d3_contract.FORMAT_ID or dc.get("prompt") != "d3":
            raise ValueError("decision_config.json: not a d3-code-readout-v1 checkpoint")
        if dc.get("prompt_layout") != "header-v1":
            raise ValueError(f"prompt_layout={dc.get('prompt_layout')!r}: the d3u setup serves header-v1 (use family d3 without it)")
        if dc.get("attention_mode") != "prefix_bidir" or dc.get("pooling", "last") != "last":
            raise ValueError("the d3u setup serves attention_mode=prefix_bidir, pooling=last")
        self.tok, self.codes = tok, list(dc["codes"])
        self.base_temperature = float(dc.get("temperature", 1.0))
        self.table = temperature_table(dc.get("temperature_by_questions"))
        # d3_runtime.question_cap(False): the validated length is the default per-question cap when declared (131,072 here),
        # else the package's own max_length (None: no cap); a longer question is max_length_exceeded (nothing truncated)
        limit = int(dc["max_length"]) if dc.get("max_length") else None
        validated = int(dc["validated_length"]) if dc.get("validated_length") else None
        self.max_length = limit if validated is None else min(validated, limit or validated)

    def encode_request(self, state, questions: Mapping, *, header_questions: Mapping | None = None) -> tuple[dict, dict]:
        """-> ({qid: (ids, n_options, state_block)}, info{"temperature", "header"}); a question that fails validation
        raises ValueError (the author answers it with invalid_question; the server refuses the request).
        header_questions: optional full question mapping of the original request for per-field cascade escalation;
        preserves both the header-v1 question list and temperature_by_questions(len(header)) while encoding only `questions`."""
        header = d3u_header(header_questions if header_questions is not None else questions)
        out = {}
        for k, q in questions.items():
            n = d3_contract.normalize_question(q)
            text = d3u_render(self.tok, state, n.rendered, self.codes, header)
            ids, sb = d3_contract.encode_split(self.tok, text, state)
            if self.max_length is not None and len(ids) > self.max_length:
                raise ValueError(f"maximum context length exceeded: {len(ids)} > {self.max_length} tokens")
            out[k] = (ids, len(n.keys), sb)
        return out, {"temperature": temperature_for(self.table, self.base_temperature, len(header)), "header": len(header)}

    def options(self, question) -> list[str]:
        return list(d3_contract.normalize_question(question).keys)
