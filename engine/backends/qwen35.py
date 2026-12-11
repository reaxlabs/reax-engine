"""Backend for the Qwen3.5-hybrid decision models served by the native PplxEngine: pplx-decider-v1.1-27b, d3, d3-turbo, reax-1.

All checkpoints share the architecture (48 Gated-DeltaNet + 16 full-attention layers, hidden 5120, 255-way
readout) and the engine; they differ in prompt/answer contract and attention mode:

  family "pplx"  perplexity-ai/pplx-decider-v1.1-27b   prompt in pplx_engine.py (adapted from the author's code)
  family "d3"    vllm-sr/d3, vllm-sr/d3-turbo          prompt/answer contract in d3_contract.py (vendored, upstream/d3)
  family "reax1" decisionmodels/reax-1                 pplx-decider v1.2 joint format (protocol v3), tokenised by the author's
                                                       own Encoder from the checkpoint's source/src/pplx_decider (foreign code,
                                                       read from the read-only weights mount), readout at the question marker
  family "qwen38" Qwen/Qwen3.8-27B (the STOCK model)  causal, no trained readout: d3's prompt contract rendered with the stock
                                                       tokenizer, readout = LM-head rows of the 255 answer-code tokens at the last
                                                       position, restricted softmax at T=1 (engine/stock_qwen.py, docs/models/qwen3.8-27b.md)

pplx and d3 have NONCAUSAL full attention (decision_config.json: "attention_mode": "noncausal_full_attention"). d3-turbo
says "prefix_bidir": the state block attends only to itself, the question block reads the whole row. With `shared_state`
every single decision is then run state-once through PplxEngine.forward_groups (prefix = state block, one suffix), and
queued calls with a token-identical state block are merged into one group (`shared_group`): the production recipe of
the s1-pro d3-turbo node (private engine branch d3-turbo-shared2-20261022 @75d0659, `--shared-state 1 --shared-until 64
--shared-mixq 0 --shared-group 1`), so an answer does not depend on which sibling calls arrive with it.

The torch/transformers imports are lazy so the module (and the registry) import on a CPU-only machine.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

from .. import d3_contract, qev_contract, qwen_natives, stock_qwen
from .. import head_files as HF
from .base import Encoded, RequestPlan

_ENGINE_DIR = str(Path(__file__).resolve().parent.parent)
FAMILIES = ("pplx", "d3", "reax1", "mammoth", "qwen38", "jeffan27", "cerno", "d3u")
_DEFAULT_NAMES = {"pplx": "pplx-decider-v1.1-27b", "d3": "d3", "reax1": "reax-1", "mammoth": "mammoth-1", "qwen38": "qwen3.8-27b",
                  "jeffan27": "jeffan-27b-1211", "cerno": "cerno-27b-v1.1", "d3u": "d3-ultra"}
_D3_CONTRACT = ("d3", "qwen38", "d3u")  # families that render the d3 prompt and answer with d3_contract (qwen38: stock tokenizer, no trained readout)
# native round-2 setups (engine/qwen_natives.py): default input limits = the author engines' limits
_NATIVE_MAX_INPUT = {"jeffan27": qwen_natives.JEFFAN27_MAX_LEN, "cerno": qwen_natives.CERNO_MAX_MODEL_LEN - 1, "d3u": 131072}
FLA_PIN_FAMILIES = ("jeffan27", "cerno")  # GPU parity 21 Nov: not restart-deterministic (fla l2norm autotune, pplx_engine.pin_fla_autotune)
REQUEST_LEVEL_FAMILIES = ("cerno", "d3u")  # serve.py's encode_request hook (RequestPlan); the other families: per question
# head files (RULES v2.5-v2.7 4.2, engine/head_files.py): registry id of the setup's start, per family (d3: per registry name,
# only WeMM-JEV is a round-2 start; other d3 checkpoints keep reading their own files unchanged)
HEAD_SOURCES = {"jeffan27": "jeffan-27b-1211", "cerno": "cerno-27b-v1.1", "d3u": "d3-ultra"}
D3_HEAD_SOURCES = {"wemm-jev-27b": "wemm-jev-27b"}


def default_max_batch_items(family: str) -> int:
    """Decisions per engine step when the caller does not say: qwen38 = 1 (scored one request at a time, rules v2.3: its parity
    passed at batch 1, the batched path did not), every other family 0 = packed up to the token budget."""
    return 1 if family == "qwen38" else 0


def _pplx_engine_module():
    """pplx_engine.py and its kernels import each other as top-level modules (legacy flat layout)."""
    if _ENGINE_DIR not in sys.path:
        sys.path.insert(0, _ENGINE_DIR)
    import pplx_engine
    return pplx_engine


class Qwen35Backend:
    kind = "native-gpu"
    serve_warmup = False  # serve.py leaves warming to the `warm_steps` option (runs in the constructor)
    # d3-turbo (prefix_bidir) state-once routing, set in __init__; class defaults keep stubbed instances valid
    prefix_bidir = False
    shared = False
    shared_group = False
    shared_min = 64
    max_batch_items = 0      # decisions per step, 0 = no limit (qwen38 sets 1 in __init__)
    checkpoint_plan = None
    fla_pin = None           # (BT, num_warps) of the pinned fla l2norm autotune, None = not pinned (FLA_PIN_FAMILIES only)

    def __init__(self, model_dir, *, family="pplx", name=None, linear="fp8", compile="1", gva="1", fp8_skip="", nvfp4="",
                 nvfp4_scales="", budget=16384, max_input_tokens=None, warm_steps=0, device="cuda", shared_state=False,
                 shared_group=False, shared_min=64, shared_until=None, shared_mixq=None, accept_finetunes=False,
                 max_batch_items=None, head_dir=None):
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        self.family = family
        # decisions per engine step: qwen38 is scored ONE request at a time (rules v2.3; parity passed at batch 1 only, the
        # batched path is not parity-verified), so its default is 1 and run() refuses bigger steps; 0 = no limit (research arms)
        self.max_batch_items = int(max_batch_items) if max_batch_items is not None else default_max_batch_items(family)
        if self.max_batch_items < 0:
            raise ValueError("max_batch_items must be >= 0 (0 = no limit)")
        self.checkpoint_plan = None
        self.name = name or _DEFAULT_NAMES[family]
        # pplx / reax-1: the 8192-token limit; d3: the author's server has none (long prompts were validated to 64k+).
        self.max_input_tokens = max_input_tokens if max_input_tokens is not None else (
            262144 if family == "d3" else _NATIVE_MAX_INPUT.get(family, 8192))
        self.max_batch_tokens = budget
        self._pp = _pplx_engine_module()
        model_dir = str(model_dir)
        engine_kw = {}  # extra PplxEngine arguments of the family (qwen38: causal attention + the LM-head readout config)
        self.head_files = {}  # provenance of the setup's head files (origin "model" | "source", sha256); {} = none read
        src_key = HEAD_SOURCES.get(family) or (D3_HEAD_SOURCES.get(self.name) if family == "d3" else None)
        src = HF.source(src_key) if src_key else None
        if family == "mammoth":
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(model_dir)
        elif family == "d3":
            from transformers import AutoTokenizer
            self._d3 = d3_contract
            if src is None:  # a d3 checkpoint that is not a round-2 start: its own files, unchanged
                cfg = json.loads((Path(model_dir) / "decision_config.json").read_text())
            else:            # WeMM-JEV setup: decision_config.json + readout.safetensors are head files
                cfg, engine_kw = self._d3_head_files(model_dir, src, head_dir)
            self._tok, self._codes = AutoTokenizer.from_pretrained(model_dir), cfg["codes"]
            if cfg.get("readout_dtype", "float32") == "float32":
                os.environ.setdefault("PPLX_READOUT_FP32", "1")  # author runtime: hidden.float() @ readout.T in fp32
        elif family == "qwen38":
            from transformers import AutoTokenizer
            self._d3 = d3_contract
            # ValueError: not the stock layout (trained readout present, tied head, other dims); accept_finetunes=True: any servable
            # Qwen 3.8 27B line checkpoint of the three head classes, scored in this template (native readout files ignored)
            if accept_finetunes:
                plan = stock_qwen.plan_checkpoint(model_dir, accept_finetunes=True)
            else:  # the reviewed stock path, unchanged: check_model_dir decides, then only the (stock) layout is located
                stock_qwen.check_model_dir(model_dir)
                plan = stock_qwen.plan_checkpoint(model_dir, accept_finetunes=False, check_text=False)
            self.checkpoint_plan = plan
            if plan["ignored"]:
                print(f"qwen38 template: {plan['class']} head={plan['head']} weights={plan['weights']}; ignored (native contract not "
                      f"served, no repository code run): {', '.join(plan['ignored'])}", flush=True)
            self._tok = AutoTokenizer.from_pretrained(model_dir)
            self._codes, code_ids = d3_contract.answer_codes(self._tok)  # the 255 codes that stay one token after the assistant turn
            engine_kw = {"causal": True, "decision_cfg": stock_qwen.engine_config(code_ids, plan=plan)}
        elif family == "jeffan27":  # tattrongvu/Jeffan-27B-1211: noncausal full attention, LM-head code rows, T=1, one read
            from transformers import AutoTokenizer
            dm = self._json_head_file(model_dir, src, "dm_config.json", head_dir, qwen_natives.jeffan27_check_dm)
            qwen_natives.jeffan27_check(model_dir, dm=dm)
            self._tmpl = qwen_natives.Jeffan27Template(AutoTokenizer.from_pretrained(model_dir), self.max_input_tokens)
            engine_kw = {"decision_cfg": self._tmpl.head()}
        elif family == "cerno":  # apertixai/cerno-27b-v1.1: causal, FP8 as stored, decider prompt, bf16 label logits top-300, T
            from transformers import AutoTokenizer
            dec = self._json_head_file(model_dir, src, "decider_config.json", head_dir, qwen_natives.cerno_check_decider)
            cfg = qwen_natives.cerno_check(model_dir, cfg=dec)
            self._tmpl = qwen_natives.CernoTemplate(AutoTokenizer.from_pretrained(model_dir), cfg,
                                                    max_model_len=self.max_input_tokens + 1)
            engine_kw = {"causal": True, "decision_cfg": self._tmpl.head()}
        elif family == "d3u":  # vllm-sr/d3-ultra: d3 contract + header-v1 + temperature_by_questions, prefix_bidir, fp32 readout
            from transformers import AutoTokenizer
            self._d3 = d3_contract
            cfg, engine_kw = self._d3_head_files(model_dir, src, head_dir)
            self._tok = AutoTokenizer.from_pretrained(model_dir)
            try:
                self._tmpl = qwen_natives.D3UTemplate(self._tok, cfg)
            except ValueError as exc:
                raise HF.IncompatibleSetup(f"{self.head_files['decision_config.json']['path']} "
                                           f"({self.head_files['decision_config.json']['origin']}): {exc}") from exc
            self._codes = cfg["codes"]
            if cfg.get("readout_dtype", "float32") == "float32":
                os.environ.setdefault("PPLX_READOUT_FP32", "1")
        elif family == "reax1":
            self._init_reax1(model_dir)
        else:
            self._prompter = self._pp.Prompter(model_dir)
        self._pin_fla()
        self.engine = self._pp.PplxEngine(model_dir, device=device, linear_mode=linear, compile=compile,
                                          fp8_skip=tuple(x for x in fp8_skip.split(",") if x), gva_native=gva,
                                          nvfp4_groups=tuple(g for g in nvfp4.split(",") if g), nvfp4_scales=nvfp4_scales or None,
                                          **engine_kw)
        self._device = device
        self.steps = 0
        self.prefix_bidir = bool(getattr(self.engine, "prefix_bidir", False))
        if shared_until is not None:
            self.engine.shared_until = shared_until
        if shared_mixq is not None:
            self.engine.shared_mixq = bool(shared_mixq)
        if shared_state or shared_group:
            if not self.prefix_bidir:
                raise ValueError("shared_state / shared_group need a prefix_bidir checkpoint (vllm-sr/d3-turbo): the sharing "
                                 "is exact only when the state block attends to itself")
            self.shared, self.shared_group, self.shared_min = bool(shared_state), bool(shared_group), shared_min
            if self.shared:
                print(f"state-once mode: until layer {self.engine.shared_until} of {self.engine.n_layers}, "
                      f"state rows see {'all questions' if self.engine.shared_mixq else 'the state only'}", flush=True)
        if warm_steps:
            self.warmup(warm_steps)

    def _pin_fla(self):
        """jeffan27 / cerno: fix fla's autotuned l2norm kernel before the engine runs its first kernel (every other family unchanged)."""
        self.fla_pin = self._pp.pin_fla_autotune() if self.family in FLA_PIN_FAMILIES else None
        if self.fla_pin:
            print(f"fla l2norm autotune pinned: BT={self.fla_pin[0]} num_warps={self.fla_pin[1]}", flush=True)

    def _json_head_file(self, model_dir, src, name, head_dir, check):
        """A JSON head file of the setup (scored dir, else the source's pinned file); check(dict) raises ValueError when it
        does not fit the setup -> IncompatibleSetup."""
        hf = src.resolve(model_dir, name, head_dir=head_dir)
        self.head_files[name] = hf.record()
        value = HF.load_json_object(hf)
        try:
            check(value)
        except (ValueError, TypeError, KeyError) as exc:
            HF.refuse(hf, str(exc))
        return value

    def _d3_head_files(self, model_dir, src, head_dir):
        """decision_config.json + readout.safetensors of a d3 setup (d3-ultra, WeMM-JEV): each from the scored dir, else the
        source's pinned file; the readout must be one 'weight' [len(codes), hidden_size] in an allowed dtype (rules 2.4).
        -> (decision config, PplxEngine kwargs that hand both files to the engine)."""
        attention = qwen_natives.D3_HEAD_ATTENTION[src.key]
        cfg = self._json_head_file(model_dir, src, "decision_config.json", head_dir,
                                   lambda dc: qwen_natives.check_d3_decision_config(dc, attention))
        ro = src.resolve(model_dir, "readout.safetensors", head_dir=head_dir)
        self.head_files["readout.safetensors"] = ro.record()
        config = json.loads((Path(model_dir) / "config.json").read_text())
        HF.check_readout(ro, len(cfg["codes"]), int(config.get("text_config", config)["hidden_size"]))
        return cfg, {"decision_cfg": cfg, "readout_path": ro.path}

    def _init_reax1(self, model_dir):
        """decisionmodels/reax-1: pplx-decider v1.2 joint protocol v3. Tokenisation is the author's own Encoder (identical
        prompts and validation); the production node runs it with `--v12-split single` (one sequence per question, the
        gateway fans multi-question requests out), which is what the one-question-per-call contract does as well."""
        mdir = Path(model_dir)
        sys.path.insert(0, str(mdir / "source" / "src"))
        from pplx_decider.protocol import PROTOCOL, Encoder, LengthError, RequestError
        from transformers import AutoProcessor
        joint = json.loads((mdir / "joint_config.json").read_text())
        assert joint == PROTOCOL, f"joint_config.json does not match the author's PROTOCOL: {joint} != {PROTOCOL}"
        codes = json.loads((mdir / "decision_config.json").read_text())["codes"]
        self._encoder = Encoder(AutoProcessor.from_pretrained(model_dir), codes)
        self._v12_errors = (LengthError, RequestError)
        assert self.max_input_tokens <= self.max_batch_tokens, "max_input_tokens must fit one step (budget)"

    # ---------------------------------------------------------------- Backend API
    def options(self, question):
        if self.family in ("jeffan27", "cerno"):
            return self._tmpl.options(question)
        if self.family == "mammoth":
            return list(qev_contract.normalize_question(question).keys)
        if self.family in _D3_CONTRACT:
            return list(self._d3.normalize_question(question).keys)
        return list(self._pp.options(question)[0])

    @property
    def encode_request(self):
        """The unified request-level hook (backends/base.py RequestLevel) for cerno / d3u only (their prompt or temperature
        depends on the whole request); None for every other family, so serve.py keeps their per-question path unchanged."""
        return self._request_plan if self.family in REQUEST_LEVEL_FAMILIES else None

    def _request_plan(self, state, questions, *, header_questions=None):
        """RequestPlan: one item per question (the rows of encode_rows, request order); combine maps results back by order."""
        rows = self.encode_rows(state, questions, header_questions=header_questions)
        keys = list(rows)
        return RequestPlan([rows[k] for k in keys], lambda results: dict(zip(keys, results)))

    def encode_rows(self, state, questions, *, header_questions=None):
        """{qid: Encoded} for a whole request: cerno (read-twice rule over the request) and d3u (header-v1 + per-request
        temperature); other families encode question by question."""
        if self.family == "cerno":
            rows, _ = self._tmpl.encode_request(state, questions)
            out = {k: Encoded(ids, len(ids), n) for k, (ids, n) in rows.items()}
        elif self.family == "d3u":
            rows, info = self._tmpl.encode_request(state, questions, header_questions=header_questions)
            out = {k: Encoded(ids, len(ids), n, sb if self.prefix_bidir else None, info["temperature"]) for k, (ids, n, sb) in rows.items()}
        else:
            return {k: self.encode(state, q) for k, q in questions.items()}
        for e in out.values():
            if e.n_tokens > self.max_input_tokens:
                raise ValueError(f"maximum context length exceeded: {e.n_tokens} > {self.max_input_tokens} tokens")
        return out

    def encode(self, state, question):
        aux = None
        if self.family in ("cerno", "d3u"):  # one-question request
            return self.encode_rows(state, {"q": question})["q"]
        if self.family == "jeffan27":
            ids, n_opt = self._tmpl.encode(state, question)
            if len(ids) > self.max_input_tokens:
                raise ValueError(f"maximum context length exceeded: {len(ids)} > {self.max_input_tokens} tokens")
            return Encoded(ids, len(ids), n_opt)
        if self.family == "mammoth":
            n = qev_contract.normalize_question(question)
            full, aux = qev_contract.encode_request(self._tok, state, [n])
            ids, n_opt = full[0], len(n.keys)
        elif self.family in _D3_CONTRACT:
            n = self._d3.normalize_question(question)  # ValueError with the reason
            text = self._d3.render(self._tok, state, n.rendered, self._codes)
            if self.prefix_bidir:
                ids, aux = self._d3.encode_split(self._tok, text, state)
            else:
                ids = self._tok(text, add_special_tokens=False)["input_ids"]
            n_opt = len(n.keys)
        elif self.family == "reax1":
            return self._encode_reax1(state, question)
        else:
            validate_pplx_question(question)
            ids, n_opt = self._prompter.ids(state, question)
        if len(ids) > self.max_input_tokens:
            raise ValueError(f"maximum context length exceeded: {len(ids)} > {self.max_input_tokens} tokens")
        return Encoded(ids, len(ids), n_opt, aux)

    def _encode_reax1(self, state, question):
        if not isinstance(question, dict) or question.get("type") not in ("choice", "score", "noul"):
            raise ValueError("each question needs type choice|score|noul")
        try:
            chunks = self._encoder.plan({"state": state, "questions": {"q": question}}, self.max_input_tokens)
        except self._v12_errors[0] as exc:  # over-long single question: the engine's 422 context_length
            raise ValueError(f"maximum context length exceeded: {exc}") from None
        except self._v12_errors[1] as exc:
            raise ValueError(str(exc)) from None
        if len(chunks) != 1:  # one question cannot be split
            raise ValueError("maximum context length exceeded: the question needs more than one sequence")
        c = chunks[0]
        return Encoded(c.input_ids.tolist(), int(c.length), int(c.counts[0]), int(c.markers[0]))

    def run(self, batch):
        import torch
        if self.max_batch_items and len(batch) > self.max_batch_items:
            raise ValueError(f"{self.name}: {len(batch)} decisions in one step, this backend serves at most {self.max_batch_items} "
                             "(qwen38: one request at a time; pass max_batch_items=0 only for a research arm)")
        if self.family == "reax1":
            ids = torch.tensor([t for e in batch for t in e.payload], device=self._device)
            logits = self.engine.forward_marked(ids, [len(e.payload) for e in batch], [[e.aux] for e in batch])
            self.steps += 1
            return self.engine.probs(logits, [e.n_options for e in batch])
        if self.shared:
            return self._run_shared(batch)
        ids = torch.tensor([t for e in batch for t in e.payload], device=self._device)
        states = [e.aux for e in batch] if self.prefix_bidir else None
        logits = self.engine.forward(ids, [len(e.payload) for e in batch], states)
        self.steps += 1
        return self._probs(logits, [e.n_options for e in batch], self._temps(batch, range(len(batch))))

    # ---------------------------------------------------------------- d3-turbo: state-once routing
    def plan_shared(self, batch):
        """Split a step into (plain, groups) the way the production d3-turbo node does (engine/server.py of 75d0659).

        groups: [(prefix_ids, [(suffix_ids, batch_index), ...]), ...] for PplxEngine.forward_groups; plain: batch indices that
        cannot use the shared path (state block shorter than the 3-token conv window) and run through forward().
        With shared_group, queued calls whose first `shared_min` tokens AND state-block length agree are merged into one
        group when their common prefix covers exactly the state block (>= shared_min tokens); every other single decision
        becomes a group with one suffix, so the answer does not depend on sibling co-arrival."""
        items = [(e.payload, e.aux, i) for i, e in enumerate(batch)]
        singles, merged = [], []
        if self.shared_group:
            buckets = {}
            for it in items:
                if len(it[0]) <= self.shared_min:
                    singles.append(it)
                else:
                    buckets.setdefault((tuple(it[0][:self.shared_min]), it[1]), []).append(it)
            for its in buckets.values():
                if len(its) < 2:
                    singles += its
                    continue
                seqs = [x[0] for x in its]
                m = min(map(len, seqs)) - 1
                k = 0
                while k < m and all(x[k] == seqs[0][k] for x in seqs):
                    k += 1
                sb = its[0][1]
                k = sb if k >= sb else 0  # the shared prefix is exactly the (token-identical) state block
                if k < self.shared_min:
                    singles += its
                else:
                    merged.append((seqs[0][:k], [(x[0][k:], x[2]) for x in its]))
        else:
            singles = items
        conv, plain = [], []
        for ids, sb, i in singles:
            if sb is not None and 3 <= sb <= len(ids) - 1:  # forward_groups needs a prefix >= the conv window (3)
                conv.append((ids[:sb], [(ids[sb:], i)]))
            else:
                plain.append(i)
        return plain, conv + merged

    def _run_shared(self, batch):
        import torch
        out = [None] * len(batch)
        plain, groups = self.plan_shared(batch)
        if plain:
            ids = torch.tensor([t for i in plain for t in batch[i].payload], device=self._device)
            logits = self.engine.forward(ids, [len(batch[i].payload) for i in plain], [batch[i].aux for i in plain])
            for i, p in zip(plain, self._probs(logits, [batch[i].n_options for i in plain], self._temps(batch, plain))):
                out[i] = p
        if groups:
            order = [i for _, ss in groups for _, i in ss]
            logits = self.engine.forward_groups([(p, [s for s, _ in ss]) for p, ss in groups])
            for i, p in zip(order, self._probs(logits, [batch[i].n_options for i in order], self._temps(batch, order))):
                out[i] = p
        self.steps += 1
        return out

    def _probs(self, logits, counts, temps):
        """engine.probs; per-item temperatures only when an item carries one (d3u), else the unchanged two-argument call."""
        return self.engine.probs(logits, counts) if temps is None else self.engine.probs(logits, counts, temps)

    @staticmethod
    def _temps(batch, idx):
        t = [batch[i].temperature for i in idx]
        return t if any(v is not None for v in t) else None

    # ---------------------------------------------------------------- family answer shapes (/v1/systemone)
    def answer(self, question, probs):
        if self.family == "jeffan27":
            return qwen_natives.jeffan27_answer(question, probs)
        if self.family == "cerno":
            return self._tmpl.answer(question, probs)
        if self.family == "mammoth":
            return qev_contract.product_answer(qev_contract.normalize_question(question), probs)
        if self.family in _D3_CONTRACT:
            return self._d3.product_answer(self._d3.normalize_question(question), probs)
        a = self._pp.answer(question, probs)
        if question["type"] == "noul":
            a["probabilities"] = {"false": 1.0 - a["noul"], "true": a["noul"]}
        return a

    # ---------------------------------------------------------------- warm-up
    def _enc(self, n, n_opt=2):
        """Synthetic step item of n tokens (ids discarded); d3-turbo needs a state block, the marker is the last token."""
        if self.family == "reax1":
            return Encoded([1] * n, n, n_opt, n - 1)
        return Encoded([1] * n, n, n_opt, max(1, n // 2) if self.prefix_bidir else None)

    def warmup(self, steps=200):
        """Trigger every torch.compile specialisation / Triton autotune before serving (first requests of each new batch
        shape otherwise stall the GPU loop for seconds). Synthetic token ids; results discarded."""
        cap = min(self.max_input_tokens, 8192)

        def go(lens, n_opt=2):
            lens = [min(n, cap) for n in lens]
            while (sum(lens) > self.max_batch_tokens or (self.max_batch_items and len(lens) > self.max_batch_items)) and len(lens) > 1:
                lens.pop()
            self.run([self._enc(n, n_opt) for n in lens])

        shapes = [[n] for n in (17, 64, 300, 700, 1500, 3000, 6000, 8192)]
        shapes += [[300] * k for k in (2, 3, 4, 5, 7, 8, 12, 16, 24, 32)]
        shapes += [[700] * 11 + [64], [4000, 4000, 4000, 4000], [2000] * 8, [8192, 8000], [500] * 32, [16000]]
        for _ in range(2):
            for lens in shapes:
                go(lens)
        rng = random.Random(7)
        for _ in range(steps):
            lens, n = [], rng.choice([1, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 40])
            for _ in range(n):
                length = int(min(cap, max(16, rng.lognormvariate(6.3, 0.8))))
                if sum(lens) + length > self.max_batch_tokens:
                    break
                lens.append(length)
            go(lens or [64], rng.randint(2, 12))
        if self.shared:
            self._warmup_shared(steps, rng, cap)

    def _warmup_shared(self, steps, rng, cap):
        """The shared-state kernels as the production node warms them: a deterministic sweep over every step-size bucket
        (fla's conv kernel specialises and re-autotunes per 1024-token bucket of the step; a size first seen while serving
        stalls the GPU loop for tens of seconds), then random steps of shared groups (long prefix + short suffixes)."""
        eng, budget = self.engine, self.max_batch_tokens
        full = eng.shared_until < eng.n_layers
        for T in range(512, budget + 1, 512):
            for n_seq in (1, 3, 9):
                lens = [max(16, T // n_seq)] * n_seq
                if max(lens) > cap:
                    continue
                self.run([self._enc(n) for n in lens])
                if n_seq > 1:  # one shared group of this full size: prefix + n_seq suffixes
                    P = T // n_seq - 40 if full else T - 40 * n_seq
                    if P < 64:
                        continue
                    self._warm_groups([([1] * P, [([1] * 40, 2)] * n_seq)])
        for _ in range(max(40, steps // 2)):
            groups, tot = [], 0
            for _ in range(rng.choice([1, 2, 3, 4, 6, 8, 12])):
                P = int(min(cap - 600, max(64, rng.lognormvariate(6.8, 0.8))))
                subs = [([1] * int(max(8, rng.lognormvariate(4.5, 0.7))), rng.randint(2, 12))
                        for _ in range(rng.choice([1, 2, 3, 5, 8, 12, 32, 64]))]
                n = (P * len(subs) if full else P) + sum(len(s) for s, _ in subs)
                if tot + n > budget:
                    break
                groups.append(([1] * P, subs))
                tot += n
            if groups:
                self._warm_groups(groups)

    def _warm_groups(self, groups):
        logits = self.engine.forward_groups([(p, [s for s, _ in ss]) for p, ss in groups])
        self.engine.probs(logits, [n for _, ss in groups for _, n in ss])
        self.steps += 1


def validate_pplx_question(question):
    """Same checks as the legacy server (engine/server.py validate) for one question; raises ValueError."""
    if not isinstance(question, dict) or question.get("type") not in ("choice", "score", "noul"):
        raise ValueError("each question needs type choice|score|noul")
    crit = question.get("criteria")
    if question["type"] == "choice" and (not isinstance(crit, dict) or not 1 <= len(crit) <= 255):
        raise ValueError("choice questions take 1 to 255 options per choice")
    if question["type"] == "score" and (not isinstance(crit, list) or not 2 <= len(crit) <= 10):
        raise ValueError("a score takes 2 to 10 levels")
