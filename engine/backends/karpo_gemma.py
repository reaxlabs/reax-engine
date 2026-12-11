# SPDX-License-Identifier: MIT
"""Native torch backend of the karpo family: MachinePulseAI/karpo-decision-31B ("karpo-blocks-v1", engine/karpo_contract.py).

Why not vLLM: karpo's global layers attend BIDIRECTIONALLY over the request text and a multi-question request is a shared
block plus branches that must not see each other (the author's families/gemma/packed.py). vLLM's Gemma-4 runs text causally
(use_bidirectional_attention = "vision" only), so the readout would be read in the wrong setup. This backend runs the
Transformers Gemma-4 text stack (Gemma4TextModel, its own modules and weights, attn sdpa) with explicit per-layer-type
attention masks that encode the author's rule:

  sliding layers  visible(seg_q, seg_k) and 0 <= pos_q - pos_k <= sliding_window - 1
  global layers   visible(seg_q, seg_k)                       (attention "bidirectional"; causal checkpoints add pos_k <= pos_q)
  visible         the shared block sees itself, a branch sees the shared block and itself, nothing crosses sequences

then reads the final-normed hidden state at each branch's last token in float32 against readout.safetensors, soft-capped at
final_logit_softcapping (30), restricted to the question's options, divided by the decision_config temperature, softmax
(the author's decider.py / model/readout.py). The author's kernel choices (flash/cuDNN varlen, last layer at the markers only,
fused norms) are numerically equivalent re-orderings of the same computation; they are not reproduced bit for bit.

Requests: a single-question request (every /internal/v1/decide call, every P300 item) is one block. A multi-question
/v1/systemone request goes through `encode_request` (serve.py's one request-level hook) and is laid out as the author's
shared block + branches, split into parts that each repeat the shared block when longer than max_input_tokens.
Images are refused (text-only template; the checkpoint's vision tower is not loaded).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .. import head_files as HF
from .. import karpo_contract as K
from .base import Encoded, RequestPlan

READOUT_FILE = "readout.safetensors"
CONFIG_FILE = "decision_config.json"
# RULES v2.5 4.2: head files come from the SCORED model's dir; absent there, from the setup's source model (pinned below =
# manifests/karpo-decision-31b-b8e6fd74.sha256, given as head_dir / $REAX_HEAD_DIR); anything else: "incompatible setup"
SOURCE_SPEC = "MachinePulseAI/karpo-decision-31B@b8e6fd7463cea8662c556d6257955d7ef9c10d19"
SOURCE_SHA256 = {READOUT_FILE: "ccb630d849aed395b9a61cf72cd375cf6f91ccd133998df691cc7185aa82b90a",
                 CONFIG_FILE: "9a4502700d4aca2d277d177d45d886c5e7525c71e5c483bba77f115b4a7f13af"}
DTYPES = ("bf16", "fp32")


class KarpoGemmaBackend:
    kind = "native-gpu"
    family = K.FAMILY

    def __init__(self, model_dir, *, name="karpo-decision-31b", device="cuda", dtype="bf16", max_input_tokens=K.DEFAULT_MAX_LENGTH,
                 max_batch_tokens=32768, max_batch_items=8, attn="sdpa", tokenizer=None, codes_limit=None, head_dir=None,
                 source_sha256=SOURCE_SHA256):
        import torch
        from safetensors.torch import load_file
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}")
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())    # an explicit index for accelerate's device_map
        self.name, self.dir, self.device = name, Path(model_dir), dev
        self.dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        self.max_input_tokens, self.max_batch_tokens, self.max_batch_items = int(max_input_tokens), int(max_batch_tokens), int(max_batch_items)
        config = json.loads((self.dir / "config.json").read_text())
        if "auto_map" in config:
            raise ValueError(f"{self.dir}/config.json has auto_map (custom modeling code): the engine never runs remote code")
        if config.get("model_type") != "gemma4":
            raise ValueError(f"model_type={config.get('model_type')!r}: the karpo family reads Gemma-4 (gemma4) checkpoints")
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(self.dir))
        self.tok = tokenizer
        hf = {n: HF.resolve(self.dir, n, source_spec=SOURCE_SPEC, source_sha256=source_sha256, head_dir=head_dir)
              for n in (CONFIG_FILE, READOUT_FILE)}
        self.head_files = {n: h.record() for n, h in hf.items()}       # provenance (origin "model" | "source", sha256)
        try:
            self.cfg = K.check_decision_config(json.loads(hf[CONFIG_FILE].path.read_text()), tokenizer)
        except (ValueError, KeyError, TypeError) as exc:
            raise HF.IncompatibleSetup(f"{hf[CONFIG_FILE].path} ({hf[CONFIG_FILE].origin}): {exc}") from exc
        codes = self.cfg["codes"] if codes_limit is None else self.cfg["codes"][:codes_limit]
        self.layout = K.Layout(tokenizer, codes, self.cfg["marker"])
        if self.layout.labels != self.cfg["token_ids"][:len(codes)]:
            raise ValueError("the layout's option labels are not decision_config token_ids")
        self.pad_id = int(getattr(tokenizer, "pad_token_id", None) or 0)
        self.model = self._load_backbone(attn)
        text = self.model.config
        self.window = int(text.sliding_window)
        self.layer_types = list(text.layer_types)
        self.cap = text.final_logit_softcapping
        rdt = torch.float32 if self.cfg["readout_dtype"] == "float32" else torch.bfloat16
        tensors = load_file(str(hf[READOUT_FILE].path))
        if set(tensors) != {"weight"}:
            raise HF.IncompatibleSetup(f"{hf[READOUT_FILE].path} ({hf[READOUT_FILE].origin}) holds {sorted(tensors)[:4]}, not one 'weight'")
        weight = tensors["weight"]
        if tuple(weight.shape) != (len(self.cfg["codes"]), text.hidden_size) or weight.dtype != rdt:
            raise HF.IncompatibleSetup(
                f"readout {hf[READOUT_FILE].path} ({hf[READOUT_FILE].origin}) is {tuple(weight.shape)} {weight.dtype}, this model "
                f"needs ({len(self.cfg['codes'])}, {text.hidden_size}) {rdt} (decision_config readout_dtype {self.cfg['readout_dtype']})")
        self.readout = weight.to(device=self.device, dtype=rdt)
        self.steps = 0

    # ------------------------------------------------------------------------------------------------ loading
    def _load_backbone(self, attn):
        """Gemma4TextModel from the checkpoint's `language_model.*` tensors (karpo saves the Gemma4Model body: no `model.`
        prefix); the vision tower and its embedder are not loaded. Every text tensor must be found (missing keys refused)."""
        import torch
        from transformers import AutoConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
        text_cfg = AutoConfig.from_pretrained(str(self.dir)).get_text_config()
        if text_cfg.hidden_size_per_layer_input or text_cfg.num_kv_shared_layers or getattr(text_cfg, "enable_moe_block", False):
            raise ValueError("per-layer embeddings, shared key-value layers and expert blocks are not supported (the dense 31B only)")
        model, info = Gemma4TextModel.from_pretrained(
            str(self.dir), config=text_cfg, dtype=self.dtype, attn_implementation=attn, key_mapping={r"^language_model\.": ""},
            device_map={"": self.device}, output_loading_info=True)
        if info.get("missing_keys"):
            raise ValueError(f"text weights missing from the checkpoint: {sorted(info['missing_keys'])[:5]}")
        return model.eval().requires_grad_(False)

    # ------------------------------------------------------------------------------------------------ Backend API
    def options(self, question):
        return K.options(question)[0]

    def answer(self, question, probs):
        return K.answer(question, probs)

    def encode(self, state, question) -> Encoded:
        """One question = one block (segment 0). ValueError (RequestError / LengthError / ImagesNotSupported) -> 422."""
        (seq,) = self.layout.plan({"state": state, "questions": {"q": question}}, self.max_input_tokens)
        return Encoded(payload=seq, n_tokens=seq.length, n_options=seq.counts[0], aux=question["type"])

    def encode_request(self, state, questions: dict, *, header_questions: dict | None = None) -> RequestPlan:
        """The unified request-level hook (backends/base.py RequestLevel). One question: the per-question item `encode`
        (one block, the path of every P300 item and of the GPU parity run). Several questions (or a 1-question escalated
        subset of a multi-question request when header_questions has >1 entries): ONE item in the author's layout
        (shared block + one branch per question, `encode_block`), whose run() result is {question id: probs}."""
        multi_hdr = header_questions is not None and len(header_questions) > 1
        if len(questions) == 1 and not multi_hdr:
            (qid, q), = questions.items()
            return RequestPlan([self.encode(state, q)], lambda results: {qid: results[0]})
        return RequestPlan([self.encode_block(state, questions, header_questions=header_questions)], lambda results: results[0])

    def encode_block(self, state, questions: dict, *, header_questions: dict | None = None) -> Encoded:
        """A whole request (any number of questions) in the author's layout; run() returns {question id: probs} for it."""
        parts = self.layout.plan({"state": state, "questions": questions}, self.max_input_tokens, header_questions=header_questions)
        return Encoded(payload=parts, n_tokens=sum(p.length for p in parts), n_options=0,
                       aux={k: q["type"] for k, q in questions.items()})

    def plan_signature(self) -> tuple | None:
        """Exact tokenization/layout identity for safe PartPlan sharing across karpo-family stages.
        Hashes the effective tokenizer files in self.dir once and caches the tuple; returns None if files are absent."""
        cached = getattr(self, "_plan_sig_cache", False)
        if cached is not False:
            return cached
        import hashlib
        tok_files = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model",
                     "special_tokens_map.json", "added_tokens.json", "chat_template.jinja")
        digests = []
        for fn in tok_files:
            p = self.dir / fn
            if p.is_file():
                digests.append((fn, hashlib.sha256(p.read_bytes()).hexdigest()))
        if not digests:
            self._plan_sig_cache = None
            return None
        lay = self.layout
        sig = (self.family, self.max_input_tokens, tuple(digests),
               tuple(lay.prefix), tuple(lay.tail), tuple(lay.header), tuple(lay.item),
               tuple(lay.newline), tuple(lay.context), tuple(lay.question), tuple(lay.options),
               tuple(lay.open), tuple(lay.close), tuple(lay.labels), tuple(lay.specials))
        self._plan_sig_cache = sig
        return sig

    def slice_request_plan(self, prev_rplan: RequestPlan, sub_questions: dict) -> RequestPlan:
        """Zero-tokenization subset plan sliced from an earlier full karpo-family RequestPlan (preserves header & segments)."""
        if len(prev_rplan.items) != 1:
            raise ValueError("slice_request_plan expects a single-item RequestPlan")
        e = prev_rplan.items[0]
        seqs = e.payload if isinstance(e.payload, list) else [e.payload]
        keep = list(sub_questions)
        sliced = K.slice_sequences(seqs, keep, self.max_input_tokens)
        enc = Encoded(payload=sliced, n_tokens=sum(p.length for p in sliced), n_options=0,
                      aux={k: q["type"] for k, q in sub_questions.items()})
        return RequestPlan([enc], lambda results: results[0])

    def run(self, batch):
        """Option probabilities per item (single-question items), or {question id: probs} for encode_block items."""
        flat, owners = [], []
        for i, e in enumerate(batch):
            parts = e.payload if isinstance(e.payload, list) else [e.payload]
            for p in parts:
                flat.append(p)
                owners.append(i)
        logits = self.logits(flat)
        out = [dict() if isinstance(e.payload, list) else None for e in batch]
        for seq, owner, rows in zip(flat, owners, logits):
            e = batch[owner]
            for key, row in zip(seq.keys, rows):
                qtype = e.aux[key] if isinstance(e.aux, dict) else e.aux
                probs = self._softmax(row, qtype)
                if isinstance(out[owner], dict):
                    out[owner][key] = probs
                else:
                    out[owner] = probs
        return out

    def decide_request(self, state, questions: dict) -> dict:
        """The author's Decider.decide for one text request: {question id: answer}."""
        probs = self.run([self.encode_block(state, questions)])[0]
        return {k: K.answer(q, probs[k]) for k, q in questions.items()}

    def _softmax(self, row, qtype):
        import torch
        return (row / self.cfg["temperatures"][qtype]).softmax(-1).tolist()     # decider.py: logits / T, softmax (float32)

    # ------------------------------------------------------------------------------------------------ forward
    def groups(self, seqs):
        """Consecutive sequences per forward pass: padded tokens (items x longest) <= max_batch_tokens, <= max_batch_items."""
        out, cur, longest = [], [], 0
        for i, s in enumerate(seqs):
            new_longest = max(longest, s.length)
            if cur and (new_longest * (len(cur) + 1) > self.max_batch_tokens or len(cur) >= self.max_batch_items):
                out.append(cur)
                cur, new_longest = [], s.length
            cur.append(i)
            longest = new_longest
        if cur:
            out.append(cur)
        return out

    def masks(self, seqs, length):
        """Additive float masks {layer type: (B, 1, L, L)} (0 = attend, dtype min = blocked) and position ids (B, L)."""
        import torch
        B, dev = len(seqs), self.device
        pos = torch.zeros(B, length, dtype=torch.long)
        seg = torch.full((B, length), -1, dtype=torch.long)
        for b, s in enumerate(seqs):
            pos[b, :s.length] = torch.tensor(s.positions)
            seg[b, :s.length] = torch.tensor(s.segments)
        pos, seg = pos.to(dev), seg.to(dev)
        valid = seg >= 0
        sq, sk = seg[:, :, None], seg[:, None, :]
        vis = torch.where(sq == 0, sk == 0, (sk == 0) | (sk == sq)) & valid[:, :, None] & valid[:, None, :]
        d = pos[:, :, None] - pos[:, None, :]
        sliding = vis & (d >= 0) & (d <= self.window - 1)
        glob = vis if self.cfg["attention"] == "bidirectional" else vis & (d >= 0)
        eye = torch.eye(length, dtype=torch.bool, device=dev)[None] & ~valid[:, :, None]   # padding rows see themselves (no NaN)
        lo = torch.finfo(self.dtype).min
        to_add = lambda m: torch.where(m | eye, 0.0, lo).to(self.dtype)[:, None]  # noqa: E731
        return {K.SLIDING: to_add(sliding), K.GLOBAL: to_add(glob)}, pos

    def logits(self, seqs):
        """Per sequence, per question: float32 code logits over its options (soft-capped, before temperature), on CPU."""
        import torch
        out = [None] * len(seqs)
        with torch.inference_mode():
            for g in self.groups(seqs):
                part = [seqs[i] for i in g]
                L = max(s.length for s in part)
                ids = torch.full((len(part), L), self.pad_id, dtype=torch.long)
                for b, s in enumerate(part):
                    ids[b, :s.length] = torch.tensor(s.input_ids)
                masks, pos = self.masks(part, L)
                hidden = self.model(input_ids=ids.to(self.device), position_ids=pos, attention_mask=masks, use_cache=False).last_hidden_state
                rows = torch.tensor([b for b, s in enumerate(part) for _ in s.markers], device=self.device)
                cols = torch.tensor([m for s in part for m in s.markers], device=self.device)
                code = self.read(hidden[rows, cols]).cpu()
                self.steps += 1
                c = 0
                for b, i in enumerate(g):
                    s = part[b]
                    out[i] = [code[c + j, :n] for j, n in enumerate(s.counts)]
                    c += len(s.markers)
        return out

    def read(self, hidden):
        """model/readout.py Readout.forward: (hidden.to(weight dtype) @ weight.T).float(), then cap * tanh(x / cap)."""
        import torch
        x = (hidden.to(self.readout.dtype) @ self.readout.t()).float()
        return x if self.cap is None else self.cap * torch.tanh(x / self.cap)

    def close(self):
        pass
