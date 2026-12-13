# SPDX-License-Identifier: MIT
"""Fast karpo-family backend: the SAME layout, weights, precision and readout as `karpo_gemma.KarpoGemmaBackend` (the REAX 1.4 v1
reference path), with the forward pass run padding-free over packed varlen sequences instead of padded batches with dense
(B, 1, L, L) additive masks and SDPA's memory-efficient kernel.

What changes (speed only):
  * every sequence of a request is laid end to end in one pack (no padding rows, no O(L^2) mask tensors);
  * attention per karpo-blocks-v1 rule A through the karpo-decision package's packed layers (Apache-2.0,
    github.com/machinepulse-ai/karpo-decision, pinned in reax14/Dockerfile): sliding layers = one varlen flash call with window
    (1023, 0) over each virtual sequence's gathered keys (shared tail + own rows); global layers = per virtual sequence
    (cuDNN / memory-efficient), or ONE Triton call over all virtual sequences (`triton_attention`, sm_120, bidirectional only);
  * the last (global) layer is computed at the readout markers only (bidirectional checkpoints: identical maths, the other
    rows of the last layer are never read);
  * norms / rope / residual adds as fused compiled kernels (same float32 maths as Gemma4RMSNorm).

What does NOT change: tokens, positions, segments and markers come from `engine/karpo_contract.Layout` (the reference layout);
the decoder projections are the backend's own modules, so the reax14 `fp8` after-load swap (block-128 FP8Linear + reax13 GEMM)
applies unchanged; readout, soft cap, temperature and softmax are the reference code (`KarpoGemmaBackend.read` / `_softmax`).
The reordering of float operations moves probabilities by bf16 noise; GPU agreement vs the reference path is measured by
bench/hfdi_speed.py (argmax agreement, max |dp|), never assumed.
"""
from __future__ import annotations

from types import SimpleNamespace
from weakref import WeakValueDictionary

from .karpo_gemma import KarpoGemmaBackend


def load_text_cpu(model_dir, dtype, attn, standalone, names):
    """The Gemma4TextModel on the CPU from `model_dir` (stream_precision loads; the layers go to the GPU one at a time later).
    standalone: `model_dir` is a compressed-tensors NVFP4 checkpoint (`model.language_model.*` keys): every text tensor but
    the projection weights is read from it (the projections are NVFP4-packed there and are read by engine/nv4_ct.py; until
    they are replaced, transformers fills them with its init), and only projection weights may be missing."""
    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
    text_cfg = AutoConfig.from_pretrained(str(model_dir)).get_text_config()
    if standalone:
        if hasattr(text_cfg, "quantization_config"):        # transformers must not quantize: engine/nv4_ct.py reads the projections
            delattr(text_cfg, "quantization_config")
        keymap = {r"^model\.language_model\.": "", r"^language_model\.": ""}
    else:
        keymap = {r"^language_model\.": ""}
    model, info = Gemma4TextModel.from_pretrained(
        str(model_dir), config=text_cfg, dtype=dtype, attn_implementation=attn, key_mapping=keymap,
        device_map={"": "cpu"}, output_loading_info=True)
    missing = set(info.get("missing_keys") or ())
    if standalone:
        missing = {k for k in missing if not (k.startswith("layers.") and k.split(".")[-2] in names and k.endswith(".weight"))}
    if missing:
        raise ValueError(f"text weights missing from the checkpoint: {sorted(missing)[:5]}")
    return model.eval().requires_grad_(False)


class KarpoPackedBackend(KarpoGemmaBackend):
    """`KarpoGemmaBackend` with a packed varlen forward. Extra options:

    pack_tokens       max tokens per packed forward (default 65,536); a request above it is split into several packs
                      (a sequence is never split: the layout already bounds a sequence by max_input_tokens)
    triton_attention  global layers through karpo-decision's single Triton kernel (sm_120, bidirectional checkpoints)
    graphs            CUDA graphs (karpo-decision serve.graphs) for single-question sequences up to `graphs_max_tokens`
                      (default 8,192): padded to a 32-token bucket, the padding a separate sequence (it never reaches a
                      real row); captured by `finalize()` AFTER the precision swap (reax14_parts calls it after after_load)
    embed_host        memory only: the BF16 token-embedding table (262,144 x 5,376 = 2.6 GiB) moves to pinned host RAM in
                      `finalize()`; per pack its rows are gathered on the host, copied, and scaled on the GPU with the module's
                      own embed_scale (the same values: checked bit-for-bit against the GPU lookup before the move). With
                      graphs, the captured graphs start from a static embedding buffer instead of the lookup.
    """

    def __init__(self, model_dir, *, pack_tokens=65536, triton_attention=False, graphs=False, graphs_max_tokens=8192,
                 stream_precision=None, embed_host=False, embed_host_group=None, graph_pool=None, nvfp4_dir=None,
                 nvfp4_fused=False, nvfp4_gelu_fused=False, **kw):
        kw.pop("attn", None)
        # stream_precision ("fp8" | "fp8_rowwise"): load the BF16 checkpoint to host RAM and move it to the GPU one decoder layer at
        # a time, quantizing each layer on arrival, so a second 31B part loads next to a resident one (the BF16 copy never sits on
        # the GPU whole). Same quantization functions as the after-load swap; reax14_precision.after_load then skips the swap.
        # "nvfp4" | "nvfp4_mlp" (hfdi-speed-20261125, opt-in, an accuracy change): the projections come from a compressed-tensors
        # NVFP4 checkpoint of the SAME model (`nvfp4_dir`, relative to the part dir's parent; e.g. machinez/karpo-decision-31B-NVFP4):
        # W4A4 with its calibrated static activation global scales (engine/nv4_ct.py); "nvfp4_mlp" = MLP gate/up/down in NVFP4,
        # attention projections row-wise FP8. Everything else (embeddings, norms, readout) from the BF16 checkpoint as always;
        # each layer's unquantized norms are compared with the NVFP4 checkpoint's (identity) and each projection's dequantized
        # rows with the BF16 rows (relative error) at load.
        # "nvfp4_rtn": for a checkpoint WITHOUT a published NVFP4 (e.g. a karpo fine-tune): our own round-to-nearest NVFP4 of its
        # BF16 weights (llm-compressor's recipe: memoryless min-max, q/k/v and gate/up share a global scale) with the static
        # activation global scales of a same-architecture NVFP4 checkpoint (`nvfp4_dir`, e.g. karpo's); norms are not compared.
        if stream_precision not in (None, "fp8", "fp8_rowwise", "nvfp4", "nvfp4_mlp", "nvfp4_rtn"):
            raise ValueError("stream_precision must be fp8, fp8_rowwise, nvfp4, nvfp4_mlp or nvfp4_rtn")
        if stream_precision in ("nvfp4", "nvfp4_mlp", "nvfp4_rtn") and not nvfp4_dir:
            raise ValueError("stream_precision nvfp4 needs opts nvfp4_dir (compressed-tensors NVFP4 checkpoint)")
        self._nvfp4_dir = nvfp4_dir
        self._stream_precision, self.preloaded_precision, self.preload_record = stream_precision, None, {}
        super().__init__(model_dir, attn="sdpa", **kw)
        import torch
        from karpo_decision.families.gemma.packed import Packed
        self.pack_tokens = int(pack_tokens)
        # karpo's Packed wants a Gemma4Model-like body (`.language_model`); our backbone IS that Gemma4TextModel, so the
        # packed layers reference the very same modules (an after-load FP8 swap on self.model is seen by both paths).
        shim = SimpleNamespace(language_model=self.model, config=SimpleNamespace(image_token_id=None))
        self.packed = Packed(shim, self.cfg["attention"])
        self.packed.requires_grad_(False)
        if self.preloaded_precision == "fp8_rowwise":
            from karpo_decision.serve import fp8 as KF
            self.packed.norm_input, self.packed.mlp = KF.norm, KF.mlp     # quantize each activation once, fused
        self.nvfp4_fused = bool(nvfp4_fused)
        self.nvfp4_gelu_fused = bool(nvfp4_gelu_fused)
        if (self.nvfp4_fused or self.nvfp4_gelu_fused) and self.preloaded_precision == "nvfp4":
            fused_rec = _install_nvfp4_fused_hooks(self.packed, self.model,
                                                   share_quant=self.nvfp4_fused,
                                                   fuse_gelu=self.nvfp4_gelu_fused)
            self.preload_record["nvfp4_fused"] = fused_rec
        self.triton_attention = bool(triton_attention)
        if self.triton_attention:
            if self.cfg["attention"] != "bidirectional":
                raise ValueError("triton_attention reads bidirectional checkpoints only")
            from karpo_decision.families.gemma import triton_attention as TA
            TA.enable(self.packed, self.max_input_tokens)
        self._torch = torch
        self.graphs_opt, self.graphs_max_tokens, self.graphs = bool(graphs), int(graphs_max_tokens), None
        self.embed_host, self.embed_host_group, self._host_w = bool(embed_host), embed_host_group, None
        # graph_pool (name): parts that never run concurrently (one reax14 stream group) capture into ONE shared CUDA-graph
        # memory pool; the graphs' inputs/outputs live outside the pool, so nothing in it outlives a replay
        self.graph_pool = graph_pool
        self.kernel = "packed" + ("+triton-global" if self.triton_attention else "") + ("+graphs" if self.graphs_opt else "")

    def _load_backbone(self, attn):
        if not self._stream_precision:
            return super()._load_backbone(attn)
        import time
        import torch
        t = time.perf_counter()
        names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        # standalone NVFP4 (nvfp4_dir = the part's own dir, e.g. "part-karpo" for dir "part-karpo"): the compressed-tensors checkpoint is the only source.
        # Its non-projection text tensors (embeddings, norms, layer scalars) are read from it; they are byte-identical to the
        # BF16 karpo checkpoint's (422/422 for machinez/karpo-decision-31B-NVFP4 @2ab6b034 vs MachinePulseAI @b8e6fd74), and
        # readout / decision_config / tokenizer are the same files, so the model state equals the two-checkpoint load.
        standalone = False
        if self._stream_precision in ("nvfp4", "nvfp4_mlp", "nvfp4_rtn"):
            from pathlib import Path
            nvd0 = Path(self._nvfp4_dir)
            nvd0 = nvd0 if nvd0.is_absolute() else (Path(self.dir).resolve().parent / nvd0)
            standalone = nvd0.resolve() == Path(self.dir).resolve()
            if standalone and self._stream_precision != "nvfp4":
                raise ValueError(f"stream_precision {self._stream_precision} needs the BF16 checkpoint: nvfp4_dir must be another dir")
        model = load_text_cpu(self.dir, self.dtype, attn, standalone, names)
        layers = model.layers
        model.layers = torch.nn.ModuleList()                  # everything but the layers first (embeddings, final norm, rope)
        model.to(self.device)
        model.layers = layers
        swapped = 0
        nv = None
        rtn = self._stream_precision == "nvfp4_rtn"
        if self._stream_precision in ("nvfp4", "nvfp4_mlp", "nvfp4_rtn"):
            from pathlib import Path
            try:
                from engine.nv4_ct import CtCheckpoint, Nvfp4Linear, rtn_ct, FUSED_GROUPS
            except ImportError:
                from ..nv4_ct import CtCheckpoint, Nvfp4Linear, rtn_ct, FUSED_GROUPS
            nvd = Path(self._nvfp4_dir)
            nvd = nvd if nvd.is_absolute() else (Path(self.dir).resolve().parent / nvd)
            nv = CtCheckpoint(nvd)
            nv_names = names if self._stream_precision in ("nvfp4", "nvfp4_rtn") else ("gate_proj", "up_proj", "down_proj")
            nv_rec = {"nvfp4_dir": str(nvd), "nvfp4_linears": 0, "fp8_linears": 0, "norms_compared": 0, "norms_equal": 0,
                      "rel_err_max": 0.0, "rel_err_sum": 0.0, "standalone": standalone}
        for i, layer in enumerate(layers):
            layer.to(self.device)
            if nv is not None:
                from karpo_decision.serve.fp8 import Fp8Linear
                fused_amax = {}
                if rtn:                       # one global amax per fused group present in this layer (global layers: no v_proj)
                    for pname, parent in layer.named_modules():
                        for grp in FUSED_GROUPS:
                            ws = [getattr(parent, n).weight for n in grp if isinstance(getattr(parent, n, None), torch.nn.Linear)]
                            if ws:
                                a = torch.stack([w.float().abs().amax() for w in ws]).amax()
                                for n in grp:
                                    fused_amax[(pname, n)] = a
                for mname, mod in ([] if (rtn or standalone) else layer.named_modules()):
                    if mname.endswith("norm") or mname.endswith("layernorm"):
                        key = f"{mname}.weight"
                        if getattr(mod, "weight", None) is not None and nv.has(f"{nv.prefix}layers.{i}.{key}"):
                            nv_rec["norms_compared"] += 1
                            nv_rec["norms_equal"] += int(torch.equal(nv.tensor(i, key).to(mod.weight.dtype), mod.weight.cpu()))
                for pname, parent in list(layer.named_modules()):
                    for name, child in list(parent.named_children()):
                        if name not in names or not isinstance(child, torch.nn.Linear):
                            continue
                        if name in nv_names:
                            path = f"{pname}.{name}" if pname else name
                            if rtn:
                                pk, sc, wgs = rtn_ct(child.weight, fused_amax.get((pname, name)))
                                new = Nvfp4Linear(pk, sc, wgs, nv.tensor(i, f"{path}.input_global_scale"), self.device)
                                del pk, sc
                            else:
                                new = nv.linear(i, path, self.device)
                            if standalone:            # no BF16 rows to compare with (the dense weight was never loaded)
                                rel = 0.0
                            else:
                                ref = child.weight[:256].float()
                                rel = float((new.dequant(256) - ref).norm() / ref.norm().clamp(min=1e-30))
                            nv_rec["rel_err_max"] = max(nv_rec["rel_err_max"], rel)
                            nv_rec["rel_err_sum"] += rel
                            if rel > 0.25:
                                raise RuntimeError(f"nvfp4: layer {i} {pname}.{name} relative error {rel:.3f} vs the BF16 "
                                                   "weights: not a quantization of this checkpoint")
                            nv_rec["nvfp4_linears"] += 1
                        else:
                            new = Fp8Linear(child)
                            nv_rec["fp8_linears"] += 1
                        setattr(parent, name, new)
                        swapped += 1
            elif self._stream_precision == "fp8":
                import reax14_precision as P
                swapped += P.swap_fp8(layer, names, precompile=(i == len(layers) - 1))["swapped_linears"]
            else:
                from karpo_decision.serve.fp8 import Fp8Linear
                for parent in list(layer.modules()):
                    for name, child in list(parent.named_children()):
                        if name in names and isinstance(child, torch.nn.Linear):
                            setattr(parent, name, Fp8Linear(child))
                            swapped += 1
            torch.cuda.empty_cache()
        extra = {}
        if nv is not None:
            if not (rtn or standalone) and (nv_rec["norms_compared"] == 0 or nv_rec["norms_equal"] != nv_rec["norms_compared"]):
                raise RuntimeError(f"nvfp4: the NVFP4 checkpoint's norms differ from this checkpoint's ({nv_rec}): another model")
            nv_rec["rel_err_mean"] = nv_rec.pop("rel_err_sum") / max(1, nv_rec["nvfp4_linears"])
            extra = nv_rec
        self.preloaded_precision = "nvfp4" if nv is not None else self._stream_precision
        self.preload_record = {**extra, "swapped_linears": swapped, "streamed_from_host": True, "precision": self._stream_precision,
                               "load_s": round(time.perf_counter() - t, 1), "allocated_after": torch.cuda.memory_allocated()}
        return model

    def quantize_rowwise(self) -> dict:
        """karpo-decision serve.fp8.quantize on the packed layers (precision fp8_rowwise); before finalize()/graphs."""
        torch = self._torch
        from karpo_decision.serve import fp8 as KF
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        n = KF.quantize(self.packed)
        torch.cuda.synchronize()
        if n == 0:
            raise RuntimeError("fp8_rowwise swapped nothing")
        return {"swapped_linears": n, "format": "e4m3 rowwise weights (per output feature), per-row activations fused into "
                "norm / gelu, torch._scaled_mm", "allocated_before": before, "allocated_after": torch.cuda.memory_allocated()}

    def finalize(self) -> dict:
        """Capture the CUDA graphs (if asked) once the weights are in their final precision; {} otherwise."""
        if self.graphs is not None or self._host_w is not None:
            return {}
        if not self.graphs_opt:
            return self._move_embed_to_host() if self.embed_host else {}
        import time
        torch = self._torch
        from karpo_decision.serve import graphs as G
        t = time.perf_counter()
        warm = self.layout.plan({"state": "warm-up", "questions": {"q": {"type": "noul", "instructions": "Is it a warm-up?"}}},
                                self.max_input_tokens)
        self.logits(warm)                                    # fused kernels compile on the plain path first
        cls = _host_embed_graphs(G) if self.embed_host else G.Graphs
        g = cls(self.packed, min(self.graphs_max_tokens, self.max_input_tokens))
        with torch.cuda.device(self.device):
            if self.graph_pool:
                pool = _GRAPH_POOLS.setdefault(self.graph_pool, torch.cuda.graph_pool_handle())
                for size in range(g.max_tokens // G.STEP * G.STEP, 0, -G.STEP):     # = Graphs.capture_all, shared pool
                    g.capture(size, pool)
            else:
                g.capture_all()
        self.graphs = g
        rec = self._move_embed_to_host() if self.embed_host else {}
        self.logits(warm)
        torch.cuda.synchronize()
        return {"graphs_buckets": len(g.graphs), "graphs_max_tokens": g.max_tokens, "capture_s": round(time.perf_counter() - t, 1),
                **rec, "reserved_after_bytes": torch.cuda.memory_reserved()}

    # ------------------------------------------------------------------------------------------------ host embeddings
    def _host_embed(self, ids):
        """(1, T, hidden) scaled embeddings of `ids` from the host table (engine/host_embed.py: zero-copy device gather, or
        host gather + copy where that is refused), scaled on the GPU with the module's own embed_scale."""
        return _scaled(self.model.embed_tokens, self._host_w.lookup(ids))[None]

    def _move_embed_to_host(self) -> dict:
        """Move the table to pinned host RAM after a bit-for-bit probe of the host path against the GPU lookup."""
        torch = self._torch
        emb = self.model.embed_tokens
        w = emb.weight
        gen = torch.Generator().manual_seed(20261125)
        probe = torch.randint(0, w.shape[0], (4096,), generator=gen).to(self.device)
        with torch.inference_mode():
            ref = self.packed.embed(probe)
            try:
                from engine.host_embed import HostTable
            except ImportError:
                from ..host_embed import HostTable
            shared_hit = False
            saved_ram_bytes = 0
            pool_key = (self.embed_host_group, str(self.device)) if self.embed_host_group else None
            cand_table = _HOST_EMBED_POOLS.get(pool_key) if pool_key else None
            if cand_table is not None:
                cand_rec = cand_table.probe_record
                w_cpu = w.detach().to("cpu")
                if (w_cpu.shape == cand_table.table.shape and w_cpu.dtype == cand_table.table.dtype
                        and torch.equal(w_cpu.view(torch.int16) if w_cpu.dtype == torch.bfloat16 else w_cpu,
                                        cand_table.table.view(torch.int16) if cand_table.table.dtype == torch.bfloat16 else cand_table.table)):
                    self._host_w = cand_table
                    table_rec = {**cand_rec, "shared_from_pool": self.embed_host_group}
                    shared_hit = True
                    saved_ram_bytes = int(w_cpu.numel() * w_cpu.element_size())
                del w_cpu
            if not shared_hit:
                self._host_w = HostTable(w, self.device)
                table_rec = self._host_w.probe()
                if pool_key:
                    self._host_w.probe_record = table_rec
                    _HOST_EMBED_POOLS[pool_key] = self._host_w
            got = self._host_embed(probe)
            if ref.dtype != got.dtype or ref.shape != got.shape or not torch.equal(ref, got):
                self._host_w = None
                raise RuntimeError("embed_host: the host gather differs from the GPU lookup; refusing")
        before = torch.cuda.memory_allocated()
        emb.weight = torch.nn.Parameter(torch.empty(0, w.shape[1], dtype=w.dtype, device=self.device), requires_grad=False)
        del w, ref, got
        self.packed.embed = self._host_embed            # instance attribute shadows Packed.embed (eager path)
        torch.cuda.empty_cache()
        rec = {"embed_host": True, "embed_host_bitexact_probe_ids": 4096, "embed_host_table": table_rec,
               "embed_freed_bytes": before - torch.cuda.memory_allocated()}
        if self.embed_host_group:
            rec["embed_host_group"] = self.embed_host_group
            rec["embed_host_shared"] = shared_hit
            rec["embed_host_saved_ram_bytes"] = saved_ram_bytes
        return rec

    # ------------------------------------------------------------------------------------------------ packing
    def packs(self, seqs):
        """Consecutive sequences per pack, <= pack_tokens tokens (a longer single sequence is its own pack)."""
        out, cur, n = [], [], 0
        for i, s in enumerate(seqs):
            if cur and n + s.length > self.pack_tokens:
                out.append(cur)
                cur, n = [], 0
            cur.append(i)
            n += s.length
        if cur:
            out.append(cur)
        return out

    def make_pack(self, part):
        import torch
        import torch.nn.functional as F
        from karpo_decision.model.packed import Pack
        dev = self.device
        lengths = [s.length for s in part]
        cu_cpu = F.pad(torch.tensor(lengths).cumsum(0), (1, 0))
        starts = cu_cpu[:-1].tolist()
        ids = torch.tensor([t for s in part for t in s.input_ids], dtype=torch.long)
        pos = torch.tensor([p for s in part for p in s.positions], dtype=torch.long)
        seg = torch.tensor([g for s in part for g in s.segments], dtype=torch.int32)
        markers = torch.tensor([m + a for s, a in zip(part, starts) for m in s.markers], dtype=torch.long)
        counts = [len(s.markers) for s in part]
        return Pack(input_ids=ids.to(dev, non_blocking=True), seqpos=pos.to(dev, non_blocking=True),
                    cu=cu_cpu.to(dev, torch.int32), cu_cpu=cu_cpu, max_length=max(lengths), markers=markers.to(dev),
                    marker_cu=F.pad(torch.tensor(counts).cumsum(0), (1, 0)).to(dev, torch.int32), max_markers=max(counts),
                    segment_ids=seg.to(dev, non_blocking=True), segment_ids_cpu=seg)

    # ------------------------------------------------------------------------------------------------ forward
    def logits(self, seqs):
        """Same contract as KarpoGemmaBackend.logits: per sequence, per question, float32 code logits (soft-capped) on CPU."""
        torch = self._torch
        out = [None] * len(seqs)
        with torch.inference_mode():
            for g in self.packs(seqs):
                part = [seqs[i] for i in g]
                pack = self.make_pack(part)
                hidden = (self.graphs or self.packed)(pack)          # (M, hidden): final-normed, markers in pack order
                code = self.read(hidden).cpu()
                self.steps += 1
                c = 0
                for s, i in zip(part, g):
                    out[i] = [code[c + j, :n] for j, n in enumerate(s.counts)]
                    c += len(s.markers)
        return out


_GRAPH_POOLS: dict = {}
_HOST_EMBED_POOLS: WeakValueDictionary = WeakValueDictionary()


def _install_nvfp4_fused_hooks(packed, model, *, share_quant: bool = True, fuse_gelu: bool = False) -> dict:
    """Opt-in NVFP4 hooks for Gemma4 Packed layers:
    - share_quant=True (strictly bit-exact): shares one nvfp4_quant_static(x, xg) across (q_proj, k_proj[, v_proj])
      and across (gate_proj, up_proj) whenever calibrated input_global_scale `xg` is bit-identical (~170 fewer launches).
    - fuse_gelu=True (opt-in separate A/B): fuses gelu_pytorch_tanh(gate) * up + nvfp4_quant_static for down_proj
      (60 fewer launches + eliminates [T, 21504] BF16 DRAM round-trip; verify rounding parity vs fused.gelu_mul on GPU)."""
    import torch
    from karpo_decision.families.gemma import fused
    try:
        from engine.nv4_ct import Nvfp4Linear, Nvfp4Quantized
        from engine import fp4_triton as _fp4t
    except ImportError:
        from ..nv4_ct import Nvfp4Linear, Nvfp4Quantized
        from .. import fp4_triton as _fp4t

    qkv_shared = mlp_shared = mlp_gelu_fused = 0
    for layer in model.layers:
        if share_quant:
            attn = layer.self_attn
            projs = [getattr(attn, n, None) for n in ("q_proj", "k_proj", "v_proj") if getattr(attn, n, None) is not None]
            if projs and all(isinstance(p, Nvfp4Linear) for p in projs) and all(torch.equal(p.xg, projs[0].xg) for p in projs[1:]):
                xg_ref, xg0_ref = projs[0].xg, projs[0].xg0
                layer.input_layernorm._nv4_xg = xg_ref
                layer.input_layernorm._nv4_xg0 = xg0_ref
                for p in projs:
                    p._shared_xg = xg_ref
                qkv_shared += 1
            ml = layer.mlp
            mprojs = [getattr(ml, n, None) for n in ("gate_proj", "up_proj") if getattr(ml, n, None) is not None]
            if len(mprojs) == 2 and all(isinstance(p, Nvfp4Linear) for p in mprojs) and torch.equal(mprojs[0].xg, mprojs[1].xg):
                xg_ref, xg0_ref = mprojs[0].xg, mprojs[0].xg0
                layer.pre_feedforward_layernorm._nv4_xg = xg_ref
                layer.pre_feedforward_layernorm._nv4_xg0 = xg0_ref
                for p in mprojs:
                    p._shared_xg = xg_ref
                mlp_shared += 1
        if fuse_gelu and isinstance(getattr(layer.mlp, "down_proj", None), Nvfp4Linear):
            mlp_gelu_fused += 1

    if share_quant:
        def nv4_norm(module, x):
            y = fused.norm(module, x)
            xg = getattr(module, "_nv4_xg", None)
            if xg is None:
                return y
            y2 = y.reshape(-1, y.shape[-1])
            if not y2.is_contiguous():
                y2 = y2.contiguous()
            xq, xs, _ = _fp4t.nvfp4_quant_static(y2, xg)
            return Nvfp4Quantized(xq, xs, xg, module._nv4_xg0, y.shape, y.dtype, raw=y)

        packed.norm_input = nv4_norm

    if fuse_gelu:
        def nv4_mlp(module, x):
            gate = module.gate_proj(x)
            up = module.up_proj(x)
            down = module.down_proj
            if isinstance(down, Nvfp4Linear):
                xq, xs, _ = _fp4t.gelu_mul_nvfp4_static(gate, up, down.xg)
                return down.forward_quantized(xq, xs, gate.shape, gate.dtype)
            return down(fused.gelu_mul(gate, up))

        packed.mlp = nv4_mlp

    return {"share_quant": share_quant, "fuse_gelu": fuse_gelu,
            "qkv_shared_layers": qkv_shared, "mlp_shared_layers": mlp_shared, "mlp_gelu_fused_layers": mlp_gelu_fused}


def _scaled(emb, rows):
    """The scale step of Gemma's scaled word embedding on already looked-up rows (same op, same dtype as its forward)."""
    scale = getattr(emb, "embed_scale", None)
    if scale is None:
        return rows
    return rows * scale.to(rows.dtype)


def _host_embed_graphs(G):
    """serve.graphs.Graphs whose graphs start from a static (1, max_tokens, hidden) embedding buffer, filled per request from
    the host table (embed_host), instead of embedding the static id buffer inside the graph. Same body, same head."""
    import torch

    class HostEmbedGraphs(G.Graphs):
        def __init__(self, model, max_tokens=G.MAX_TOKENS, warmup=G.WARMUP):
            super().__init__(model, max_tokens, warmup)
            w = model.lm.embed_tokens.weight
            self.h_in = torch.zeros(max_tokens * w.shape[1], dtype=w.dtype, device=w.device)
            self.hidden = w.shape[1]

        def _h(self, n):
            # (1, n, hidden) CONTIGUOUS view (strides of a fresh embedding output; a [:, :n] slice of a (1, max, hidden)
            # buffer has another batch stride, and the compiled fused kernels guard on strides -> other kernels, other bits)
            return self.h_in[: n * self.hidden].view(1, n, self.hidden)

        def _run(self, size):
            p = self._pack(size)
            h = self._h(size)
            self.out[:, :size].copy_(self.model.body(h, self.model.rope(h, p.seqpos), p))

        def __call__(self, p):
            size = G.bucket(p.max_length, self.max_tokens) if G.covered(p, self.max_tokens) else None
            if size is None:
                return self.model(p)
            p.plan = G.block_plan(p, self.model.window)
            length = p.max_length
            self.input_ids[:length].copy_(p.input_ids)
            self._h(length).copy_(self.model.embed(p.input_ids))
            self.cu[1].fill_(length)
            self.cu[2].fill_(size)
            graph = self.graphs.get(size)
            if graph is None:
                self._run(size)
            else:
                graph.replay()
                self.replays += 1
            h = self.out[:, :length]
            last = self.model.types[-1]
            return self.model.head(h, {last: self.model.lm.rotary_emb(h, p.seqpos[None], last)}, p)

    return HostEmbedGraphs
