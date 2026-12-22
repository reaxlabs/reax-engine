# SPDX-License-Identifier: MIT
"""Build reax14 parts from the config: each part = registry.build(model id, part dir, **opts) of engine/registry.py,
unchanged (its own head files, prompts, readouts and temperatures), with the part's precision applied
(reax14_precision.py). Parts load in config order (an after-load FP8 swap frees memory before the next part loads)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from reax14_core import Ensemble, Part, validate_config
import reax14_precision as P

HERE = Path(__file__).resolve().parent


def registry_module():
    """engine.registry from the REAX Engine checkout (container: /opt/reax; repository: the parent of this folder)."""
    try:
        from engine import registry
    except ImportError:
        for root in (HERE.parent, Path("/opt/reax")):
            if (root / "engine" / "registry.py").is_file() and str(root) not in sys.path:
                sys.path.insert(0, str(root))
                break
        from engine import registry
    return registry


def part_options(spec, part: dict, use_production_opts: bool) -> dict:
    opts = dict(spec.production_opts) if use_production_opts else {}
    opts.update(part.get("opts", {}))
    return P.build_options(spec.id, part["precision"], opts)


def check_revision(spec, part: dict) -> dict:
    """The config pins the registry revision; a different snapshot is allowed only through `weights_revision` with a recorded
    reason (e.g. d3-ultra 3ac9ff15 = 37fee019 with an author-runtime-only change; weights and head files byte-identical)."""
    if part["revision"] != spec.revision:
        raise ValueError(f"part {part['name']}: revision {part['revision']} is not the registry pin {spec.revision} of {spec.id}")
    rec = {"registry_revision": spec.revision, "hf_repo": spec.hf_repo}
    if part.get("weights_revision") and part["weights_revision"] != spec.revision:
        if not part.get("weights_revision_note"):
            raise ValueError(f"part {part['name']}: weights_revision differs from the registry pin; give weights_revision_note")
        rec.update(weights_revision=part["weights_revision"], weights_revision_note=part["weights_revision_note"])
        if part.get("weights_repo"):          # the weights' own repo (a fine-tune / quantization read by the registry model's backend)
            rec["weights_repo"] = part["weights_repo"]
    return rec


# pack=request per-call cap when the config does not set max_pack_tokens (reax14_core module doc: d3-ultra's FP8 MLP GEMM
# failed at >= ~133k packed tokens on 23 Nov 2026 and ran up to 130k; 100k leaves margin and splits ~0.13 % of public requests)
DEFAULT_MAX_PACK_TOKENS = {"d3-ultra": 100000}


def max_pack_tokens(spec_id: str, part: dict) -> int:
    if part.get("pack", "serve") != "request":
        return 0
    return int(part.get("max_pack_tokens", DEFAULT_MAX_PACK_TOKENS.get(spec_id, 0)))


def _print(rec):
    print(json.dumps(rec, default=str), flush=True)


def build_parts(cfg: dict, model_root, registry=None, log=_print) -> list:
    validate_config(cfg)
    reg = registry or registry_module()
    root = Path(model_root)
    parts = []
    for p in cfg["parts"]:
        spec = reg.get(p["model"])
        rev = check_revision(spec, p)
        d = (root / p["dir"]).resolve()
        if not d.is_dir():
            raise FileNotFoundError(f"part {p['name']}: {d} is not a directory")
        if p.get("manifest"):
            from engine.serve import verify_weights
            verify_weights(str(d), str((HERE / p["manifest"]) if not Path(p["manifest"]).is_absolute() else p["manifest"]))
        opts = part_options(spec, p, bool(cfg.get("production_opts", True)))
        cie_lazy_env = None
        cie_lazy_val = None
        if spec.id in P.QWEN_NATIVE:
            # stream each tensor from disk into the (FP8) layout instead of loading the whole BF16 checkpoint to the GPU first
            # (the reference images' setting; same values): without it a 27B part cannot load next to a resident 31B part
            cie_lazy_env = (os.environ.get("CIE_LAZY_LOAD"),)
            os.environ.setdefault("CIE_LAZY_LOAD", "1")
            cie_lazy_val = os.environ.get("CIE_LAZY_LOAD", "")
        mlp_chunk_env = None
        if spec.id in P.QWEN_NATIVE and opts.get("mlp_chunk"):
            # memory only (hfdi-speed-20261125): pplx_engine's token-chunked MLP (PPLX_MLP_CHUNK) for packs above this many tokens;
            # with mlp_chunk >= the part's max_pack_tokens it only touches single items above the cap (max_item_tokens), whose
            # [T, 2*inter] gate/up block otherwise needs ~7 GB at 74k tokens; scoped to this part's load
            mlp_chunk_env = (os.environ.get("PPLX_MLP_CHUNK"),)
            os.environ["PPLX_MLP_CHUNK"] = str(int(opts.pop("mlp_chunk")))
        host_embed_env = None
        if spec.id in P.QWEN_NATIVE and opts.pop("embed_host", False):
            # memory only: pplx_engine keeps the BF16 embedding table in host RAM (PPLX_EMBED_CPU, exact same values; eager
            # path, this backend captures no CUDA graphs); scoped to this part's load
            host_embed_env = os.environ.get("PPLX_EMBED_CPU")
            os.environ["PPLX_EMBED_CPU"] = "1"
        t = time.perf_counter()
        try:
            backend = reg.build(spec.id, str(d), **opts)
        finally:
            if cie_lazy_env is not None:
                if cie_lazy_env[0] is None:
                    os.environ.pop("CIE_LAZY_LOAD", None)
                else:
                    os.environ["CIE_LAZY_LOAD"] = cie_lazy_env[0]
            if mlp_chunk_env is not None:
                if mlp_chunk_env[0] is None:
                    os.environ.pop("PPLX_MLP_CHUNK", None)
                else:
                    os.environ["PPLX_MLP_CHUNK"] = mlp_chunk_env[0]
            if spec.id in P.QWEN_NATIVE and host_embed_env != os.environ.get("PPLX_EMBED_CPU"):
                if host_embed_env is None:
                    os.environ.pop("PPLX_EMBED_CPU", None)
                else:
                    os.environ["PPLX_EMBED_CPU"] = host_embed_env
        after = P.after_load(spec.id, p["precision"], backend)
        fin = getattr(backend, "finalize", None)
        finalized = fin() if callable(fin) else {}     # e.g. CUDA-graph capture, only once weights are in their final precision
        cap = max_pack_tokens(spec.id, p)
        info = {"registry_id": spec.id, **rev, "pack": p.get("pack", "serve"), "max_pack_tokens": cap, "cie_lazy_load": cie_lazy_val, "dir": str(d), "options": _jsonable(opts), "precision": p["precision"],
                "precision_after_load": after, "finalize": finalized, "load_s": round(time.perf_counter() - t, 1),
                "head_files": getattr(backend, "head_files", {})}
        log({"reax14_part_loaded": p["name"], **{k: v for k, v in info.items() if k != "head_files"}})
        parts.append(Part(name=p["name"], backend=backend, weight=float(p["weight"]), tta=bool(p.get("tta", False)),
                          model=spec.id, precision=p["precision"], info=info, pack=p.get("pack", "serve"),
                          max_pack_tokens=cap, max_item_tokens=int(p.get("max_item_tokens", 0))))
    return parts


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


def cuda_streams(parts, groups=None):
    """One CUDA stream per part (used only when parallel_parts is on); the triton autotuner host lock of reax13 protects
    shared autotuner state across the two host threads."""
    import contextlib
    import torch
    try:
        for cand in (HERE / "third_party_reax13", HERE.parent / "reax13"):
            if (cand / "autotune_guard.py").is_file() and str(cand) not in sys.path:
                sys.path.append(str(cand))
        from autotune_guard import install
        install()
    except ImportError:
        pass
    group_stream = {}
    for p in parts:
        g = next((i for i, names in enumerate(groups or ()) if p.name in names), None)
        s = group_stream.setdefault(g, torch.cuda.Stream()) if g is not None else torch.cuda.Stream()

        @contextlib.contextmanager
        def ctx(s=s):
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                yield
            torch.cuda.current_stream().wait_stream(s)
            s.synchronize()
        p.stream = ctx


def thread_parallel(pool):
    def run(calls):
        futs = [pool.submit(c) for c in calls]
        out, err = [], None
        for f in futs:                       # drain every future before raising
            try:
                out.append(f.result())
            except BaseException as e:      # noqa: BLE001
                err = err or e
                out.append(None)
        if err:
            raise err
        return out
    return run


def stream_groups(cfg: dict, parts) -> list | None:
    """Optional `stream_groups` (list of lists of part names, every part exactly once): the parts of one group share one CUDA
    stream and run one after another; groups run in parallel. Memory: at most one activation set per group is live (a trio of
    2x31B + d3-ultra on one 96 GB card runs the two 31B parts in one group, d3-ultra in the other)."""
    groups = cfg.get("stream_groups")
    if not groups:
        return None
    names = [p.name for p in parts]
    flat = [n for g in groups for n in g]
    if sorted(flat) != sorted(names):
        raise ValueError(f"stream_groups must name every part exactly once: {groups} vs {names}")
    return [list(g) for g in groups]


def build_ensemble(cfg: dict, model_root, registry=None, log=_print) -> Ensemble:
    parts = build_parts(cfg, model_root, registry=registry, log=log)
    parallel = None
    if cfg.get("parallel_parts") and len(parts) > 1:
        from concurrent.futures import ThreadPoolExecutor
        groups = stream_groups(cfg, parts)
        cuda_streams(parts, groups)
        par_pool = ThreadPoolExecutor(len(groups) if groups else len(parts))
        parallel = thread_parallel(par_pool)
        parallel.stream_groups = groups
        parallel._pool = par_pool
    ens = Ensemble(parts, gate=cfg.get("gate"), model_name="reax14", parallel=parallel,
                   fusion=cfg.get("fusion", "linear"))
    ens.plan_threads = bool(cfg.get("parallel_plan", False))
    return ens
