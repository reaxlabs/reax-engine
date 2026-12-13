# SPDX-License-Identifier: MIT
"""NVFP4 projections from a compressed-tensors "nvfp4-pack-quantized" checkpoint (llm-compressor NVFP4 scheme: e2m1 weights,
16-element blocks, e4m3 block scales, fp32 per-tensor global scale; activations quantized per 16-block on the fly with a
STATIC calibrated per-tensor global scale = the checkpoint's `input_global_scale`). Used for a karpo-lineage Gemma-4-31B part
so it fits next to two other ~30B parts on one 96 GB card (hfdi-speed-20261125, trio fit question #86662).

compressed-tensors conventions (as vLLM's compressed_tensors_w4a4_nvfp4 reads them):
  weight_packed        uint8 [N, K/2], element 2j in the low nibble, 2j+1 in the high nibble (= engine/fp4.py packing)
  weight_scale         e4m3 [N, K/16], row-major (swizzled here once at load)
  weight_global_scale  fp32 [1] = 448*6 / amax(W)      (the INVERSE of engine/fp4.py's g)
  input_global_scale   fp32 [1] = 448*6 / amax(x_calib)
  W ~= e2m1(q) * weight_scale / weight_global_scale;   y = (xq @ wq^T) * (1/input_global_scale) * (1/weight_global_scale)
The GEMM is torch's CUTLASS block-scaled FP4 MMA (F.scaled_mm two-level recipe: both global scales in the epilogue), the
activation quantizer engine/fp4_triton.nvfp4_quant_static (round-to-nearest-even onto e2m1, IEEE division).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    from engine import fp4 as _fp4
    from engine import fp4_triton as _fp4t
except ImportError:  # pragma: no cover - run from inside engine/
    import fp4 as _fp4
    import fp4_triton as _fp4t

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _two_level_available() -> bool:
    return hasattr(F, "scaled_mm") and hasattr(F, "ScalingType") and hasattr(F, "SwizzleType")


@dataclass
class Nvfp4Quantized:
    """An activation quantized ONCE into NVFP4 with static global scale `xg` for every projection sharing that `xg`."""

    xq: torch.Tensor                 # (M, K/2) float4_e2m1fn_x2
    xs: torch.Tensor                 # swizzled float8_e4m3fn scales
    xg: torch.Tensor                 # [1] fp32 global scale (identity-checked by consumers)
    xg0: torch.Tensor                # scalar fp32 global scale
    shape: torch.Size                # original activation shape (..., K)
    dtype: torch.dtype               # original activation dtype (bf16)
    raw: torch.Tensor | None = None  # original bf16 tensor for marker slicing in last_layer_at_markers

    def __getitem__(self, index):
        """Support `x[:, p.markers]` in karpo Packed.last_layer_at_markers without touching full-sequence xq."""
        if self.raw is None:
            raise TypeError("Nvfp4Quantized cannot be sliced without raw tensor")
        return self.raw[index]


class Nvfp4Linear(torch.nn.Module):
    """A bias-free projection with NVFP4 weights + static-global-scale NVFP4 activations (W4A4)."""

    def __init__(self, packed: torch.Tensor, scale: torch.Tensor, wgs: torch.Tensor, igs: torch.Tensor, device) -> None:
        super().__init__()
        n, k2 = packed.shape
        self.out_features, self.in_features = n, 2 * k2
        if self.in_features % 16 or scale.shape != (n, self.in_features // 16):
            raise ValueError(f"nvfp4: bad shapes packed {tuple(packed.shape)} scale {tuple(scale.shape)}")
        self.register_buffer("wq", packed.to(device).contiguous().view(torch.float4_e2m1fn_x2))
        self.register_buffer("ws", _fp4.to_blocked(scale.to(device).view(torch.float8_e4m3fn)).contiguous())
        for name, scale in (("input", igs), ("weight", wgs)):
            v = scale.float().reshape(())
            if not bool((v > 0) & torch.isfinite(v) & torch.isfinite(v.reciprocal())):
                raise ValueError(f"invalid {name} global scale")
        wg = (1.0 / wgs.float().reshape(())).to(device)            # engine/fp4.py convention: W = q * s * wg
        xg = (1.0 / igs.float().reshape(())).to(device)
        self.register_buffer("wg0", wg)
        self.register_buffer("xg0", xg)
        self.register_buffer("xg", xg.reshape(1).contiguous())     # quantizer input ([1] fp32 on the device)
        self.register_buffer("alpha", (wg * xg).to(torch.float32))
        self._two = _two_level_available()
        self._shared_xg: torch.Tensor | None = None

    def dequant(self, rows: int | None = None) -> torch.Tensor:
        """float32 [rows, K] = the first `rows` rows of the weight this module multiplies by (load-time check vs BF16)."""
        n = self.out_features if rows is None else min(rows, self.out_features)
        u = self.wq.view(torch.uint8)[:n]
        codes = torch.stack([u & 0xF, u >> 4], -1).reshape(n, self.in_features).long()
        vals = E2M1.to(u.device)[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
        s = _unblock(self.ws.view(torch.uint8), self.out_features, self.in_features // 16)[:n].view(torch.float8_e4m3fn).float()
        return (vals.view(n, -1, 16) * s[..., None]).reshape(n, self.in_features) * self.wg0

    def forward_quantized(self, xq: torch.Tensor, xs: torch.Tensor, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
        """Run the NVFP4 block-scaled MMA on an already-quantized activation `(xq, xs)` with this layer's `xg0`."""
        if self._two:
            S, R = F.ScalingType, F.SwizzleType
            y = F.scaled_mm(xq, self.wq.t(), scale_a=[xs, self.xg0], scale_recipe_a=[S.BlockWise1x16, S.TensorWise],
                            scale_b=[self.ws, self.wg0], scale_recipe_b=[S.BlockWise1x16, S.TensorWise],
                            swizzle_a=[R.SWIZZLE_32_4_4, R.NO_SWIZZLE], swizzle_b=[R.SWIZZLE_32_4_4, R.NO_SWIZZLE],
                            output_dtype=dtype)
        else:
            y = torch._scaled_mm(xq, self.wq.t(), scale_a=xs, scale_b=self.ws, out_dtype=dtype)
            y = y * self.alpha.to(dtype)
        return y.reshape(*shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor | Nvfp4Quantized) -> torch.Tensor:
        if isinstance(x, Nvfp4Quantized):
            if self._shared_xg is not None and x.xg is self._shared_xg:
                return self.forward_quantized(x.xq, x.xs, x.shape, x.dtype)
            if x.raw is None:
                raise RuntimeError("Nvfp4Linear received Nvfp4Quantized with non-matching global scale and no raw fallback")
            x = x.raw
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        xq, xs, _ = _fp4t.nvfp4_quant_static(x2, self.xg)
        return self.forward_quantized(xq, xs, shape, x.dtype)


def _unblock(flat: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Inverse of engine/fp4.to_blocked (uint8 view), cropped to [rows, cols]."""
    rb, cb = -(-rows // 128), -(-cols // 4)
    t = flat.view(-1, 32, 16).reshape(-1, 32, 4, 4).transpose(1, 2).reshape(rb, cb, 128, 4).permute(0, 2, 1, 3)
    return t.reshape(rb * 128, cb * 4)[:rows, :cols]


class CtCheckpoint:
    """Lazy reader of a compressed-tensors safetensors checkpoint (by tensor name, via its index)."""

    def __init__(self, root: str | Path) -> None:
        from safetensors import safe_open
        self.root = Path(root)
        idx = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.where = idx
        self._open = {}
        self._safe_open = safe_open
        cfg = json.loads((self.root / "config.json").read_text())
        q = cfg.get("quantization_config") or {}
        if q.get("format") != "nvfp4-pack-quantized" or q.get("quant_method") not in (None, "compressed-tensors"):
            raise ValueError(f"{root}: not a compressed-tensors nvfp4-pack-quantized checkpoint ({q.get('format')})")
        g = next(iter(q["config_groups"].values()))
        w, a = g["weights"], g["input_activations"]
        if (w["num_bits"], w["group_size"], w["type"], a["num_bits"], a["group_size"], a["dynamic"]) != (4, 16, "float", 4, 16, "local"):
            raise ValueError(f"{root}: unexpected NVFP4 scheme {w} / {a}")
        self.prefix = "model.language_model."

    def get(self, name: str) -> torch.Tensor:
        fn = self.where[name]
        f = self._open.get(fn)
        if f is None:
            f = self._open[fn] = self._safe_open(str(self.root / fn), framework="pt", device="cpu")
        return f.get_tensor(name)

    def has(self, name: str) -> bool:
        return name in self.where

    def linear(self, layer: int, path: str, device) -> Nvfp4Linear:
        b = f"{self.prefix}layers.{layer}.{path}."
        return Nvfp4Linear(self.get(b + "weight_packed"), self.get(b + "weight_scale"), self.get(b + "weight_global_scale"),
                           self.get(b + "input_global_scale"), device)

    def tensor(self, layer: int, path: str) -> torch.Tensor:
        return self.get(f"{self.prefix}layers.{layer}.{path}")


def rtn_ct(w: torch.Tensor, amax: torch.Tensor | None = None):
    """Round-to-nearest NVFP4 of a weight [N, K] in the compressed-tensors layout (llm-compressor's NVFP4 weight observer,
    memoryless min-max): (packed uint8 [N, K/2], e4m3 block scales [N, K/16] row-major, weight_global_scale = 448*6 / amax).
    `amax` = a fused global amax (llm-compressor fuses q/k/v and gate/up global scales); default the weight's own."""
    wf = w.float()
    n, k = wf.shape
    amax = wf.abs().amax() if amax is None else amax.float()
    g = (amax / (448.0 * 6.0)).clamp(min=1e-12)
    blk = wf.view(n, k // 16, 16)
    s = (blk.abs().amax(-1) / (6.0 * g)).clamp(max=448.0).to(torch.float8_e4m3fn)
    q = blk / (s.float() * g).clamp(min=1e-30)[..., None]
    codes = _fp4.f32_to_e2m1_codes(q.clamp(-6, 6)).view(n, k)
    packed = (codes[:, 1::2] << 4) | codes[:, ::2]
    return packed.contiguous(), s.view(torch.uint8).contiguous(), (1.0 / g).reshape(1)


FUSED_GROUPS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))
