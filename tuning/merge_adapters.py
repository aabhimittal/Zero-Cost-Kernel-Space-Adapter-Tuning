#!/usr/bin/env python3
"""merge_adapters.py - compose several LoRA adapters into one.

Training many small adapters is cheap on CPU; the interesting question is how to
combine them. This tool implements three merge strategies with different
correctness/cost trade-offs, and can route the elementwise arithmetic through
the zero-copy shared buffer so the blend runs as a kernel operation.

METHODS
-------
linear   Weighted sum of the LoRA factors themselves:
             A <- sum_i w_i A_i ,  B <- sum_i w_i B_i
         Cheap and what most tooling does, but note the caveat below.

ties     TIES-style merge (Yadav et al., 2023): trim each adapter to its
         top-|density| magnitude entries, elect a single sign per coordinate by
         summed magnitude, then average only the entries agreeing with the
         elected sign. Reduces destructive interference between adapters that
         pull a weight in opposite directions.

svd      Mathematically faithful. Materialises each adapter's actual weight
         delta dW_i = scaling_i * B_i @ A_i, forms sum_i w_i dW_i exactly, then
         re-factorises back to rank r with a truncated SVD. This is the only
         method here that composes what the adapters *do* rather than the
         coordinates they happen to be stored in.

THE CAVEAT ON `linear`
----------------------
A LoRA's effect is the product B @ A, and the product of sums is not the sum of
products:  (sum w_i B_i)(sum w_i A_i) != sum w_i (B_i A_i).
So `linear` is an approximation whose error grows as the adapters diverge. It is
still widely used because it is cheap and works acceptably for adapters trained
from the same base with the same rank. Use `svd` when correctness matters; it is
the default for that reason.

Examples
--------
  # exact merge of two adapters, equally weighted
  python merge_adapters.py out/lora-a out/lora-b --out out/merged

  # favour the first adapter, run the blend through the kernel buffer
  python merge_adapters.py out/a out/b --weights 0.7 0.3 --use-zct-shm

  # interference-aware merge of three adapters
  python merge_adapters.py out/a out/b out/c --method ties --density 0.2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "userspace"))


def load_adapter(path: str):
    """Return (tensors, config) for a PEFT adapter directory."""
    import torch
    from safetensors.torch import load_file

    cfg_path = os.path.join(path, "adapter_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"{path} is not a PEFT adapter (no adapter_config.json)")
    with open(cfg_path) as f:
        cfg = json.load(f)

    st = os.path.join(path, "adapter_model.safetensors")
    bin_ = os.path.join(path, "adapter_model.bin")
    if os.path.exists(st):
        tensors = load_file(st)
    elif os.path.exists(bin_):
        tensors = torch.load(bin_, map_location="cpu")
    else:
        raise FileNotFoundError(f"no adapter weights found in {path}")
    return {k: v.float() for k, v in tensors.items()}, cfg


def pair_keys(keys):
    """Yield (base_name, a_key, b_key) for each lora_A/lora_B pair."""
    for k in keys:
        if "lora_A" in k:
            b = k.replace("lora_A", "lora_B")
            if b in keys:
                yield k.replace("lora_A", "").rstrip("."), k, b


def merge_linear(all_tensors, weights, shm=None):
    """Weighted sum of each tensor, optionally via the zero-copy kernel blend."""
    import torch

    out = {}
    for key in all_tensors[0]:
        stack = [t[key] for t in all_tensors if key in t]
        if len(stack) != len(all_tensors):
            print(f"  skip {key}: not present in every adapter")
            continue
        if shm is not None and len(stack) == 2:
            out[key] = shm_blend(shm, stack[0], stack[1], weights[0], weights[1])
        else:
            acc = torch.zeros_like(stack[0])
            for w, t in zip(weights, stack):
                acc += w * t
            out[key] = acc
    return out


def merge_ties(all_tensors, weights, density: float):
    """TIES: trim to top-density magnitudes, elect a sign, mean the agreers."""
    import torch

    out = {}
    for key in all_tensors[0]:
        stack = [t[key] for t in all_tensors if key in t]
        if len(stack) != len(all_tensors):
            continue
        scaled = [w * t for w, t in zip(weights, stack)]

        # 1. trim: keep only the largest-magnitude fraction of each adapter
        trimmed = []
        for t in scaled:
            flat = t.reshape(-1)
            k = max(1, int(flat.numel() * density))
            thresh = flat.abs().kthvalue(flat.numel() - k + 1).values
            trimmed.append(torch.where(t.abs() >= thresh, t, torch.zeros_like(t)))

        # 2. elect: the sign whose total magnitude is larger wins each coordinate
        stacked = torch.stack(trimmed)
        sign = torch.sign(stacked.sum(dim=0))
        sign[sign == 0] = 1.0

        # 3. disjoint mean: average only entries matching the elected sign
        agree = (torch.sign(stacked) == sign.unsqueeze(0)) & (stacked != 0)
        total = (stacked * agree).sum(dim=0)
        count = agree.sum(dim=0).clamp(min=1)
        out[key] = total / count
    return out


def merge_svd(all_tensors, weights, configs):
    """Exact delta merge, then truncated SVD back to the original rank."""
    import torch

    out = {}
    keys = set(all_tensors[0])
    scalings = []
    for cfg in configs:
        r = cfg.get("r", 8)
        alpha = cfg.get("lora_alpha", r)
        scalings.append(alpha / r)

    rank = configs[0].get("r", 8)
    for base, ka, kb in pair_keys(keys):
        if not all(ka in t and kb in t for t in all_tensors):
            continue
        # Exact weighted sum of the deltas the adapters actually apply.
        delta = None
        for w, t, s in zip(weights, all_tensors, scalings):
            d = (t[kb] @ t[ka]) * s * w
            delta = d if delta is None else delta + d

        # Re-factorise: dW ~= U_r S_r V_r^T  ->  B = U_r sqrt(S_r), A = sqrt(S_r) V_r^T
        U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
        r = min(rank, S.numel())
        sq = torch.sqrt(S[:r])
        B = U[:, :r] * sq.unsqueeze(0)
        A = Vh[:r, :] * sq.unsqueeze(1)

        # Undo the scaling PEFT will re-apply at load time.
        out_scale = scalings[0]
        out[kb] = B / out_scale
        out[ka] = A

        kept = (S[:r].sum() / S.sum()).item() if S.sum() > 0 else 1.0
        print(f"  {base}: rank {r}, SVD retains {kept*100:5.1f}% of delta energy")

    # Carry over anything that is not part of an A/B pair unchanged.
    for key in all_tensors[0]:
        if key not in out and all(key in t for t in all_tensors):
            acc = None
            for w, t in zip(weights, all_tensors):
                acc = w * t[key] if acc is None else acc + w * t[key]
            out[key] = acc
    return out


def shm_blend(shm, a, b, wa: float, wb: float):
    """Blend two tensors through the shared buffer (kernel op when loaded).

    Values are carried as Q16.16, so a per-tensor scale is applied first to keep
    them inside the fixed-point range and preserve precision. This is the same
    trick quantized inference uses, and it demonstrates the kernel BLEND opcode
    operating on real adapter weights rather than synthetic data.
    """
    import numpy as np
    import torch
    from zct_shm import Q16_ONE, from_q16

    flat_a = a.reshape(-1).numpy()
    flat_b = b.reshape(-1).numpy()
    n = flat_a.size
    if n > shm.slot_elems:
        # Too large for one slot: fall back to plain torch for this tensor.
        return wa * a + wb * b

    peak = max(float(np.abs(flat_a).max()), float(np.abs(flat_b).max()), 1e-12)
    scale = 4.0 / peak                       # keep well inside Q16.16 headroom

    shm.slot(0)[:n] = np.clip(flat_a * scale * Q16_ONE, -2**31, 2**31 - 1).astype("int32")
    shm.slot(1)[:n] = np.clip(flat_b * scale * Q16_ONE, -2**31, 2**31 - 1).astype("int32")
    shm.blend(dst=2, a=0, b=1, count=n, wa=wa, wb=wb)
    merged = shm.slot(2)[:n].astype("float64") / Q16_ONE / scale
    return torch.from_numpy(merged.astype("float32")).reshape(a.shape)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapters", nargs="+", help="PEFT adapter directories to merge")
    ap.add_argument("--out", default=os.path.join(HERE, "out/lora-merged"))
    ap.add_argument("--weights", nargs="*", type=float,
                    help="per-adapter weights (default: equal, summing to 1)")
    ap.add_argument("--method", choices=["svd", "linear", "ties"], default="svd")
    ap.add_argument("--density", type=float, default=0.2,
                    help="TIES: fraction of entries kept per adapter")
    ap.add_argument("--use-zct-shm", action="store_true",
                    help="route the linear blend through the zero-copy buffer")
    args = ap.parse_args()

    if len(args.adapters) < 2:
        ap.error("need at least two adapters to merge")

    weights = args.weights or [1.0 / len(args.adapters)] * len(args.adapters)
    if len(weights) != len(args.adapters):
        ap.error("--weights must match the number of adapters")

    print(f"[merge] method={args.method} adapters={len(args.adapters)} weights={weights}")
    loaded = [load_adapter(p) for p in args.adapters]
    all_tensors = [t for t, _ in loaded]
    configs = [c for _, c in loaded]

    ranks = {c.get("r") for c in configs}
    if len(ranks) > 1:
        print(f"[merge] WARNING: adapters have different ranks {ranks}; "
              f"the merge uses rank {configs[0].get('r')}")

    shm = None
    if args.use_zct_shm and args.method == "linear" and len(all_tensors) == 2:
        from zct_shm import ZctBuffer
        shm = ZctBuffer(slot_mib=8, n_slots=4)
    elif args.use_zct_shm:
        print("[merge] note: --use-zct-shm applies to --method linear with two "
              "adapters; proceeding without it")

    try:
        if args.method == "linear":
            merged = merge_linear(all_tensors, weights, shm)
        elif args.method == "ties":
            merged = merge_ties(all_tensors, weights, args.density)
        else:
            merged = merge_svd(all_tensors, weights, configs)
    finally:
        if shm is not None:
            st = shm.stats()
            print(f"[merge] zct ops={st['ops_total']} "
                  f"zero-copied={st['bytes_zero_copied']/1e6:.1f} MB "
                  f"backend={shm.backend}")
            shm.close()

    os.makedirs(args.out, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in merged.items()},
              os.path.join(args.out, "adapter_model.safetensors"))

    # Reuse the first adapter's config, and copy tokenizer files if present.
    with open(os.path.join(args.out, "adapter_config.json"), "w") as f:
        json.dump(configs[0], f, indent=2)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "special_tokens_map.json"):
        src = os.path.join(args.adapters[0], name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out, name))

    print(f"[merge] wrote {len(merged)} tensors to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
