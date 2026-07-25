#!/usr/bin/env python3
"""eval_adapter.py - measure whether an adapter actually helped.

Training loss going down says the optimiser worked; it does not say the adapter
is better on data it has not seen. This computes held-out perplexity for the base
model and the adapted model under identical conditions and reports the delta.

Perplexity is exp(mean token NLL) over the completion tokens only: the prompt is
masked out, so the score measures how well the model produces the answers rather
than how predictable the questions are. Comparing anything else (including the
prompt tokens) makes an adapter look better simply because it memorised the
instruction format.

Examples
--------
  # base vs adapter on the held-out split
  python eval_adapter.py --adapter out/lora-adapter --data data/eval.jsonl

  # compare several adapters (e.g. individual vs merged) side by side
  python eval_adapter.py --adapter out/lora-a out/lora-b out/lora-merged

A lower perplexity is better. With a tiny demo dataset the numbers are noisy;
treat a difference under a few percent as no difference.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_records(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_example(tokenizer, rec: dict, max_len: int):
    """Tokenize one record, masking the prompt so only the answer is scored."""
    import torch

    instr = rec.get("instruction", "").strip()
    inp = rec.get("input", "").strip()
    out = rec.get("output", "").strip()
    user = f"{instr}\n\n{inp}" if inp else instr

    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        full = prompt + out
    else:
        prompt = f"### User:\n{user}\n\n### Assistant:\n"
        full = prompt + out

    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(full, add_special_tokens=False,
                      truncation=True, max_length=max_len)["input_ids"]
    if len(f_ids) <= len(p_ids):
        return None  # nothing to score

    input_ids = torch.tensor([f_ids])
    labels = input_ids.clone()
    labels[0, :len(p_ids)] = -100        # mask the prompt
    return input_ids, labels


def perplexity(model, tokenizer, records, max_len: int) -> tuple[float, int]:
    """Token-weighted perplexity over completion tokens."""
    import torch

    model.eval()
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for rec in records:
            ex = build_example(tokenizer, rec, max_len)
            if ex is None:
                continue
            input_ids, labels = ex
            out = model(input_ids=input_ids, labels=labels)
            n = int((labels[0] != -100).sum()) - 1  # shift for causal LM
            if n <= 0:
                continue
            # HF returns mean NLL over scored tokens; re-weight to sum correctly.
            total_nll += float(out.loss) * n
            total_tokens += n
    if total_tokens == 0:
        return float("nan"), 0
    return math.exp(total_nll / total_tokens), total_tokens


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", nargs="*", default=[],
                    help="one or more PEFT adapter directories to evaluate")
    ap.add_argument("--data", default=os.path.join(HERE, "data/eval.jsonl"))
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="cap examples (0=all)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not os.path.exists(args.data):
        print(f"ERROR: eval data not found: {args.data}")
        return 1
    records = load_records(args.data)
    if args.limit:
        records = records[:args.limit]
    print(f"[eval] model={args.model}  examples={len(records)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    base_ppl, ntok = perplexity(base, tokenizer, records, args.max_seq_len)
    print(f"\n{'model':<34} {'perplexity':>12} {'tokens':>8}")
    print("-" * 56)
    print(f"{'base (no adapter)':<34} {base_ppl:>12.4f} {ntok:>8}")

    results = []
    for path in args.adapter:
        if not os.path.exists(path):
            print(f"{path:<34} {'MISSING':>12}")
            continue
        from peft import PeftModel

        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
        try:
            model = PeftModel.from_pretrained(model, path)
        except (RuntimeError, ValueError) as exc:
            # Overwhelmingly this is an adapter trained against a different base
            # model; the raw error is hundreds of per-tensor shape complaints.
            if "size mismatch" in str(exc) or "shape" in str(exc):
                trained_on = "unknown"
                cfg = os.path.join(path, "adapter_config.json")
                if os.path.exists(cfg):
                    with open(cfg) as f:
                        trained_on = json.load(f).get(
                            "base_model_name_or_path", "unknown")
                print(f"{os.path.basename(path):<34} {'SHAPE MISMATCH':>12}")
                print(f"  This adapter was trained on: {trained_on}")
                print(f"  but --model is:              {args.model}")
                print(f"  Re-run with --model {trained_on}")
                del model
                continue
            raise
        ppl, _ = perplexity(model, tokenizer, records, args.max_seq_len)
        label = os.path.basename(os.path.normpath(path))
        delta = (ppl - base_ppl) / base_ppl * 100.0
        arrow = "better" if ppl < base_ppl else "worse"
        print(f"{label:<34} {ppl:>12.4f} {'':>8}  {delta:+6.2f}% ({arrow})")
        results.append((label, ppl))
        del model

    if results:
        best = min(results, key=lambda r: r[1])
        print("-" * 56)
        print(f"best: {best[0]} (ppl {best[1]:.4f})")
        if best[1] >= base_ppl:
            print("note: no adapter beat the base model. With a demo-sized dataset\n"
                  "      and a handful of steps this is the expected outcome --\n"
                  "      it means the pipeline runs, not that tuning helped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
