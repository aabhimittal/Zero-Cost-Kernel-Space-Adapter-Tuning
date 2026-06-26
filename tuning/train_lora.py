#!/usr/bin/env python3
"""train_lora.py - CPU-only LoRA fine-tuning for the Zero-Cost project.

Trains LoRA adapters on a small instruction dataset using Hugging Face
transformers + PEFT, entirely on CPU/RAM (no GPU). Memory is kept low with
batch size 1 and gradient accumulation, matching the project's "zero-cost"
constraint.

Examples
--------
  # Full run from config.yaml
  python train_lora.py

  # Quick proof-of-pipeline: tiny model, few steps
  python train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 5

  # Stage trained adapter deltas through the kernel/userspace zero-copy buffer
  python train_lora.py --use-zct-shm

Output: a PEFT LoRA adapter directory (default out/lora-adapter) ready for
convert/convert_adapter.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
# Make the userspace bridge importable for the optional --use-zct-shm demo.
sys.path.insert(0, os.path.join(HERE, "..", "userspace"))


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_prompt(rec: dict) -> str:
    """Render one record into a simple instruction-tuning prompt."""
    instr = rec.get("instruction", "").strip()
    inp = rec.get("input", "").strip()
    out = rec.get("output", "").strip()
    if inp:
        user = f"{instr}\n\n{inp}"
    else:
        user = instr
    # Chat-style framing; tokenizer template is applied below when available.
    return user, out


def make_dataset(tokenizer, data_path: str, max_len: int):
    from datasets import Dataset

    records = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    texts = []
    for rec in records:
        user, out = build_prompt(rec)
        msgs = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": out},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(msgs, tokenize=False)
        else:
            text = f"### User:\n{user}\n\n### Assistant:\n{out}{tokenizer.eos_token}"
        texts.append(text)

    def tok(batch):
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        enc["labels"] = [ids.copy() for ids in enc["input_ids"]]
        return enc

    ds = Dataset.from_dict({"text": texts})
    return ds.map(tok, batched=True, remove_columns=["text"])


def stage_adapter_through_shm(model, buffer_mib: int) -> None:
    """Demo: copy trained LoRA delta weights into the zero-copy shared buffer.

    This illustrates the integration point with the kernel module. It stages the
    LoRA tensors (as Q16.16 fixed point) into the shared buffer and asks the
    kernel (or the userspace fallback) to apply a unit scale in place -- showing
    that adapter adjustments can flow through kernel-mediated memory. It does not
    change training results; it is an architectural demonstration.
    """
    import numpy as np
    import torch
    from zct_shm import ZctBuffer, to_q16

    lora_tensors = [
        p.detach().float().reshape(-1)
        for n, p in model.named_parameters()
        if "lora_" in n and p.requires_grad
    ]
    if not lora_tensors:
        print("[zct] no LoRA tensors found to stage")
        return
    flat = torch.cat(lora_tensors).numpy()
    nbytes = max(flat.size * 4, buffer_mib << 20)
    with ZctBuffer(nbytes=nbytes) as buf:
        arr = buf.as_numpy("<i4")
        n = min(flat.size, arr.size)
        # Scale into a fixed-point range that survives Q16.16 (clip extremes).
        q = np.clip(flat[:n] * 1024.0, -32000, 32000)
        arr[:n] = (q * (1 << 16)).astype("int64").astype("int32")
        did_kernel = buf.apply_scale(0, n, 1.0)
        print(
            f"[zct] staged {n} LoRA elements through {buf.backend} buffer "
            f"({nbytes >> 20} MiB); kernel_apply={did_kernel}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--model", help="override model id")
    ap.add_argument("--data", help="override data path")
    ap.add_argument("--output-dir", help="override output dir")
    ap.add_argument("--max-steps", type=int, help="cap optimizer steps (smoke test)")
    ap.add_argument("--epochs", type=float, help="override epochs")
    ap.add_argument("--use-zct-shm", action="store_true",
                    help="stage adapter deltas through the zero-copy buffer")
    ap.add_argument("--use-fallback-model", action="store_true",
                    help="use the smaller fallback model from config")
    args = ap.parse_args()

    cfg = load_config(args.config)

    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              DataCollatorForLanguageModeling, Trainer,
                              TrainingArguments)
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(cfg["train"]["seed"])

    model_name = args.model or (
        cfg["model"]["fallback_name"] if args.use_fallback_model
        else cfg["model"]["name"]
    )
    data_path = args.data or os.path.join(HERE, cfg["train"]["data_path"])
    output_dir = args.output_dir or os.path.join(HERE, cfg["train"]["output_dir"])
    dtype = getattr(torch, cfg["model"]["dtype"])

    print(f"[train] model={model_name} dtype={dtype} (CPU)")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.config.use_cache = False

    lcfg = cfg["lora"]
    peft_cfg = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["alpha"],
        lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    ds = make_dataset(tokenizer, data_path, cfg["train"]["max_seq_len"])
    print(f"[train] dataset examples: {len(ds)}")

    targs = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=cfg["train"]["per_device_batch_size"],
        gradient_accumulation_steps=cfg["train"]["gradient_accumulation_steps"],
        learning_rate=cfg["train"]["learning_rate"],
        num_train_epochs=args.epochs or cfg["train"]["num_train_epochs"],
        max_steps=args.max_steps if args.max_steps is not None
        else cfg["train"]["max_steps"] or -1,
        logging_steps=cfg["train"]["logging_steps"],
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=cfg["train"]["seed"],
    )

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=collator)
    trainer.train()

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[train] saved LoRA adapter to {output_dir}")

    if args.use_zct_shm or cfg["zct"]["use_shm"]:
        try:
            stage_adapter_through_shm(model, cfg["zct"]["buffer_mib"])
        except Exception as exc:  # demo path; never fail training on this
            print(f"[zct] staging skipped: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
