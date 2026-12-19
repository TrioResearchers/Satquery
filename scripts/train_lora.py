"""Fine-tune the LoRA adapter of ONE task with TRL, and save it to adapters/<task>/.

Written for Kaggle with two T4 GPUs (16 GB each, no bf16, so fp16). Start one process per GPU:

    torchrun --nproc_per_node 2 scripts/train_lora.py --task grounding --train data/train.jsonl

On one GPU use plain `python`. Model, LoRA and training values come from config.yaml; README.md
describes the JSONL format. The recipe follows Liquid's notebook `lfm3_vl_sft_with_trl.ipynb`
(github.com/Liquid4All/cookbook): base weights frozen in half precision, LoRA weights in float32,
loss only on the assistant's answer, sequences never cut.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from satquery import TASKS
from satquery.adapters import make_lora_config
from satquery.config import load_config
from satquery.data import read_training_rows


def make_dataset(path: str | Path, task: str) -> Any:
    """A datasets.Dataset with `messages` and `images`. Images are opened only when a batch needs them."""
    from datasets import Dataset, Image, List

    return Dataset.from_list(read_training_rows(path, task)).cast_column("images", List(Image()))


def make_training_args(cfg: dict[str, Any], output_dir: Path, has_eval: bool) -> Any:
    import torch
    from trl import SFTConfig

    training, dtype = cfg["training"], cfg["vlm"]["dtype"]
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("set vlm.dtype to float16 (T4) or bfloat16 for training")
    if dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("this GPU has no bf16 support; set vlm.dtype to float16")
    return SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=training["epochs"],
        per_device_train_batch_size=training["batch_size"],
        per_device_eval_batch_size=training["batch_size"],
        gradient_accumulation_steps=training["grad_accum"],
        learning_rate=float(training["learning_rate"]),
        lr_scheduler_type="cosine",
        warmup_steps=training["warmup_fraction"],  # a value below 1 is a fraction of all steps
        activation_checkpointing=True,  # the new name of gradient_checkpointing
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_length=None,  # cutting a sequence could cut image tokens
        assistant_only_loss=True,
        fp16=dtype == "float16",
        bf16=dtype == "bfloat16",
        logging_steps=training["logging_steps"],
        save_steps=training["save_steps"],
        save_total_limit=1,
        eval_strategy="epoch" if has_eval else "no",
        seed=training["seed"],
        report_to="none",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--train", required=True, help="JSONL file; rows of other tasks are skipped")
    parser.add_argument("--eval", help="optional JSONL file for the evaluation loss after each epoch")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", help="adapter folder, default <adapters.dir>/<task>")
    parser.add_argument("--checkpoints", default="checkpoints", help="folder for checkpoints during training")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # Read the data first: a bad row should fail before the model is loaded.
    train_dataset = make_dataset(args.train, args.task)
    eval_dataset = make_dataset(args.eval, args.task) if args.eval else None
    training_args = make_training_args(cfg, Path(args.checkpoints) / args.task, eval_dataset is not None)

    from trl import SFTTrainer

    from satquery.vlm import VLM

    # torchrun sets LOCAL_RANK; each process puts its own copy of the model on its own GPU.
    cfg["vlm"]["device"] = f"cuda:{os.environ.get('LOCAL_RANK', '0')}"
    vlm = VLM(cfg)
    trainer = SFTTrainer(
        model=vlm.model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=vlm.processor,
        peft_config=make_lora_config(vlm.model, cfg["adapters"]),
    )
    if trainer.is_world_process_zero():
        print(f"{len(train_dataset)} training examples for {args.task}")
        trainer.model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=args.resume)

    output = args.output or str(Path(cfg["adapters"]["dir"]) / args.task)
    trainer.save_model(output)  # writes the adapter only, not the base model
    if trainer.is_world_process_zero():
        print(f"saved the {args.task} adapter to {output}")


if __name__ == "__main__":
    main()
