import argparse
import json
import os
from pathlib import Path

import sys
from typing import List

import torch
import transformers

from transformers import T5Tokenizer, T5Config, T5ForConditionalGeneration
from modeling_sid import SIDModel
from utils import *
from collator import Collator


def save_sid_metadata(directory, metadata):
    """Write alongside weights so an interrupted run can be resumed safely."""
    destination = Path(directory) / "sid_metadata.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary.replace(destination)


class SIDMetadataCallback(transformers.TrainerCallback):
    def __init__(self, metadata):
        self.metadata = dict(metadata)

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            save_sid_metadata(checkpoint, self.metadata)
        return control


def train(args):

    set_seed(args.seed)
    device = select_device(args)
    if args.epochs < 1 or args.per_device_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("epochs, batch size, and gradient accumulation must be positive")
    if int(os.environ.get("LOCAL_RANK", 0)) == 0 and os.path.isdir(args.output_dir) and os.listdir(args.output_dir) and not args.resume_from_checkpoint:
        raise FileExistsError("Output directory is not empty; use a new run directory or explicit resume checkpoint")
    ensure_dir(args.output_dir)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    if local_rank == 0:
        print(vars(args))

    config = (T5Config.from_json_file(args.model_config) if args.model_config else
              T5Config.from_pretrained(args.base_model, local_files_only=True))
    tokenizer = T5Tokenizer.from_pretrained(
        args.base_model, model_max_length=args.model_max_length, local_files_only=True, legacy=True,
    )

    train_data, valid_data = load_datasets(args)
    sid_metadata = sid_checkpoint_metadata(args, valid_data.indices)
    if args.resume_from_checkpoint:
        validate_sid_checkpoint_metadata(args.resume_from_checkpoint, sid_metadata)
    add_num = tokenizer.add_tokens(train_data.datasets[0].get_new_tokens())
    config.vocab_size = len(tokenizer)
    if local_rank == 0:
        print("add {} new token.".format(add_num))
        print("data num:", len(train_data))
        tokenizer.save_pretrained(args.output_dir)
        config.save_pretrained(args.output_dir)
        print("validation data num:", len(valid_data))


    collator = Collator(args, tokenizer)
    model = SIDModel(config)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    if local_rank == 0:
        print(model)


    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=transformers.TrainingArguments(
            seed=args.seed,
            per_device_train_batch_size=args.per_device_batch_size,
            per_device_eval_batch_size=args.per_device_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_ratio=args.warmup_ratio,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            fp16=args.fp16,
            bf16=args.bf16,
            use_cpu=device.type == "cpu",
            logging_steps=args.logging_step,
            optim=args.optim,
            eval_strategy=args.save_and_eval_strategy,
            save_strategy=args.save_and_eval_strategy,
            eval_steps=args.save_and_eval_steps,
            save_steps=args.save_and_eval_steps,
            output_dir=args.output_dir,
            save_total_limit=2,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False if ddp else None,
            report_to=[],
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            dataloader_num_workers=0,
            dataloader_pin_memory=device.type == "cuda",
            remove_unused_columns=False,
            eval_delay=0,
        ),
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=[SIDMetadataCallback(sid_metadata)],
    )
    model.config.use_cache = False


    trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint,
    )

    trainer.save_state()
    model.config.use_cache = True
    trainer.save_model(output_dir=args.output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        save_sid_metadata(args.output_dir, {
            **sid_metadata,
            "best_model_checkpoint": os.path.basename(trainer.state.best_model_checkpoint or ""),
            "best_validation_loss": trainer.state.best_metric,
        })
    return {"output_dir": args.output_dir, "best_validation_loss": trainer.state.best_metric}




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a T5 recommender on fixed semantic IDs')
    parser = parse_global_args(parser)
    parser = parse_train_args(parser)
    parser = parse_dataset_args(parser)

    args = parser.parse_args()
    
    train(args)
