"""Train Ghost with a small T5 from scratch, without pretrained LM weights."""

import argparse
import math

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from transformers import Trainer, TrainingArguments, set_seed

from t5_data import SIDVocabulary, T5SeqRecDataset, T5SIDCollator, load_t5_data
from t5_model import GhostT5ForConditionalGeneration, tiger_config


class GhostT5Trainer(Trainer):
    def save_model(self, output_dir=None, _internal_call=False):
        super().save_model(output_dir, _internal_call=_internal_call)
        if _internal_call:
            # Every rank must see the directory before Trainer selects the best checkpoint.
            self.accelerator.wait_for_everyone()

    def _load_rng_state(self, checkpoint):
        # Transformers 4.51 also needs this allowlist on PyTorch 2.4/2.5.
        np_core = np._core if hasattr(np, "_core") else np.core
        allowed = [np_core.multiarray._reconstruct, np.ndarray, np.dtype,
                   type(np.dtype(np.uint32))]
        with torch.serialization.safe_globals(allowed):
            return super()._load_rng_state(checkpoint)

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            # TIGER's constant first 10k steps, then inverse-square-root decay.
            self.lr_scheduler = LambdaLR(
                optimizer or self.optimizer,
                lambda step: math.sqrt(10000 / max(step, 10000)),
            )
            self._created_lr_scheduler = True
        return self.lr_scheduler


def add_data_args(parser):
    parser.add_argument("--data_path", default="./data")
    parser.add_argument("--dataset", default="Instruments")
    parser.add_argument("--index_file")
    parser.add_argument("--inter_file")
    parser.add_argument("--head_items")
    return parser


def parse_args(argv=None):
    parser = add_data_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--embed_file", help="The item embedding tensor used for Ghost's AUO pool")
    parser.add_argument("--ul_alpha", type=float, default=0.1)
    parser.add_argument("--negative_k", type=int, default=5)
    parser.add_argument("--negative_cache_dir")
    parser.add_argument("--max_his_len", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=200000,
                        help="TIGER uses 200k steps for Beauty/Sports, 100k for Toys")
    parser.add_argument("--per_device_batch_size", type=int, default=256)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--save_steps", type=int, default=2000)
    parser.add_argument("--logging_steps", type=int, default=100)
    parser.add_argument("--resume_from_checkpoint")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def train(args):
    if args.ul_alpha < 0:
        raise ValueError("ul_alpha must be nonnegative")
    if args.max_steps < 1:
        raise ValueError("max_steps must be positive")
    set_seed(args.seed)
    indices, interactions = load_t5_data(args)
    vocabulary = SIDVocabulary(indices)
    if args.resume_from_checkpoint:
        model = GhostT5ForConditionalGeneration.from_pretrained(args.resume_from_checkpoint)
        vocabulary.check_config(model.config, indices)
        if (model.config.ghost_max_his_len != args.max_his_len
                or model.config.ghost_ul_alpha != args.ul_alpha):
            raise ValueError("Resume with the checkpoint's max_his_len and ul_alpha")
    else:
        model = GhostT5ForConditionalGeneration(tiger_config(
            vocabulary, indices, args.max_his_len, args.ul_alpha))
    train_data = T5SeqRecDataset(args, indices, interactions, vocabulary)
    valid_data = T5SeqRecDataset(args, indices, interactions, vocabulary, mode="valid")
    training_args = TrainingArguments(
        output_dir=args.output_dir, max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        optim="adafactor", bf16=args.bf16, use_cpu=args.use_cpu,
        gradient_checkpointing=args.gradient_checkpointing,
        eval_strategy="steps", save_strategy="steps",
        eval_steps=args.save_steps, save_steps=args.save_steps, save_total_limit=2,
        logging_steps=args.logging_steps, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        prediction_loss_only=True, remove_unused_columns=False, label_names=["labels"],
        ddp_find_unused_parameters=False, report_to="none", seed=args.seed,
    )
    trainer = GhostT5Trainer(model=model, args=training_args, data_collator=T5SIDCollator(),
                             train_dataset=train_data, eval_dataset=valid_data)
    # Match Ghost: separate positive/negative token means per microbatch.
    trainer.model_accepts_loss_kwargs = False
    if trainer.is_world_process_zero():
        print(f"Ghost T5: {sum(p.numel() for p in model.parameters()):,} parameters; "
              f"{len(vocabulary):,} tokens; {len(train_data):,} training examples")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)
    trainer.save_state()
    return trainer


if __name__ == "__main__":
    train(parse_args())
