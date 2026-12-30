"""Evaluate a Ghost T5 checkpoint with valid-SID beam search and Ghost metrics."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, set_seed

from evaluate import EvaluationMetrics
from t5_data import SIDVocabulary, T5SeqRecDataset, T5SIDCollator, load_t5_data
from train_t5 import add_data_args


def ranked_items(sequences, vocabulary, batch_size, num_beams):
    results = []
    sequences = sequences.cpu()
    for row in range(batch_size):
        items = []
        for sequence in sequences[row * num_beams:(row + 1) * num_beams]:
            item = vocabulary.decode_item(sequence)
            if item is not None and item not in items:
                items.append(item)
        results.append(items)
    return results


def parse_args(argv=None):
    parser = add_data_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--results_file")
    parser.add_argument("--test_batch_size", type=int, default=64)
    parser.add_argument("--num_beams", type=int, default=20)
    parser.add_argument("--length_penalty", type=float, default=1.0)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def evaluate(args):
    if args.num_beams < 10:
        raise ValueError("num_beams must be at least 10 for Recall/NDCG@10")
    set_seed(args.seed)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if device_name == "mps" and world_size > 1:
        raise ValueError("Distributed evaluation requires CUDA or CPU")
    device = torch.device(f"cuda:{local_rank}" if device_name == "cuda" else device_name)
    if device_name == "cuda":
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if device_name == "cuda" else "gloo")

    indices, interactions = load_t5_data(args)
    model = T5ForConditionalGeneration.from_pretrained(
        args.ckpt_path, torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
    ).to(device).eval()
    vocabulary = SIDVocabulary(indices, model.config.ghost_num_user_tokens)
    vocabulary.check_config(model.config, indices)
    args.max_his_len = model.config.ghost_max_his_len
    dataset = T5SeqRecDataset(args, indices, interactions, vocabulary, mode=args.split)
    # Striding avoids DistributedSampler's duplicated users on uneven shards.
    shard = list(range(rank, len(dataset), world_size))
    shard.sort(key=lambda i: sum(len(vocabulary.item_tokens[item]) for item in
               interactions[dataset.records[i][0]][max(0, dataset.records[i][1] - args.max_his_len):
                                                   dataset.records[i][1]]), reverse=True)
    loader = DataLoader(Subset(dataset, shard), batch_size=args.test_batch_size,
                        collate_fn=T5SIDCollator())
    with open(args.head_items) as f:
        heads = set(map(str, json.load(f))) & indices.keys()
    tails = indices.keys() - heads
    popularity = Counter(item for items in interactions.values() for item in items[:-2])
    total_train = sum(popularity.values())
    head_share = sum(popularity[item] for item in heads) / total_train
    metrics = EvaluationMetrics(["hit@1", "hit@5", "hit@10", "ndcg@5", "ndcg@10"])

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"{args.split} rank {rank}"):
            labels = batch.pop("labels").tolist()
            targets = [vocabulary.items[tuple(t for t in row if t not in (-100, 1))]
                       for row in labels]
            sequences = model.generate(
                **{key: value.to(device) for key, value in batch.items()},
                num_beams=args.num_beams, num_return_sequences=args.num_beams,
                max_new_tokens=vocabulary.max_sid_length + 1,
                prefix_allowed_tokens_fn=vocabulary.prefix_allowed_tokens,
                length_penalty=args.length_penalty, early_stopping=True,
                do_sample=False, use_cache=True, output_scores=False,
                return_dict_in_generate=False,
            )
            predictions = ranked_items(sequences, vocabulary, len(targets), args.num_beams)
            results = [{"items": items[:metrics.max_k],
                        "hits": [int(item == target) for item in items[:metrics.max_k]]}
                       for items, target in zip(predictions, targets)]
            metrics.update(results, targets, heads, tails, popularity)

    if world_size > 1:
        sums = torch.tensor(list(metrics.sums.values()), dtype=torch.float64, device=device)
        dist.all_reduce(sums)
        metrics.sums = dict(zip(metrics.sums, sums.cpu().tolist()))
    results = metrics.compute(head_share, 1 - head_share)
    for k in (5, 10):
        results[f"recall@{k}"] = results[f"hit@{k}"]
    if rank == 0:
        output = {"checkpoint": args.ckpt_path, "split": args.split, "users": len(dataset),
                  "num_beams": args.num_beams, "length_penalty": args.length_penalty,
                  "constrained_sids": True, "mean_results": results}
        path = Path(args.results_file or Path(args.ckpt_path) / f"results_t5_{args.split}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(output, indent=2))
    if world_size > 1:
        dist.destroy_process_group()
    return results


if __name__ == "__main__":
    evaluate(parse_args())
