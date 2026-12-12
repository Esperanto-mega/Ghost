import argparse
import json
import os
import sys
from collections import Counter

import torch
import transformers
import torch.distributed as dist
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from utils import *
from collator import TestCollator
from prompt import all_prompt
from evaluate import EvaluationMetrics, get_topk_results

def evaluation_indices(size, rank, world_size):
    # Match DistributedSampler's default seed and epoch without padding or dropping users.
    order = torch.randperm(size, generator=torch.Generator().manual_seed(0))
    return order[rank::world_size].tolist()


def test_ddp(args):

    set_seed(args.seed)
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        print(vars(args))

    device_map = {"": local_rank}
    device = torch.device("cuda",local_rank)

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt_path, trust_remote_code=True)
    if args.lora:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map=device_map,
        )
        model.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(
            model,
            args.ckpt_path,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
    else:
        print(f'Load checkpoint from {args.ckpt_path} ......')
        # config = AutoConfig.from_pretrained(args.ckpt_path)
        # config.tie_word_embeddings = False
        model = AutoModelForCausalLM.from_pretrained(
            args.ckpt_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map=device_map,
            # config=config,
        )
    
    if args.test_prompt_ids == "all":
        if args.test_task.lower() == "seqrec":
            prompt_ids = range(len(all_prompt["seqrec"]))
        elif args.test_task.lower() == "itemsearch":
            prompt_ids = range(len(all_prompt["itemsearch"]))
        elif args.test_task.lower() == "fusionseqrec":
            prompt_ids = range(len(all_prompt["fusionseqrec"]))
    else:
        prompt_ids = [int(_) for _ in args.test_prompt_ids.split(",")]

    test_data = load_test_dataset(args)
    if not len(test_data):
        raise ValueError("Evaluation dataset is empty")
    ddp_sampler = evaluation_indices(len(test_data), rank, world_size)

    collator = TestCollator(args, tokenizer)
    all_items = test_data.get_all_items()


    prefix_allowed_tokens = test_data.get_prefix_allowed_tokens_fn(tokenizer)


    test_loader = DataLoader(test_data, batch_size=args.test_batch_size, collate_fn=collator,
                             sampler=ddp_sampler, num_workers=2, pin_memory=True)
    
    # Every rank needs the same SID groups and training popularity for local scoring.
    with open(args.head_items, "r") as f:
        head_raw = set(map(str, json.load(f)))
    with open(args.tail_items, "r") as f:
        tail_raw = set(map(str, json.load(f)))

    index = test_data.indices
    head_ids = {"".join(index[i]) for i in head_raw if i in index}
    tail_ids = {"".join(index[i]) for i in tail_raw if i in index}
    popularity = Counter(str(item) for seq in test_data.inters.values() for item in seq[:-2])
    token_popularity = {"".join(index[i]): n for i, n in popularity.items() if i in index}

    if rank == 0:
        # GH describes the full training history and must not be summed over ranks.
        total_history = sum(popularity.values())
        GH_head = sum(popularity[i] for i in head_raw) / total_history if total_history else 0.0
        GH_tail = sum(popularity[i] for i in tail_raw) / total_history if total_history else 0.0
        print(f"Historical Interactions (except last 2): Total={total_history}")
        print(f"GH(head): {GH_head:.6f}, GH(tail): {GH_tail:.6f}")
        print(f"Head IDs Intersect Tail IDs: {len(head_ids & tail_ids)}")
        print(f"Head Items: {len(head_raw)}")
        print(f"Tail Items: {len(tail_raw)}")
        print("data num:", len(test_data))

    model.eval()

    metrics = args.metrics.split(",")
    all_prompt_results =[]
    with torch.no_grad():

        for prompt_id in prompt_ids:
            if rank == 0:
                print("Start prompt: ", prompt_id)

            test_loader.dataset.set_prompt(prompt_id)
            stats = EvaluationMetrics(metrics)
            for batch in tqdm(test_loader):
                inputs = batch[0].to(device)
                targets = batch[1] # 'targets' is semantic id
                # print('target:',targets)
                num_beams = args.num_beams
                while True:
                    try:
                        output = model.generate(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            max_new_tokens=10,
                            # prefix_allowed_tokens_fn=prefix_allowed_tokens,
                            num_beams=num_beams,
                            num_return_sequences=num_beams,
                            length_penalty=args.length_penalty,
                            output_scores=True,
                            return_dict_in_generate=True,
                            early_stopping=True,
                        )
                        break
                    except torch.cuda.OutOfMemoryError as e:
                        print("Out of memory!")
                        num_beams = num_beams -1
                        print("Beam:", num_beams)
                    except Exception:
                        raise RuntimeError

                output_ids = output["sequences"]
                scores = output["sequences_scores"]

                output = tokenizer.batch_decode(
                    output_ids, skip_special_tokens=True
                )

                topk_res = get_topk_results(output, scores, targets, num_beams,
                                            all_items=all_items if args.filter_items else None)

                stats.update(topk_res, targets, head_ids, tail_ids, token_popularity)

            # Independent shards can have different lengths, including zero batches.
            totals = torch.tensor(list(stats.sums.values()), dtype=torch.float64, device=device)
            dist.reduce(totals, dst=0, op=dist.ReduceOp.SUM)
            if rank == 0:
                stats.sums = dict(zip(stats.sums, totals.tolist()))
                metrics_results = stats.compute(GH_head, GH_tail)
                print(f"Dataset Target Distribution -> Head Targets: {int(stats.sums['Head_count'])}, "
                      f"Tail Targets: {int(stats.sums['Tail_count'])}")
                all_prompt_results.append(metrics_results)
                print("======================================================")
                print("Prompt {} results: ".format(prompt_id), metrics_results)
                print("======================================================")

    dist.destroy_process_group()

    if rank == 0:
        mean_results = {}
        min_results = {}
        max_results = {}

        all_metrics_to_summary = metrics + [f"Head_{m}" for m in metrics] + [f"Tail_{m}" for m in metrics] + [f"GU_head@{k}" for k in [1, 5, 10]] + [f"GU_tail@{k}" for k in [1, 5, 10]] + [f"MGU@{k}" for k in [1, 5, 10]] + [f"ARP@{k}" for k in [1, 5, 10]]
        
        for m in all_metrics_to_summary:
            if m in all_prompt_results[0]:
                all_res = [_[m] for _ in all_prompt_results]
                mean_results[m] = sum(all_res)/len(all_res)
                min_results[m] = min(all_res)
                max_results[m] = max(all_res)

        print("======================================================")
        print("Mean results: ", mean_results)
        print("Min results: ", min_results)
        print("Max results: ", max_results)
        print("======================================================")

        save_data={}
        save_data["test_prompt_ids"] = args.test_prompt_ids
        save_data["mean_results"] = mean_results
        save_data["min_results"] = min_results
        save_data["max_results"] = max_results
        save_data["all_prompt_results"] = all_prompt_results

        with open(args.results_file, "w") as f:
            json.dump(save_data, f, indent=4)
        print("Save file: ", args.results_file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLMRec_test")
    parser = parse_global_args(parser)
    parser = parse_dataset_args(parser)
    parser = parse_test_args(parser)   

    args = parser.parse_args()

    test_ddp(args)
