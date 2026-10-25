import argparse
import json
import os
import sys
from typing import List

import torch
import transformers
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import T5Tokenizer
from modeling_sid import SIDModel

from utils import *
from collator import TestCollator
from evaluate import get_topk_results, get_metrics_results
from generation_trie import Trie


def test(args):

    set_seed(args.seed)
    print(vars(args))

    device = select_device(args)
    config_path = os.path.join(args.ckpt_path, "sid_metadata.json")
    with open(config_path) as handle:
        metadata = json.load(handle)
    args.num_levels = metadata["num_levels"]
    args.codebook_size = metadata["codebook_size"]
    args.max_his_len = metadata["max_his_len"]
    args.add_prefix = metadata["add_prefix"]
    tokenizer = T5Tokenizer.from_pretrained(args.ckpt_path, local_files_only=True, legacy=True)
    model = SIDModel.from_pretrained(args.ckpt_path, local_files_only=True).to(device)

    prompt_ids = [0]

    test_data = load_test_dataset(args)

    collator = TestCollator(args, tokenizer)
    all_items = test_data.get_all_items()
    if sid_mapping_digest(test_data.indices) != metadata["sid_digest"]:
        raise ValueError("SID mapping differs from the mapping used for this checkpoint")
    if args.num_beams < 1 or args.test_batch_size < 1:
        raise ValueError("num_beams and test_batch_size must be positive")
    num_beams = min(args.num_beams, len(all_items))
    metrics = [metric.strip() for metric in args.metrics.split(",")]
    get_metrics_results([], metrics)  # Validate metric names before generation.
    if min(max(int(metric.split("@")[1]) for metric in metrics), len(all_items)) > num_beams:
        raise ValueError("num_beams must cover the largest metric cutoff or the entire catalogue")


    candidate_trie = Trie(
        [
            [0] + tokenizer.encode(candidate)
            for candidate in sorted(all_items)
        ]
    )
    prefix_allowed_tokens = prefix_allowed_tokens_fn(candidate_trie)

    test_loader = DataLoader(test_data, batch_size=args.test_batch_size, collate_fn=collator,
                             shuffle=False, num_workers=0, pin_memory=device.type == "cuda")


    print("data num:", len(test_data))

    model.eval()

    all_prompt_results = []
    with torch.no_grad():
        for prompt_id in prompt_ids:

            
            test_loader.dataset.set_prompt(prompt_id)
            metrics_results = {}
            total = 0

            for step, batch in enumerate(tqdm(test_loader)):
                inputs = batch[0].to(device)
                targets = batch[1]
                total += len(targets)

                output = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=args.num_levels + 1,
                    # max_length=10,
                    prefix_allowed_tokens_fn=prefix_allowed_tokens,
                    num_beams=num_beams,
                    num_return_sequences=num_beams,
                    output_scores=True,
                    return_dict_in_generate=True,
                    early_stopping=True if num_beams > 1 else False,
                    use_cache=True,
                )
                output_ids = output["sequences"]
                scores = output.get("sequences_scores", torch.zeros(len(output_ids), device=device))

                output = tokenizer.batch_decode(
                    output_ids, skip_special_tokens=True
                )

                topk_res = get_topk_results(output,scores,targets,num_beams,
                                            all_items=all_items)

                batch_metrics_res = get_metrics_results(topk_res, metrics)
                # print(batch_metrics_res)

                for m, res in batch_metrics_res.items():
                    if m not in metrics_results:
                        metrics_results[m] = res
                    else:
                        metrics_results[m] += res

                # if (step+1)%10 == 0:
                temp={}
                for m in metrics_results:
                    temp[m] = metrics_results[m] / total
                print(temp)

            for m in metrics_results:
                metrics_results[m] = metrics_results[m] / total
            all_prompt_results.append(metrics_results)
            print("======================================================")
            print("Prompt {} results: ".format(prompt_id), metrics_results)
            print("======================================================")
            print("")

    mean_results = {}
    min_results = {}
    max_results = {}

    for m in metrics:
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

    save_data["split"] = args.split
    save_data["num_examples"] = len(test_data)
    save_data["sid_digest"] = metadata["sid_digest"]
    ensure_dir(os.path.dirname(os.path.abspath(args.results_file)))
    with open(args.results_file, "w") as f:
        json.dump(save_data, f, indent=4)
    return save_data



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate catalogue-constrained semantic-ID recommendation")
    parser = parse_global_args(parser)
    parser = parse_dataset_args(parser)
    parser = parse_test_args(parser)

    args = parser.parse_args()

    test(args)
