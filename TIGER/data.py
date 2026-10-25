import copy
import random
import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from tqdm import tqdm
from collections import defaultdict
import torch.distributed as dist
import logging
import re
import pdb
import json
import numpy as np
from transformers import T5Tokenizer


class BaseDataset(Dataset):

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.dataset = args.dataset
        self.data_path = os.path.join(args.data_path, self.dataset)

        self.max_his_len = args.max_his_len
        self.his_sep = args.his_sep
        self.index_file = args.index_file
        self.add_prefix = args.add_prefix

        self.new_tokens = None
        self.allowed_tokens = None
        self.all_items = None


    def _load_data(self):

        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)

    def get_new_tokens(self):

        if self.new_tokens is not None:
            return self.new_tokens

        # Register every codeword, including currently unused entries. This
        # preserves a fixed vocabulary across runs and regularization settings.
        self.new_tokens = [f"<{chr(97 + level)}_{code}>"
                           for level in range(self.args.num_levels)
                           for code in range(self.args.codebook_size)]

        return self.new_tokens

    def get_all_items(self):

        if self.all_items is not None:
            return self.all_items

        self.all_items = set()
        for index in self.indices.values():
            self.all_items.add("".join(index))

        return self.all_items

    def get_all_items_v2(self):
        return sorted(self.get_all_items())

    def get_prefix_allowed_tokens_fn(self, tokenizer):
        from generation_trie import Trie, prefix_allowed_tokens_fn
        trie = Trie([[tokenizer.pad_token_id] + tokenizer.encode(item)
                     for item in sorted(self.get_all_items())])
        return prefix_allowed_tokens_fn(trie)

    def _process_data(self):

        raise NotImplementedError



class SeqRecDataset(BaseDataset):
        
    def __init__(self, args, mode="train",
                 prompt_sample_num=1, prompt_id=0, sample_num=-1):
        super().__init__(args)

        self.mode = mode
        self.prompt_id = prompt_id
        self.sample_num = sample_num
        if sample_num != -1 and sample_num < 1:
            raise ValueError("sample_num must be positive or -1")


        # load data
        self._load_data()
        self._validate_data()
        self._remap_items()
        
        # load data
        if self.mode == 'train':
            self.inter_data = self._process_train_data()
        elif self.mode == 'valid':
            self.inter_data = self._process_valid_data()
        elif self.mode == 'test':
            self.inter_data = self._process_test_data()
        elif self.mode == 'test_ranking':
            self.inter_data = self._process_test_data_ids()
        else:
            raise NotImplementedError
        if self.sample_num > 0:
            if self.sample_num > len(self.inter_data):
                raise ValueError("sample_num exceeds the number of available examples")
            chosen = np.random.default_rng(args.seed).choice(len(self.inter_data), self.sample_num, replace=False)
            self.inter_data = [self.inter_data[int(index)] for index in chosen]

    def _validate_data(self):
        if not 1 <= self.args.num_levels <= 26 or self.args.codebook_size < 1:
            raise ValueError("num_levels must be in [1,26] and codebook_size positive")
        if self.max_his_len == 0 or self.max_his_len < -1:
            raise ValueError("max_his_len must be positive or -1")
        if not isinstance(self.indices, dict) or not self.indices:
            raise ValueError("SID index must be a nonempty item-to-token-list object")
        seen = set()
        for item, tokens in self.indices.items():
            if not isinstance(tokens, list) or len(tokens) != self.args.num_levels:
                raise ValueError(f"Item {item!r} has an invalid SID length")
            for level, token in enumerate(tokens):
                match = re.fullmatch(r"<([a-z])_(\d+)>", token) if isinstance(token, str) else None
                if not match or match.group(1) != chr(97 + level) or not 0 <= int(match.group(2)) < self.args.codebook_size or token != f"<{chr(97 + level)}_{int(match.group(2))}>":
                    raise ValueError(f"Item {item!r} has an invalid SID token")
            sid = tuple(tokens)
            if sid in seen:
                raise ValueError("Recommendation requires collision-free SIDs")
            seen.add(sid)
        if not isinstance(self.inters, dict) or not self.inters:
            raise ValueError("Interactions must be a nonempty user-to-item-sequence object")
        for user, items in self.inters.items():
            if not isinstance(items, list) or len(items) < 4:
                raise ValueError(f"User {user!r} needs at least four chronological interactions")
            if any(isinstance(item, bool) or not isinstance(item, (str, int)) for item in items):
                raise ValueError("Interaction item IDs must be strings or integers")
            if any(str(item) not in self.indices for item in items):
                raise ValueError(f"User {user!r} references an unknown catalogue item")

    def _load_data(self):

        with open(os.path.join(self.data_path, self.dataset + ".inter.json"), 'r') as f:
            self.inters = json.load(f)
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)

    def _remap_items(self):

        self.remapped_inters = dict()
        for uid, items in self.inters.items():
            new_items = ["".join(self.indices[str(i)]) for i in items]
            self.remapped_inters[uid] = new_items


    def _process_train_data(self):

        inter_data = []
        for uid  in self.remapped_inters:
            items = self.remapped_inters[uid][:-2]
            for i in range(1, len(items)):
                one_data = dict()
                # one_data["user"] = uid
                one_data["item"] = items[i]
                history = items[:i]
                if self.max_his_len > 0:
                    history = history[-self.max_his_len:]
                if self.add_prefix:
                    history = [str(k+1) + ". " + item_idx for k, item_idx in enumerate(history)]
                one_data["inters"] = "".join(history)
                inter_data.append(one_data)

        return inter_data
    
    def _process_valid_data(self):

        inter_data = []
        for uid in self.remapped_inters:
            items = self.remapped_inters[uid]
            one_data = dict()
            # one_data["user"] = uid
            one_data["item"] = items[-2]
            history = items[:-2]
            if self.max_his_len > 0:
                history = history[-self.max_his_len:]
            if self.add_prefix:
                history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
            one_data["inters"] = "".join(history)
            inter_data.append(one_data)

        return inter_data

    def _process_test_data(self):

        inter_data = []
        for uid in self.remapped_inters:
            # if uid not in cold_user:
            items = self.remapped_inters[uid]
            one_data = dict()
            # one_data["user"] = uid
            one_data["item"] = items[-1]
            history = items[:-1]
            if self.max_his_len > 0:
                history = history[-self.max_his_len:]
            if self.add_prefix:
                history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
            one_data["inters"] = "".join(history)
            inter_data.append(one_data)

        return inter_data
    
    def _process_test_data_ids(self):

        inter_data = []
        for uid in self.inters:
            # if uid not in cold_user:
            items = self.inters[uid]
            one_data = dict()
            # one_data["user"] = uid
            one_data["item"] = items[-1]
            history = items[:-1]
            if self.max_his_len > 0:
                history = history[-self.max_his_len:]
            if self.add_prefix:
                history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
            one_data["inters"] = history
            inter_data.append(one_data)

        return inter_data       
    

    def set_prompt(self, prompt_id):

        self.prompt_id = prompt_id

    def __len__(self):

        return len(self.inter_data)

    def __getitem__(self, index):


        d = self.inter_data[index]

        return dict(input_ids=d["inters"], labels=d["item"])