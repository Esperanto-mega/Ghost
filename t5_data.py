"""Prompt-free SID sequences for the small, randomly initialized T5 backbone."""

import hashlib
import json
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from data import SeqRecDataset


def index_fingerprint(indices):
    return hashlib.sha256(json.dumps(indices, sort_keys=True).encode()).hexdigest()


class SIDVocabulary:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, indices, num_user_tokens=2000):
        self.tokens = sorted({token for sid in indices.values() for token in sid})
        self.token_ids = {token: i + 2 for i, token in enumerate(self.tokens)}
        self.num_user_tokens = num_user_tokens
        self.user_offset = len(self.tokens) + 2
        self.item_tokens = {item: [self.token_ids[t] for t in sid]
                            for item, sid in indices.items()}
        self.items = {tuple(tokens): item for item, tokens in self.item_tokens.items()}
        if not indices or any(not sid for sid in indices.values()):
            raise ValueError("The SID index must contain nonempty item identifiers")
        if len(self.items) != len(indices):
            raise ValueError("Item SIDs must be unique, including collision-resolution tokens")
        if num_user_tokens < 1:
            raise ValueError("num_user_tokens must be positive")
        self.max_sid_length = max(map(len, self.item_tokens.values()))
        self.prefixes = {}
        for tokens in self.item_tokens.values():
            path = tokens + [self.eos_token_id]
            for i, token in enumerate(path):
                self.prefixes.setdefault(tuple(path[:i]), set()).add(token)
        self.prefixes = {key: sorted(value) for key, value in self.prefixes.items()}

    def __len__(self):
        return self.user_offset + self.num_user_tokens

    def user_token(self, user):
        # Stable across processes, Python versions, and resumed training.
        hashed = int.from_bytes(hashlib.sha256(str(user).encode()).digest()[:8], "big")
        return self.user_offset + hashed % self.num_user_tokens

    def check_config(self, config, indices):
        if (config.ghost_sid_tokens != self.tokens
                or config.ghost_index_fingerprint != index_fingerprint(indices)
                or config.ghost_num_user_tokens != self.num_user_tokens
                or config.vocab_size != len(self)):
            raise ValueError("Checkpoint and SID index/vocabulary do not match")

    def prefix_allowed_tokens(self, batch_id, sequence):
        prefix = sequence.tolist()[1:]  # T5 starts decoding with PAD.
        if self.eos_token_id in prefix:
            return [self.eos_token_id]
        return self.prefixes.get(tuple(prefix), [self.eos_token_id])

    def decode_item(self, sequence):
        tokens = sequence.tolist()[1:]
        if self.eos_token_id not in tokens:
            return None
        return self.items.get(tuple(tokens[:tokens.index(self.eos_token_id)]))


def load_t5_data(args):
    directory = Path(args.data_path) / args.dataset
    args.index_file = args.index_file or str(directory / f"{args.dataset}.RQK.index.json")
    args.inter_file = args.inter_file or str(directory / f"{args.dataset}.inter.json")
    args.head_items = args.head_items or str(directory / f"{args.dataset}.head.json")
    with open(args.index_file) as f:
        indices = json.load(f)
    with open(args.inter_file) as f:
        interactions = {user: list(map(str, items)) for user, items in json.load(f).items()}
    for user, items in interactions.items():
        if len(items) < 3:
            raise ValueError(f"User {user} needs at least three interactions for leave-one-out")
        if any(item not in indices for item in items):
            raise ValueError(f"User {user} contains an item missing from the SID index")
    return indices, interactions


class T5SeqRecDataset(SeqRecDataset):
    """Reuse Ghost's AUO pool builder/cache, with integer IDs instead of text prompts."""

    def __init__(self, args, indices, interactions, vocabulary, mode="train"):
        self.args, self.indices, self.inters = args, indices, interactions
        self.vocabulary, self.mode = vocabulary, mode
        self.max_his_len = args.max_his_len
        if self.max_his_len < 1:
            raise ValueError("max_his_len must be positive")
        self.records = []
        for user, items in interactions.items():
            if mode == "train":
                positions = range(1, len(items) - 2)
            elif mode == "valid":
                positions = [len(items) - 2]
            elif mode == "test":
                positions = [len(items) - 1]
            else:
                raise ValueError(f"Unknown split: {mode}")
            self.records.extend((user, position) for position in positions)
        if not self.records:
            raise ValueError(f"No {mode} examples")
        self.hard_negative_map = None
        if mode == "train" and args.ul_alpha > 0:
            self.embedding_file = args.embed_file
            self.negative_k = args.negative_k
            self.data_path = str(Path(args.data_path) / args.dataset)
            if not self.embedding_file or self.negative_k < 1:
                raise ValueError("AUO needs --embed_file and a positive --negative_k; use --ul_alpha 0 for NLL only")
            with open(args.head_items) as f:
                self.head_items = set(map(int, json.load(f)))
            self.hard_negative_map = {}
            self._load_hard_negative_pool()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        user, position = self.records[index]
        items = self.inters[user]
        history = items[max(0, position - self.max_his_len):position]
        vocab = self.vocabulary
        input_ids = [vocab.user_token(user)]
        for item in history:
            input_ids.extend(vocab.item_tokens[item])
        input_ids.append(vocab.eos_token_id)
        result = {"input_ids": input_ids,
                  "labels": vocab.item_tokens[items[position]] + [vocab.eos_token_id]}
        if self.hard_negative_map is not None:
            negative = random.choice(self.hard_negative_map[items[position]])
            result["negative_labels"] = vocab.item_tokens[negative] + [vocab.eos_token_id]
        return result


class T5SIDCollator:
    def __call__(self, batch):
        def pad(key, value):
            rows = [torch.tensor(row.get(key, []), dtype=torch.long) for row in batch]
            return pad_sequence(rows, batch_first=True, padding_value=value)

        inputs = pad("input_ids", SIDVocabulary.pad_token_id)
        result = {"input_ids": inputs, "attention_mask": inputs.ne(0).long(),
                  "labels": pad("labels", -100)}
        if any("negative_labels" in row for row in batch):
            result["negative_labels"] = pad("negative_labels", -100)
        return result
