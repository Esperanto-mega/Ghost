import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Qwen2TokenizerFast

from collator import ULCollator


class SIDCollationTest(unittest.TestCase):
    def setUp(self):
        vocab = {"[PAD]": 0, "[UNK]": 1, "item": 2, ":": 3, "<eos>": 4}
        base = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        base.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer = Qwen2TokenizerFast(
            tokenizer_object=base, pad_token="[PAD]", unk_token="[UNK]",
            eos_token="<eos>", model_max_length=20,
        )
        self.tokenizer.add_tokens(["<a>", "<b>", "<c>"])
        self.index = {"1": ["<a>"], "2": ["<b>", "<c>"]}
        self.batch = [
            dict(input_ids="item:", labels="item:<a>", negative_labels="item:<b><c>"),
            dict(input_ids="item item item:", labels="item item item:<b><c>",
                 negative_labels="item item item:<a>"),
        ]

    def compare(self, only_response=True, expect_fast=True):
        args = SimpleNamespace(only_train_response=only_response)
        expected = ULCollator(args, self.tokenizer)(self.batch)
        collate = ULCollator(args, self.tokenizer, indices=self.index)
        with patch.object(self.tokenizer, "_batch_encode_plus", wraps=self.tokenizer._batch_encode_plus) as encode:
            actual = collate(self.batch)
        self.assertEqual(encode.call_count == 1, expect_fast)
        self.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key])

    def test_shared_prompts_and_right_truncation(self):
        for limit in (20, 5, 2):
            self.tokenizer.model_max_length = limit
            for only_response in (True, False):
                with self.subTest(limit=limit, only_response=only_response):
                    self.compare(only_response)

    def test_validation_and_mixed_negatives(self):
        del self.batch[0]["negative_labels"]
        self.compare(expect_fast=False)
        del self.batch[1]["negative_labels"]
        self.compare()

    def test_unsupported_text_or_tokenizer_settings(self):
        self.tokenizer.truncation_side = "left"
        self.compare(expect_fast=False)
        self.tokenizer.truncation_side = "right"
        self.batch[0]["labels"] = "item: item"
        self.compare(expect_fast=False)
