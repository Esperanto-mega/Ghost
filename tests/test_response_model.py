import tempfile
import unittest
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from finetune import ULTrainer
from response_model import Qwen2ForCausalLM, ResponseCollator


class ResponseProjectionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, sliding_window=None,
            use_cache=False, tie_word_embeddings=True,
        ))
        self.trainer = SimpleNamespace(processing_class=SimpleNamespace(pad_token_id=0), ul_alpha=0.1)
        self.batch = {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 2], [1, 4, 6, 2, 0, 0]]),
            "labels": torch.tensor([[-100, -100, -100, 7, 9, 2], [-100, -100, 6, 2, -100, -100]]),
        }
        self.batch["attention_mask"] = self.batch["input_ids"].ne(0).long()

    def pack(self):
        def collate(batch):
            return dict(batch)
        collate.tokenizer = self.trainer.processing_class
        return ResponseCollator(collate)(self.batch)

    def compare(self, reference, optimized):
        params = tuple(self.model.parameters())
        grad = torch.autograd.grad(reference, params)
        projected_grad = torch.autograd.grad(optimized, params)
        torch.testing.assert_close(reference, optimized)
        for a, b in zip(grad, projected_grad):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)

    def test_warmup_accumulation_and_standard_checkpoint(self):
        count = torch.tensor(13)
        self.compare(self.model(**self.batch, num_items_in_batch=count).loss,
                     self.model(**self.pack(), num_items_in_batch=count).loss)
        with tempfile.TemporaryDirectory() as path:
            self.model.save_pretrained(path)
            reloaded = AutoModelForCausalLM.from_pretrained(path)
            inputs = self.batch["input_ids"]
            torch.testing.assert_close(self.model(inputs).logits, reloaded(inputs).logits)

    def test_ul_different_lengths_and_missing_negatives(self):
        self.batch["negative_input_ids"] = torch.tensor([[1, 3, 5, 8, 2], [1, 4, 2, 0, 0]])
        self.batch["negative_attention_mask"] = self.batch["negative_input_ids"].ne(0).long()
        self.batch["negative_labels"] = torch.tensor([[-100, -100, -100, 8, 2], [-100]*5])
        for expected_rows in (7, 5):
            original = ULTrainer.compute_loss(self.trainer, self.model, self.batch)
            shapes = []
            hook = self.model.lm_head.register_forward_pre_hook(
                lambda module, args: shapes.append(args[0].shape))
            optimized = ULTrainer.compute_loss(self.trainer, self.model, self.pack())
            hook.remove()
            self.assertEqual(shapes, [(expected_rows, 16)])
            self.compare(original, optimized)
            self.batch["negative_labels"].fill_(-100)

    def test_truncation_with_no_remaining_target(self):
        self.batch["labels"].fill_(-100)
        loss = self.model(**self.pack()).loss
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(all(p.grad is not None and not p.grad.any() for p in self.model.parameters()))
