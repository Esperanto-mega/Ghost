import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, T5ForConditionalGeneration

from t5_data import SIDVocabulary, T5SeqRecDataset, T5SIDCollator, load_t5_data
from t5_model import GhostT5ForConditionalGeneration, tiger_config
from train_t5 import parse_args, train, GhostT5Trainer
from test_t5 import evaluate, parse_args as eval_args, ranked_items


def tiny_config(*args, **kwargs):
    config = tiger_config(*args, **kwargs)
    config.update(dict(d_model=16, d_ff=32, d_kv=8, num_heads=2,
                       num_layers=1, num_decoder_layers=1, dropout_rate=0.0))
    return config


class T5BackboneTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        directory = self.root / "Tiny"
        directory.mkdir()
        self.index = {str(i): [f"<a_{i % 6}>", "<b_0>"]
                      + ([f"<e_{i}>"] if i >= 6 else []) + ["<p_0>"]
                      for i in range(12)}
        self.inters = {"u": [0, 6, 1, 7, 2, 8], "v": [5, 4, 3, 2, 1]}
        (directory / "Tiny.RQK.index.json").write_text(json.dumps(self.index))
        (directory / "Tiny.inter.json").write_text(json.dumps(self.inters))
        (directory / "Tiny.head.json").write_text(json.dumps(list(range(6))))
        torch.save(torch.randn(12, 8), directory / "emb.pt")
        self.args = parse_args([
            "--data_path", str(self.root), "--dataset", "Tiny",
            "--output_dir", str(self.root / "model"),
            "--embed_file", str(directory / "emb.pt"),
            "--max_steps", "2", "--save_steps", "1", "--logging_steps", "1",
            "--per_device_batch_size", "2", "--use_cpu",
        ])
        self.indices, self.interactions = load_t5_data(self.args)
        self.vocab = SIDVocabulary(self.index)

    def test_splits_whole_item_truncation_and_auo_sampling(self):
        self.args.max_his_len = 2
        dataset = T5SeqRecDataset(self.args, self.indices, self.interactions, self.vocab)
        self.assertEqual(dataset.records, [("u", 1), ("u", 2), ("u", 3), ("v", 1), ("v", 2)])
        for i, (user, position) in enumerate(dataset.records):
            sample = dataset[i]
            target = self.interactions[user][position]
            self.assertEqual(sample["labels"], self.vocab.item_tokens[target] + [1])
            negative = self.vocab.items[tuple(sample["negative_labels"][:-1])]
            self.assertNotEqual(int(negative) < 6, int(target) < 6)
        sample = dataset[2]
        self.assertEqual(sample["input_ids"], [self.vocab.user_token("u")]
                         + self.vocab.item_tokens["6"] + self.vocab.item_tokens["1"] + [1])
        for mode, target, history in (("valid", "2", ["1", "7"]),
                                       ("test", "8", ["7", "2"])):
            row = T5SeqRecDataset(self.args, self.indices, self.interactions, self.vocab, mode)[0]
            self.assertNotIn("negative_labels", row)
            self.assertEqual(row["labels"], self.vocab.item_tokens[target] + [1])
            self.assertEqual(row["input_ids"], [self.vocab.user_token("u")]
                             + sum((self.vocab.item_tokens[item] for item in history), []) + [1])
        self.args.ul_alpha = 0
        self.args.embed_file = None
        self.assertNotIn("negative_labels", T5SeqRecDataset(
            self.args, self.indices, self.interactions, self.vocab)[0])

    def test_token_mean_loss_and_gradients_match_separate_forwards(self):
        config = tiny_config(self.vocab, self.index)
        model = GhostT5ForConditionalGeneration(config).eval()
        batch = T5SIDCollator()([
            {"input_ids": [self.vocab.user_token("u"), 2, 3, 1],
             "labels": [4, 5, 1], "negative_labels": [6, 7, 8, 1]},
            {"input_ids": [self.vocab.user_token("v"), 6, 1],
             "labels": [6, 7, 8, 1], "negative_labels": [4, 1]},
            {"input_ids": [self.vocab.user_token("w"), 7, 1], "labels": [8, 1]},
        ])
        pos = T5ForConditionalGeneration.forward(model, input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"], labels=batch["labels"], use_cache=False)
        negatives = batch["negative_labels"][:2]
        neg = T5ForConditionalGeneration.forward(model, input_ids=batch["input_ids"][:2],
                    attention_mask=batch["attention_mask"][:2], labels=negatives, use_cache=False)
        mask = negatives.ne(-100)
        p = F.softmax(neg.logits.float()[mask], -1).gather(1, negatives[mask].unsqueeze(1)).squeeze(1)
        expected = pos.loss + config.ghost_ul_alpha * -(1 - p).clamp_min(1e-5).log().mean()
        calls = []
        hook = model.encoder.register_forward_hook(lambda *args: calls.append(1))
        actual = model(**batch)
        hook.remove()
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(actual.loss, expected)
        parameters = tuple(model.parameters())
        for a, b in zip(torch.autograd.grad(actual.loss, parameters),
                        torch.autograd.grad(expected, parameters)):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        batch["negative_labels"].fill_(-100)
        torch.testing.assert_close(model(**batch).loss, pos.loss)

    def test_checkpoint_and_variable_length_beam_search(self):
        model = GhostT5ForConditionalGeneration(tiny_config(self.vocab, self.index)).eval()
        path = self.root / "saved"
        model.save_pretrained(path)
        restored = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
        self.assertIsInstance(restored, T5ForConditionalGeneration)
        self.vocab.check_config(restored.config, self.index)
        changed = dict(self.index)
        changed["0"], changed["1"] = changed["1"], changed["0"]
        with self.assertRaisesRegex(ValueError, "do not match"):
            SIDVocabulary(changed).check_config(restored.config, changed)
        batch = T5SIDCollator()([{"input_ids": [200, 2, 3, 1], "labels": [2, 3, 1]},
                                 {"input_ids": [201, 4, 1], "labels": [4, 1]}])
        torch.testing.assert_close(model(**batch).logits, restored(**batch).logits)
        generated = restored.generate(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            num_beams=12, num_return_sequences=12,
            max_new_tokens=self.vocab.max_sid_length + 1,
            prefix_allowed_tokens_fn=self.vocab.prefix_allowed_tokens,
        )
        for items in ranked_items(generated, self.vocab, 2, 12):
            self.assertEqual(set(items), set(self.index))
            self.assertEqual(len(items), 12)
        for item in ("0", "6"):
            tokens = self.vocab.item_tokens[item]
            self.assertEqual(self.vocab.decode_item(torch.tensor([0] + tokens + [1, 0])), item)
            self.assertIsNone(self.vocab.decode_item(torch.tensor([0] + tokens)))

    @patch("t5_data.random.choice", side_effect=lambda candidates: candidates[0])
    def test_train_save_resume_and_full_evaluation(self, choose_negative):
        # Fix sampled negatives to isolate optimizer/model state restoration from
        # Trainer's prefetch-before-RNG-restore ordering on a resumed dataloader.
        self.args.gradient_checkpointing = True
        with patch("train_t5.tiger_config", side_effect=tiny_config):
            trainer = train(self.args)
        self.assertEqual(trainer.state.global_step, 2)
        self.assertTrue(math.isfinite(trainer.state.best_metric))
        self.args.resume_from_checkpoint = str(Path(self.args.output_dir) / "checkpoint-2")
        self.args.max_steps = 3
        resumed = train(self.args)
        self.assertEqual(resumed.state.global_step, 3)
        args = eval_args(["--data_path", str(self.root), "--dataset", "Tiny",
                          "--ckpt_path", self.args.output_dir, "--device", "cpu"])
        results = evaluate(args)
        self.assertEqual(results["recall@5"], results["hit@5"])
        for metric in ("recall@5", "recall@10", "ndcg@5", "ndcg@10"):
            self.assertTrue(0 <= results[metric] <= 1)
        self.args.resume_from_checkpoint = None
        self.args.output_dir = str(self.root / "uninterrupted")
        with patch("train_t5.tiger_config", side_effect=tiny_config):
            uninterrupted = train(self.args)
        for actual, expected in zip(resumed.model.parameters(), uninterrupted.model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_tiger_dimensions_and_schedule(self):
        config = tiger_config(self.vocab, self.index)
        self.assertEqual((config.num_layers, config.num_decoder_layers, config.d_model,
                          config.num_heads, config.d_kv, config.d_ff), (4, 4, 128, 6, 64, 1024))
        trainer = object.__new__(GhostT5Trainer)
        trainer.lr_scheduler = None
        trainer.optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.01)
        schedule = trainer.create_scheduler(200000).lr_lambdas[0]
        self.assertEqual(schedule(0), 1)
        self.assertEqual(schedule(10000), 1)
        self.assertEqual(schedule(40000), 0.5)


if __name__ == "__main__":
    unittest.main()
