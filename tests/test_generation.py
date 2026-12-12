import unittest
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from collator import TestCollator
from evaluate import EvaluationMetrics, get_topk_results
from test_ddp import generate_batch


class GenerationTest(unittest.TestCase):
    def setUp(self):
        backend = Tokenizer(models.WordLevel({f"t{i}": i for i in range(64)}))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="t0",
                                                  eos_token="t1", model_max_length=64)
        self.args = SimpleNamespace(num_beams=20, length_penalty=1.0)
        self.collate = TestCollator(self.args, self.tokenizer)
        self.rows = [{"input_ids": "t2 t3", "labels": "t3"},
                     {"input_ids": "t4 t5 t6 t7", "labels": "t7"}]

    def generate(self, model, rows, metrics=("hit@5",), items=None):
        inputs, targets = self.collate(rows)
        return generate_batch(model, self.tokenizer, inputs, targets, self.args, "cpu",
                              EvaluationMetrics(metrics).max_k, items, len(rows))

    def test_qwen_matches_full_ranked_beams_and_single_prompts(self):
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, sliding_window=None,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        )).eval()
        inputs, targets = self.collate(self.rows)
        self.assertEqual(inputs["attention_mask"].tolist(), [[0, 0, 1, 1], [1, 1, 1, 1]])
        for sample in (False, True):
            model.generation_config.do_sample = sample
            torch.manual_seed(17)
            full = model.generate(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                                  num_beams=20, num_return_sequences=20, max_new_tokens=10,
                                  output_scores=True, return_dict_in_generate=True, early_stopping=True)
            decoded = self.tokenizer.batch_decode(full.sequences[:, 4:], skip_special_tokens=True)
            ranked = get_topk_results(decoded, full.sequences_scores.tolist(), targets, 20)
            torch.manual_seed(17)
            results, _ = self.generate(model, self.rows)
            self.assertEqual(results, [{k: v[:10] for k, v in row.items()} for row in ranked])
            if not sample:
                self.assertEqual(results, [self.generate(model, [row])[0][0] for row in self.rows])

        model.generation_config.do_sample = False
        model.generation_config.repetition_penalty = 1.05
        results, _ = self.generate(model, self.rows)
        self.assertEqual(results, [self.generate(model, [row])[0][0] for row in self.rows])

    def test_metric_cutoff_and_filtered_reranking(self):
        def generate(input_ids, num_beams, num_return_sequences, output_scores, return_dict_in_generate, **kw):
            self.assertEqual(num_beams, 20)
            self.assertEqual(output_scores, return_dict_in_generate)
            n = num_return_sequences
            seqs = torch.cat([input_ids.repeat(n, 1), torch.arange(2, n+2)[:, None]], dim=1)
            if output_scores:
                return SimpleNamespace(sequences=seqs, sequences_scores=-torch.arange(n))
            return seqs

        model = SimpleNamespace(generate=generate)
        results, _ = self.generate(model, self.rows[:1], ["ndcg@15"])
        self.assertEqual(len(results[0]["items"]), 15)
        results, _ = self.generate(model, self.rows[:1], items={"t3", "t21"})
        self.assertEqual(results[0]["items"][:4], ["t3", "t21", "t2", "t4"])
        self.assertEqual(results[0]["hits"][:2], [1, 0])

    def test_oom_splits_without_dropping_users_or_reducing_beams(self):
        calls = []

        def generate(input_ids, attention_mask, num_beams, num_return_sequences, **kw):
            calls.append((tuple(input_ids.shape), num_beams))
            if len(input_ids) > 1:
                raise torch.cuda.OutOfMemoryError
            self.assertTrue(attention_mask.all())
            return torch.cat([input_ids, input_ids[:, -1:]], dim=1).repeat(num_return_sequences, 1)

        model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace(repetition_penalty=1.0))
        results, limit = self.generate(model, self.rows)
        self.assertEqual(limit, 1)
        self.assertEqual(calls, [((2, 4), 20), ((1, 2), 20), ((1, 4), 20)])
        self.assertEqual([r["hits"] for r in results], [[1] * 10] * 2)

        def fail(**kw):
            raise torch.cuda.OutOfMemoryError

        with self.assertRaises(torch.cuda.OutOfMemoryError):
            self.generate(SimpleNamespace(generate=fail), self.rows[:1])
