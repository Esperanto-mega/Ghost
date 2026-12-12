import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from data import SeqRecDataset


class NegativePoolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(
            dataset="tiny", data_path=root, index_file=root / "index.json",
            inter_file=root / "inter.json", head_items=root / "head.json",
            embed_file=root / "embed.pt", max_his_len=20, his_sep=", ",
            add_prefix=False, negative_k=2,
        )
        self.index = {"0": ["a"], "1": ["b"], "2": ["a", "b"], "3": ["c"], "4": ["d"]}
        self.args.index_file.write_text(json.dumps(self.index))
        self.args.head_items.write_text("[0,1]")
        self.args.inter_file.write_text('{"u":[0,2,1,4,3]}')
        self.embeddings = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0.8, 0.6], [0., 1.]])
        torch.save(self.embeddings, self.args.embed_file)
        self.cache = root / "tiny" / ".ghost-cache"

    def test_shared_cache_builds_once_and_preserves_sampling(self):
        with patch("data.torch.load", wraps=torch.load) as load:
            with ThreadPoolExecutor(2) as workers:
                first, second = workers.map(SeqRecDataset, [self.args] * 2)
            self.assertEqual(load.call_count, 1)
            warm = SeqRecDataset(self.args)
            self.assertEqual(load.call_count, 1)
        self.assertEqual(first.hard_negative_map, second.hard_negative_map)
        self.assertEqual(warm.hard_negative_map, first.hard_negative_map)
        # Item 2 is closest to 0 but shares its prefix. Items 3 and 4 keep cosine order.
        self.assertEqual(warm.hard_negative_map["0"], ["3", "4"])
        with patch("data.random.choice", return_value="4") as choice:
            self.assertEqual(warm._get_negative_item("0"), "d")
            choice.assert_called_once_with(["3", "4"])
        self.args.negative_cache_dir = "off"
        with patch("data.torch.load", wraps=torch.load) as load:
            self.assertEqual(SeqRecDataset(self.args).hard_negative_map, first.hard_negative_map)
            self.assertEqual(load.call_count, 1)

    def test_inputs_and_retrieval_parameters_invalidate_cache(self):
        self.args.negative_cache_dir = self.cache.parent / "other"
        SeqRecDataset(self.args)
        self.args.negative_k = 1
        SeqRecDataset(self.args)
        self.args.head_items.write_text("[0,2]")
        SeqRecDataset(self.args)
        self.args.index_file.write_text(json.dumps(dict(reversed(self.index.items()))))
        SeqRecDataset(self.args)
        torch.save(self.embeddings.flip(0), self.args.embed_file)
        dataset = SeqRecDataset(self.args)
        dataset._load_hard_negative_pool(candidate_pool_size=1)
        self.assertEqual(len(list(self.args.negative_cache_dir.glob("*.json"))), 6)
        self.assertFalse(self.cache.exists())

    def test_invalid_pool_is_rebuilt_before_sampling(self):
        expected = SeqRecDataset(self.args).hard_negative_map
        path, = self.cache.glob("*.json")
        for invalid in ("{", "{}", json.dumps({**expected, "0": ["0", "1"]})):
            path.write_text(invalid)
            self.assertEqual(SeqRecDataset(self.args).hard_negative_map, expected)
            self.assertEqual(json.loads(path.read_text()), expected)
        self.args.head_items.write_text("[]")
        with self.assertRaisesRegex(ValueError, "head and tail"):
            SeqRecDataset(self.args)
        self.args.embed_file = None
        with self.assertRaisesRegex(ValueError, "embed_file"):
            SeqRecDataset(self.args)
