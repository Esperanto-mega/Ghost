import unittest
from types import SimpleNamespace

from accelerate.data_loader import prepare_data_loader, skip_first_batches
from torch.utils.data import ConcatDataset, DataLoader

from data import SeqRecDataset
from length_sampler import seqrec_sampler


def history_dataset(max_history, repeats):
    dataset = SeqRecDataset.__new__(SeqRecDataset)
    dataset.mode = "train"
    dataset.his_sep = ", "
    dataset.max_his_len = max_history
    dataset.prompt_sample_num = repeats
    dataset.add_prefix = False
    dataset.indices = {"0": ["<a>"] * 5, "1": ["<b>"] * 7}
    dataset.inters = {i: [0, 1] * 9 + [0] for i in range(8)}
    dataset._remap_items()
    dataset.inter_data = dataset._process_train_data()
    return dataset


class LengthSamplerTest(unittest.TestCase):
    def setUp(self):
        self.dataset = ConcatDataset([history_dataset(3, 2), history_dataset(-1, 1)])
        self.tokenizer = SimpleNamespace(encode=lambda s, add_special_tokens: list(s))
        self.epoch = 0

    def sampler(self):
        return seqrec_sampler(self.dataset, self.tokenizer, 8, 42, lambda: self.epoch)

    def test_lengths_match_rendered_history_without_sampling(self):
        expected = []
        for dataset in self.dataset.datasets:
            for row in dataset.inter_data:
                history = row["inters"]
                length = history.count("<") + 2 * history.count(", ")
                expected.extend([length] * dataset.prompt_sample_num)
        self.assertEqual(self.sampler().lengths, expected)
        mixed = ConcatDataset([self.dataset.datasets[0], [0]])
        self.assertIsNone(seqrec_sampler(mixed, self.tokenizer, 8, 42, lambda: 0))

    def test_accelerate_shards_once_and_resumes_at_same_batch(self):
        def shard(rank):
            loader = DataLoader(range(len(self.dataset)), sampler=self.sampler(), batch_size=8)
            return prepare_data_loader(loader, num_processes=2, process_index=rank)

        loaders = [shard(rank) for rank in range(2)]
        first = list(self.sampler())
        self.epoch = 3
        shards = [[batch.tolist() for batch in loader] for loader in loaders]
        order = [i for pair in zip(*shards) for batch in pair for i in batch]
        self.assertEqual(order, list(self.sampler()))
        self.assertNotEqual(order, first)
        self.assertEqual(sorted(order), list(range(len(self.dataset))))
        resumed = skip_first_batches(shard(1), 3)
        self.assertEqual([batch.tolist() for batch in resumed], shards[1][3:])
