import torch
from torch.utils.data import ConcatDataset
from transformers.trainer_pt_utils import LengthGroupedSampler

from data import SeqRecDataset


class _HistorySampler(LengthGroupedSampler):
    def __init__(self, batch_size, lengths, seed, get_epoch):
        super().__init__(batch_size, lengths=lengths, generator=torch.Generator())
        self.seed = seed
        self.get_epoch = get_epoch

    def __iter__(self):
        # Accelerate can wrap the sampler without forwarding set_epoch on resume.
        self.generator.manual_seed(self.seed + self.get_epoch())
        return super().__iter__()


def seqrec_sampler(dataset, tokenizer, batch_size, seed, get_epoch):
    datasets = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
    if not all(isinstance(d, SeqRecDataset) and d.mode == "train" and not d.add_prefix for d in datasets):
        return None

    # Read the histories directly: __getitem__ draws a random prompt and negative.
    lengths = []
    for d in datasets:
        sep = len(tokenizer.encode(d.his_sep, add_special_tokens=False))
        for items in d.inters.values():
            # Hold out validation and test, then predict each item after the first.
            prefix = [0]
            for i, item in enumerate(items[:-3], start=1):
                prefix.append(prefix[-1] + len(d.indices[str(item)]) + sep)
                start = max(0, i - d.max_his_len) if d.max_his_len > 0 else 0
                lengths.extend([prefix[i] - prefix[start] - sep] * d.prompt_sample_num)

    # Give every rank the same global permutation. Accelerate shards the batches.
    return _HistorySampler(batch_size, lengths, seed, get_epoch)
