import math
import unittest

from torch.utils.data.distributed import DistributedSampler

from evaluate import EvaluationMetrics, get_topk_results
from test_ddp import evaluation_indices


class EvaluationTest(unittest.TestCase):
    def test_shards_cover_each_user_once(self):
        for n, workers in ((12, 3), (7, 3), (2, 4)):
            shards = [evaluation_indices(n, rank, workers) for rank in range(workers)]
            self.assertEqual(sorted(i for shard in shards for i in shard), list(range(n)))
            if n % workers == 0:
                for rank, shard in enumerate(shards):
                    original = DistributedSampler(range(n), workers, rank, drop_last=True)
                    self.assertEqual(shard, list(original))

    def test_uneven_shards_and_empty_rank(self):
        metrics = ["hit@1", "hit@5", "ndcg@5"]
        shards = [EvaluationMetrics(metrics) for _ in range(3)]
        for rank, target, items in [(0, "h", "hhxht"), (0, "h", "thtxt"), (1, "t", "hxtxx")]:
            results = get_topk_results(list(items), [5, 4, 3, 2, 1], [target], 5)
            shards[rank].update(results, [target], {"h"}, {"t"}, {"h": 3, "t": 1})

        # Aggregate by position, as with a SUM of the per-rank tensors.
        totals = [sum(row) for row in zip(*(shard.sums.values() for shard in shards))]
        merged = EvaluationMetrics(metrics)
        merged.sums = dict(zip(merged.sums, totals))
        results = merged.compute(0.5, 0.5)
        self.assertAlmostEqual(results["hit@1"], 1/3)
        self.assertEqual(results["Head_hit@1"], 0.5)
        self.assertEqual(results["Tail_hit@1"], 0.0)
        self.assertEqual(results["hit@5"], 1.0)
        self.assertAlmostEqual(results["Tail_ndcg@5"], 1/math.log2(4))
        self.assertAlmostEqual(results["MGU@1"], 1/6)
        self.assertAlmostEqual(results["ARP@5"], 20/15)
        self.assertEqual(results["head@1"], "2/3=0.666667")
        self.assertEqual(results["tail@5"], "3/3=1.000000")
