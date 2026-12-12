import math

def get_topk_results(predictions, scores, targets, k, all_items=None):
    results = []
    B = len(targets)
    predictions = [_.split("Response:")[-1] for _ in predictions]
    predictions = [_.strip().replace(" ","") for _ in predictions]
    
    # print('predictions:',predictions)
    # print('targets:',targets)

    if all_items is not None:
        for i, seq in enumerate(predictions):
            if seq not in all_items:
                scores[i] = -1000
                
    # print('scores:', scores)

    for b in range(B):
        batch_seqs = predictions[b * k: (b + 1) * k]
        batch_scores = scores[b * k: (b + 1) * k]

        pairs = [(a, b) for a, b in zip(batch_seqs, batch_scores)]
        sorted_pairs = sorted(pairs, key=lambda x: x[1], reverse=True)
        target_item = targets[b]
        one_hits = []
        one_items = []
        for sorted_pred in sorted_pairs:
            one_items.append(sorted_pred[0])
            if sorted_pred[0] == target_item:
                one_hits.append(1)
            else:
                one_hits.append(0)

        results.append({
            "hits": one_hits,
            "items": one_items
            })
        
    # print('results:',results)

    return results

def get_metrics_results(topk_results, metrics):
    res = {}
    for m in metrics:
        if m.lower().startswith("hit"):
            k = int(m.split("@")[1])
            res[m] = hit_k(topk_results, k)
        elif m.lower().startswith("ndcg"):
            k = int(m.split("@")[1])
            res[m] = ndcg_k(topk_results, k)
        else:
            raise NotImplementedError

    return res


def ndcg_k(topk_results, k):

    ndcg = 0.0
    for row in topk_results:
        res = row[:k]
        
        one_ndcg = 0.0
        for i in range(len(res)):
            one_ndcg += res[i] / math.log(i + 2, 2)
        ndcg += one_ndcg
    return ndcg


def hit_k(topk_results, k):
    hit = 0.0
    for row in topk_results:
        res = row[:k]
        if sum(res) > 0:
            hit += 1
    return hit


class EvaluationMetrics:
    """Additive statistics with the same layout on every rank, including empty shards."""

    def __init__(self, metrics):
        self.metrics = metrics
        self.sums = {f"{group}_{key}": 0 for group in ("Head", "Tail")
                     for key in ["count", *metrics]}
        for k in (1, 5, 10):
            for key in ("head", "tail", "items_head", "items_tail", "ARP"):
                self.sums[f"{key}@{k}"] = 0

    def update(self, results, targets, head_ids, tail_ids, popularity):
        for result, target in zip(results, targets):
            group = "Head" if target in head_ids else "Tail"
            self.sums[f"{group}_count"] += 1
            for metric, value in get_metrics_results([result["hits"]], self.metrics).items():
                self.sums[f"{group}_{metric}"] += value

            for k in (1, 5, 10):
                items = result["items"][:k]
                for name, ids in (("head", head_ids), ("tail", tail_ids)):
                    count = sum(item in ids for item in items)
                    self.sums[f"{name}@{k}"] += int(count > 0)
                    self.sums[f"items_{name}@{k}"] += count
                self.sums[f"ARP@{k}"] += sum(popularity.get(item, 0) for item in items)

    def compute(self, gh_head, gh_tail):
        # Divide and take absolute values only after summing across ranks.
        sums = self.sums
        total = int(sums["Head_count"] + sums["Tail_count"])
        results = {}
        for metric in self.metrics:
            results[metric] = (sums[f"Head_{metric}"] + sums[f"Tail_{metric}"]) / total
            for group in ("Head", "Tail"):
                count = sums[f"{group}_count"]
                if count:
                    results[f"{group}_{metric}"] = sums[f"{group}_{metric}"] / count

        for k in (1, 5, 10):
            for name, gh in (("head", gh_head), ("tail", gh_tail)):
                count = int(sums[f"{name}@{k}"])
                results[f"{name}@{k}"] = f"{count}/{total}={count/total:.6f}"
                results[f"GU_{name}@{k}"] = sums[f"items_{name}@{k}"] / (total * k) - gh
            results[f"MGU@{k}"] = 0.5 * (abs(results[f"GU_head@{k}"]) + abs(results[f"GU_tail@{k}"]))
            results[f"ARP@{k}"] = sums[f"ARP@{k}"] / (total * k)
        return results

