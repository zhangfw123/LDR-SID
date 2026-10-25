import math
import re

def get_topk_results(predictions, scores, targets, k, all_items=None):
    if k < 1 or len(predictions) != len(targets) * k or len(scores) != len(predictions):
        raise ValueError("Prediction and score counts must equal batch_size * k")
    predictions = [prediction.strip().replace(" ", "") for prediction in predictions]
    results = []
    for b, target in enumerate(targets):
        pairs = zip(predictions[b * k:(b + 1) * k], scores[b * k:(b + 1) * k])
        pairs = sorted(pairs, key=lambda pair: float(pair[1]), reverse=True)
        seen, one_results = set(), []
        for prediction, score in pairs:
            if prediction in seen or (all_items is not None and prediction not in all_items):
                continue
            seen.add(prediction)
            one_results.append(int(prediction == target.strip().replace(" ", "")))
        results.append(one_results + [0] * (k - len(one_results)))
    return results

def get_topk_ranking_results(predictions, targets, k, all_items=None):
    results = []
    B = len(targets)

    for b in range(B):
        batch_seqs = predictions[b]
        target_item = targets[b]
        one_results = []
        for sorted_pred in batch_seqs[:k]:
            if sorted_pred == target_item:
                one_results.append(1)
            else:
                one_results.append(0)

        results.append(one_results)

    return results
def get_metrics_results(topk_results, metrics):
    if not metrics or len(set(metric.lower() for metric in metrics)) != len(metrics):
        raise ValueError("Metrics must be nonempty and unique")
    if any(not re.fullmatch(r"(?:hit|ndcg)@[1-9][0-9]*", metric.lower()) for metric in metrics):
        raise ValueError("Metrics must use hit@K or ndcg@K with positive integer K")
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
    """
    Since we apply leave-one-out, each user only have one ground truth item, so the idcg would be 1.0
    """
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

