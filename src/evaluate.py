"""Ranking metrics.

Two protocols:
  * sampled: rank the held out pin against the 99 fixed negatives (the NCF paper protocol),
    report HR@10 and NDCG@10. Comparable with published numbers.
  * full: rank the held out pin against all ~10k pins, hiding pins the user already saved.
    Report Recall@10. Harder and closer to production. With one held out pin per user,
    Recall@10 is the share of users whose held out pin lands in their top 10.
"""
import numpy as np
import torch


def sampled_metrics(score_fn, test, negatives, k=10):
    users = torch.from_numpy(test[:, 0])
    cands = torch.from_numpy(np.concatenate([test[:, 1:2], negatives], axis=1))  # col 0 = positive
    scores = score_fn(users, cands)  # (n_users, 100)
    rank = (scores[:, 1:] > scores[:, :1]).sum(1)  # how many negatives beat the positive
    hit = (rank < k).float()
    ndcg = torch.where(rank < k, 1.0 / torch.log2(rank.float() + 2), torch.zeros_like(hit))
    return {"HR@10": hit.mean().item(), "NDCG@10": ndcg.mean().item()}


def full_recall(all_scores_fn, train, test, n_items, k=10, chunk=4096):
    seen = {}
    for u, i in train:
        seen.setdefault(int(u), []).append(int(i))
    hits = 0
    for start in range(0, len(test), chunk):
        block = test[start:start + chunk]
        users = torch.from_numpy(block[:, 0])
        scores = all_scores_fn(users)  # (b, n_items)
        for row, u in enumerate(block[:, 0]):
            scores[row, seen.get(int(u), [])] = -float("inf")
        topk = scores.topk(k, dim=1).indices
        hits += (topk == torch.from_numpy(block[:, 1:2])).any(1).sum().item()
    return {"Recall@10": hits / len(test)}
