"""Train the two-tower model on Pinterest-20 and evaluate it against a popularity baseline.

Usage:  python src/train.py                 # in-batch softmax with logQ correction
        python src/train.py --loss bpr      # BPR with uniformly sampled negatives
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import Interactions, load
from evaluate import full_recall, sampled_metrics
from model import TwoTower

ROOT = Path(__file__).resolve().parent.parent


def evaluate_model(model, train, test, negatives, n_items):
    model.eval()
    with torch.no_grad():
        U = model.user_tower(torch.arange(model.user_tower.emb.num_embeddings))
        V = model.item_tower(torch.arange(n_items))
        sampled = sampled_metrics(lambda u, c: (U[u][:, None, :] * V[c]).sum(-1), test, negatives)
        full = full_recall(lambda u: U[u] @ V.T, train, test, n_items)
    model.train()
    return {**sampled, **full}


def evaluate_popularity(train, test, negatives, n_items):
    pop = torch.from_numpy(np.bincount(train[:, 1], minlength=n_items).astype(np.float32))
    sampled = sampled_metrics(lambda u, c: pop[c], test, negatives)
    full = full_recall(lambda u: pop.repeat(len(u), 1), train, test, n_items)
    return {**sampled, **full}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loss", choices=["softmax", "bpr"], default="softmax")
    p.add_argument("--neg", type=int, default=4, help="BPR only: random negatives per positive")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    full_train, test, negatives, n_users, n_items = load()
    print(f"{n_users:,} users  {n_items:,} pins  {len(full_train):,} training interactions")

    # Validation split: hold out one random training pin per user. We pick the best epoch on
    # this split so the test set is only touched once, at the end.
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(full_train))
    _, first = np.unique(full_train[order, 0], return_index=True)
    val_idx = order[first]
    mask = np.ones(len(full_train), dtype=bool)
    mask[val_idx] = False
    train, val = full_train[mask], full_train[val_idx]

    counts = np.bincount(train[:, 1], minlength=n_items).astype(np.float64) + 1
    log_q = torch.from_numpy(np.log(counts / counts.sum())).float()

    model = TwoTower(n_users, n_items, args.dim, args.temperature)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(Interactions(train), batch_size=args.batch, shuffle=True, drop_last=True)

    baseline = evaluate_popularity(full_train, test, negatives, n_items)
    print("popularity baseline:", {k: round(v, 4) for k, v in baseline.items()})

    history, best, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0, total = time.time(), 0.0
        for users, items in loader:
            u, v = model(users, items)
            if args.loss == "bpr":
                neg = torch.randint(n_items, (len(items), args.neg))
                loss = model.bpr_loss(u, v, model.item_tower(neg))
            else:
                loss = model.in_batch_loss(u, v, items, log_q)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            U = model.user_tower(torch.arange(n_users))
            V = model.item_tower(torch.arange(n_items))
            val_recall = full_recall(lambda u: U[u] @ V.T, train, val, n_items)["Recall@10"]
        model.train()
        row = {"epoch": epoch, "loss": round(total / len(loader), 4), "val_Recall@10": round(val_recall, 4),
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(row)
        if val_recall > best:
            best, bad = val_recall, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping: validation stopped improving after epoch {epoch - bad}")
                break

    model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda r: r["val_Recall@10"])["epoch"]
    final = evaluate_model(model, full_train, test, negatives, n_items)
    print(f"test metrics (best epoch {best_epoch}):", {k: round(v, 4) for k, v in final.items()})

    # softmax keeps the original file names (the demo reads them); BPR gets its own files
    suffix = "" if args.loss == "softmax" else f"_{args.loss}"
    (ROOT / "results").mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "n_users": n_users, "n_items": n_items, "args": vars(args)},
               ROOT / "results" / f"two_tower{suffix}.pt")
    with open(ROOT / "results" / f"metrics{suffix}.json", "w") as f:
        json.dump({"popularity_baseline": baseline, "two_tower": final, "best_epoch": best_epoch, "history": history,
                   "args": vars(args)}, f, indent=2)
    print(f"saved results/metrics{suffix}.json and results/two_tower{suffix}.pt")


if __name__ == "__main__":
    main()
