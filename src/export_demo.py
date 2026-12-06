"""Export recommendations for a few users into demo/data.js so the demo page runs offline.

Exports every trained model it finds in results/ (softmax: two_tower.pt, BPR: two_tower_bpr.pt),
so the demo can switch between them for the same users.
"""
import json
from pathlib import Path

import numpy as np
import torch

from data import load
from model import TwoTower

ROOT = Path(__file__).resolve().parent.parent
N_USERS, N_HISTORY, N_RECS, N_SIMILAR = 12, 14, 30, 18
MODELS = {  # key -> (checkpoint, metrics file, label shown in the demo)
    "softmax": ("two_tower.pt", "metrics.json", "In-batch softmax"),
    "bpr": ("two_tower_bpr.pt", "metrics_bpr.json", "BPR"),
}


def embed(ckpt_path, n_users, n_items):
    ckpt = torch.load(ckpt_path)
    a = ckpt["args"]
    model = TwoTower(n_users, n_items, a["dim"], a["temperature"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    with torch.no_grad():
        return model.user_tower(torch.arange(n_users)), model.item_tower(torch.arange(n_items))


def top_recs(U, V, u, seen):
    scores = U[u] @ V.T
    scores[seen] = -float("inf")
    top = scores.topk(N_RECS)
    return [{"pin": int(i), "score": round(float(s), 3)} for s, i in zip(top.values, top.indices)]


def main():
    train, test, _, n_users, n_items = load()
    available = {k: v for k, v in MODELS.items() if (ROOT / "results" / v[0]).exists()}
    assert "softmax" in available, "train the default model first: python src/train.py"
    emb = {k: embed(ROOT / "results" / v[0], n_users, n_items) for k, v in available.items()}

    by_user = {}
    for u, i in train:
        by_user.setdefault(int(u), []).append(int(i))
    held_out = {int(u): int(i) for u, i in test}

    # pick users whose held out pin the main model found, plus a couple it missed, for an honest demo
    U, V = emb["softmax"]
    rng = np.random.default_rng(7)
    candidates = [u for u in rng.permutation(n_users)[:4000] if len(by_user.get(int(u), [])) >= 25]
    users, hits, misses = [], 0, 0
    for u in candidates:
        u = int(u)
        recs = top_recs(U, V, u, by_user[u])
        found = held_out[u] in [r["pin"] for r in recs[:10]]
        if (found and hits < N_USERS - 2) or (not found and misses < 2):
            hits += found
            misses += not found
            users.append({
                "id": u,
                "history": by_user[u][-N_HISTORY:],
                "heldOut": held_out[u],
                "recs": {k: top_recs(*emb[k], u, by_user[u]) for k in available},
            })
        if len(users) == N_USERS:
            break

    pins = {p for usr in users for p in usr["history"] + [r["pin"] for recs in usr["recs"].values() for r in recs]}
    similar = {k: {} for k in available}
    for k, (_, Vk) in emb.items():
        for p in pins:
            s = Vk[p] @ Vk.T
            s[p] = -float("inf")
            similar[k][p] = s.topk(N_SIMILAR).indices.tolist()

    models = {}
    for k, (_, metrics_file, label) in available.items():
        m = json.loads((ROOT / "results" / metrics_file).read_text())
        models[k] = {"label": label, "metrics": m["two_tower"], "bestEpoch": m["best_epoch"]}
    baseline = json.loads((ROOT / "results" / "metrics.json").read_text())["popularity_baseline"]
    out = {"users": users, "similar": similar, "models": models, "baseline": baseline, "nItems": n_items}
    (ROOT / "demo" / "data.js").write_text("window.DEMO = " + json.dumps(out) + ";\n")
    print(f"wrote demo/data.js with {len(users)} users, {len(pins)} pins, models: {', '.join(available)}")


if __name__ == "__main__":
    main()
