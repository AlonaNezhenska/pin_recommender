"""Two-tower retrieval model.

User tower and pin tower each map an ID to a 64-d vector. The score of a (user, pin)
pair is the cosine similarity of the two vectors. Because the towers are independent,
pin vectors can be precomputed and searched with approximate nearest neighbours,
which is how large scale recommenders do candidate generation.

Two training losses are available: in-batch sampled softmax with logQ correction
(the default) and BPR with uniformly sampled negatives.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    def __init__(self, n_ids: int, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.emb = nn.Embedding(n_ids, dim)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, ids):
        x = self.emb(ids)
        x = x + self.mlp(x)  # residual MLP keeps the raw ID signal
        return F.normalize(x, dim=-1)


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 64, temperature: float = 0.05):
        super().__init__()
        self.user_tower = Tower(n_users, dim)
        self.item_tower = Tower(n_items, dim)
        self.temperature = temperature

    def forward(self, users, items):
        return self.user_tower(users), self.item_tower(items)

    def in_batch_loss(self, u, v, item_ids, log_q):
        """Sampled softmax with in-batch negatives and logQ correction.

        Every other pin in the batch is a negative for this user. Popular pins show up
        as negatives far more often, so we subtract log(sampling probability) to stop
        the model from unfairly punishing them (Yi et al., RecSys 2019).
        """
        logits = u @ v.T / self.temperature
        logits = logits - log_q[item_ids][None, :]
        # the same pin can appear twice in a batch; do not treat its copy as a negative
        same = item_ids[None, :] == item_ids[:, None]
        same.fill_diagonal_(False)
        logits = logits.masked_fill(same, float("-inf"))
        labels = torch.arange(len(u), device=u.device)
        return F.cross_entropy(logits, labels)

    def bpr_loss(self, u, v_pos, v_neg):
        """Bayesian Personalised Ranking (Rendle et al., UAI 2009).

        A pairwise loss: for each (user, saved pin) pair, sample pins uniformly at random
        from the catalogue as negatives and push the saved pin's score above each of them,
        loss = -log sigmoid(s_pos - s_neg). Because negatives are drawn uniformly rather
        than from the batch, there is no popularity bias to correct, so no logQ term.

        u: (B, d)   v_pos: (B, d)   v_neg: (B, K, d)
        """
        s_pos = (u * v_pos).sum(-1, keepdim=True) / self.temperature  # (B, 1)
        s_neg = torch.einsum("bd,bkd->bk", u, v_neg) / self.temperature  # (B, K)
        return -F.logsigmoid(s_pos - s_neg).mean()
