"""Load Pinterest-20 into numpy arrays and a PyTorch Dataset."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load(data_dir: Path = DATA_DIR):
    train = np.loadtxt(data_dir / "pinterest-20.train.rating", dtype=np.int64, usecols=(0, 1))
    test = np.loadtxt(data_dir / "pinterest-20.test.rating", dtype=np.int64, usecols=(0, 1))
    negatives = []
    with open(data_dir / "pinterest-20.test.negative") as f:
        for line in f:
            negatives.append([int(x) for x in line.split("\t")[1:]])
    negatives = np.array(negatives, dtype=np.int64)  # shape (n_users, 99)

    n_users = int(max(train[:, 0].max(), test[:, 0].max())) + 1
    n_items = int(max(train[:, 1].max(), test[:, 1].max(), negatives.max())) + 1
    return train, test, negatives, n_users, n_items


class Interactions(Dataset):
    """Each sample is one positive (user, pin) pair. Negatives come from the rest of the batch."""

    def __init__(self, pairs: np.ndarray):
        self.users = torch.from_numpy(pairs[:, 0])
        self.items = torch.from_numpy(pairs[:, 1])

    def __len__(self):
        return len(self.users)

    def __getitem__(self, i):
        return self.users[i], self.items[i]
