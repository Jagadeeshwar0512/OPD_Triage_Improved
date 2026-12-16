"""Controlled red flag experiment on the existing H1 sparse feature matrix."""

import copy
import logging
import numpy as np
import torch
from torch import nn


def targets(strings, codes):
    return np.array(
        [[c in flags for c in codes] for flags in (set(s.split(";")) for s in strings)],
        dtype=bool,
    )


class Detector:
    def __init__(self, original, columns, network, weight, thresholds):
        self.original = original
        self.columns = columns
        self.network = network
        self.weight = weight
        self.thresholds = thresholds

    def neural_scores(self, x):
        with torch.inference_mode():
            return torch.cat(
                [
                    self.network(
                        torch.from_numpy(
                            x[i : i + 256, self.columns].toarray().astype("float32")
                        )
                    ).sigmoid()
                    for i in range(0, x.shape[0], 256)
                ]
            ).numpy()

    def predict_proba(self, x):
        lr = self.original.predict_proba(x)
        try:
            scores = (
                lr
                if not self.weight
                else lr * (1 - self.weight) + self.weight * self.neural_scores(x)
            )
            if not np.isfinite(scores).all():
                raise ValueError("Invalid flag scores")
            # decide consumes one global threshold. Map each learned cutoff to .5.
            return np.clip(0.5 + scores - self.thresholds, 0, 1)
        except Exception:
            logging.getLogger(__name__).exception("Using original flag policy")
            return np.clip(0.5 + lr - 0.4, 0, 1)


def train_network(x, y):
    torch.manual_seed(42)
    # Retain terms represented in positive training visits and all structured features
    # with positive support. Rank by positive-visit feature mass.
    mass = np.asarray(x[y.any(axis=1)].sum(axis=0)).ravel()
    columns = np.argsort(-mass, kind="stable")[:2048]
    net = nn.Sequential(
        nn.Linear(len(columns), 96),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(96, y.shape[1]),
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net.to(device)
    X = torch.tensor(x[:, columns].toarray(), dtype=torch.float32, device=device)
    Y = torch.tensor(y, dtype=torch.float32, device=device)
    loss = nn.BCEWithLogitsLoss(
        pos_weight=((len(y) - Y.sum(0)) / Y.sum(0).clamp(min=1)).sqrt().clamp(max=32)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(12):
        for ids in torch.randperm(len(y), device=device).split(256):
            opt.zero_grad()
            loss(net(X[ids]), Y[ids]).backward()
            opt.step()
    return Detector(None, columns, net.eval().cpu(), 0, None)


def configure(model, detector, policy):
    candidate = copy.copy(model)
    head = copy.copy(detector)
    head.original = model.flags
    head.weight = policy["weight"]
    head.thresholds = np.array(policy["thresholds"])
    candidate.flags = head
    candidate.flag_threshold = 0.5
    candidate.emergency_threshold = policy["emergency"]
    return candidate
