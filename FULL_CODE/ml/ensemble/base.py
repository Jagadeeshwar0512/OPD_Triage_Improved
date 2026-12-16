import numpy as np
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBClassifier

from ..emergency_study import extra, prepare_rows
from ..h1_model import Predictor, features, linear

NAMES = ["LR", "Cat", "XGB", "LGB", "CNN"]


class Net(nn.Module):
    def __init__(self, v, d):
        super().__init__()
        self.emb = nn.Embedding(v, 16, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(16, 32, 5), nn.GELU(), nn.AdaptiveMaxPool1d(1)
        )
        self.clinical = nn.Sequential(nn.Linear(d, 24), nn.GELU())
        self.out = nn.Sequential(
            nn.Linear(56, 48), nn.GELU(), nn.Dropout(0.2), nn.Linear(48, 1)
        )

    def forward(self, x, z):
        u = self.conv(self.emb(x).transpose(1, 2)).squeeze(-1)
        return self.out(torch.cat((u, self.clinical(z)), 1)).flatten()


class CNN:
    def inputs(self, text, attrs, fit=False):
        if fit:
            self.vocab = {c: i + 2 for i, c in enumerate(sorted(set("".join(text))))}
            self.vec = DictVectorizer(sparse=False).fit(attrs)
            self.scale = StandardScaler().fit(self.vec.transform(attrs))
        x = np.zeros((len(text), 192), dtype=np.int64)
        for i, t in enumerate(text):
            x[i, : len(t)] = [self.vocab.get(c, 1) for c in t[:192]]
        z = self.scale.transform(self.vec.transform(attrs)).clip(-6, 6)
        return torch.from_numpy(x), torch.tensor(z, dtype=torch.float32)

    def fit(self, text, attrs, y):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        n = int(len(y) * 0.85)
        best, epochs = -1, 1
        for size in (n, len(y)):
            torch.manual_seed(42)
            self.inputs(text[:size], attrs[:size], True)
            x, z = [t.to(device) for t in self.inputs(text, attrs)]
            target = torch.tensor(y, dtype=torch.float32, device=device)
            self.net = Net(len(self.vocab) + 2, z.shape[1]).to(device)
            opt = torch.optim.AdamW(self.net.parameters(), lr=0.003)
            loss = nn.BCEWithLogitsLoss(
                pos_weight=(size - target[:size].sum()) / target[:size].sum()
            )
            for epoch in range(1, (12 if size == n else epochs) + 1):
                self.net.train()
                for idx in torch.randperm(size, device=device).split(256):
                    opt.zero_grad()
                    loss(self.net(x[idx], z[idx]), target[idx]).backward()
                    opt.step()
                self.net.eval()
                if size == n:
                    with torch.no_grad():
                        ap = average_precision_score(
                            y[n:], self.net(x[n:], z[n:]).cpu().numpy()
                        )
                    if ap > best:
                        best, epochs = ap, epoch
                    elif epoch - epochs >= 2:
                        break
        self.epochs = epochs
        self.net.cpu()

    @torch.no_grad()
    def predict(self, text, attrs):
        device = next(self.net.parameters()).device
        x, z = self.inputs(text, attrs)
        return torch.cat(
            [
                self.net(a.to(device), b.to(device)).sigmoid().cpu()
                for a, b in zip(x.split(256), z.split(256))
            ]
        ).numpy()


def clinical(rows, audits):
    return zip(
        *[
            (
                features(r, a)[0],
                extra(r, a)[1] | {"child": float(float(r["age_years"]) < 12)},
            )
            for r, a in zip(rows, audits)
        ]
    )


class Bases:
    def fit(self, f, shared=None):
        rows, a = prepare_rows(f)
        y = f.true_emergency.to_numpy()
        self.encoder = shared or Predictor([])
        x = self.encoder.matrix(rows, a, fit=shared is None)
        self.lr = linear().set_params(max_iter=1500).fit(x, y)
        text, attrs = clinical(rows, a)
        self.vec = DictVectorizer(sparse=False)
        self.svd = TruncatedSVD(32, n_iter=4, random_state=42)
        dense = np.column_stack(
            (self.svd.fit_transform(x.astype("f")), self.vec.fit_transform(attrs))
        )
        self.trees = [
            CatBoostClassifier(
                iterations=150,
                depth=5,
                learning_rate=0.12,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
                random_seed=42,
            ),
            XGBClassifier(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.1,
                n_jobs=4,
                random_state=42,
            ),
            LGBMClassifier(
                n_estimators=120,
                num_leaves=23,
                learning_rate=0.08,
                n_jobs=4,
                verbosity=-1,
                random_state=42,
            ),
        ]
        for m in self.trees:
            m.fit(dense, y)
        self.cnn = CNN()
        self.cnn.fit(text, attrs, y)
        return self

    def predict(self, rows, a, x=None, members=NAMES):
        if x is None:
            x = self.encoder.matrix(rows, a)
        out = [self.lr.predict_proba(x)[:, 1]]
        text, attrs = clinical(rows, a)
        dense = np.column_stack(
            (self.svd.transform(x.astype("f")), self.vec.transform(attrs))
        )
        for name, m in zip(NAMES[1:4], self.trees):
            if name in members:
                out.append(m.predict_proba(dense)[:, 1])
        if "CNN" in members:
            out.append(self.cnn.predict(text, attrs))
        return np.column_stack(out)
