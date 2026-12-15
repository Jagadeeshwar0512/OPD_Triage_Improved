"""H1 neural models and the Predictor adapter consumed by h1_model.decide."""

from types import SimpleNamespace

import numpy as np
import torch
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn

from ..h1_model import features
from .text import DEVICE, embed, prompt


class Inputs:
    def __init__(self, kind):
        self.kind = kind
        self.attrs = DictVectorizer(sparse=False, dtype=np.float32)
        self.lex = TfidfVectorizer(
            analyzer="word" if kind == "basic" else "char",
            ngram_range=(1, 2) if kind == "basic" else (2, 5),
            min_df=2,
            max_features=2048,
            sublinear_tf=True,
            dtype=np.float32,
        )

    def transform(self, rows, audits, fit=False, vectors=None, device=DEVICE):
        texts, attrs = zip(*(features(r, a) for r, a in zip(rows, audits)))
        method = "fit_transform" if fit else "transform"
        clinical = getattr(self.attrs, method)(attrs)
        parts = []
        if self.kind != "basic":
            parts.append(
                vectors
                if vectors is not None
                else embed(list(map(prompt, rows)), device)
            )
        if self.kind != "hybrid":
            parts.append(getattr(self.lex, method)(texts).toarray())
        return torch.from_numpy(np.concatenate(parts, axis=1)), torch.from_numpy(
            clinical
        )


class Network(nn.Module):
    def __init__(self, text, clinical):
        super().__init__()
        self.clinical = nn.Sequential(
            nn.Linear(clinical, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.text = nn.Sequential(
            nn.LayerNorm(text, elementwise_affine=False),
            nn.Linear(text, 192),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 192), nn.GELU(), nn.Dropout(0.2)
        )
        self.heads = nn.ModuleList(nn.Linear(192, n) for n in (5, 1, 13, 30))

    def forward(self, x, c):
        h = self.fusion(torch.cat([self.text(x), self.clinical(c)], 1))
        return tuple(head(h) for head in self.heads)


class Adapter:
    neural = True

    def __init__(self, state, device=DEVICE):
        self.device = device
        self.inputs = state["inputs"]
        self.net = Network(*state["dims"])
        self.net.load_state_dict(state["weights"])
        self.net.to(device).eval()
        self.codes = state["codes"]
        self.level = SimpleNamespace(
            classes_=np.arange(1, 6), predict_proba=lambda x: x[0]
        )
        self.emergency = SimpleNamespace(predict_proba=lambda x: x[1])
        self.department = SimpleNamespace(
            classes_=np.asarray(state["departments"]), predict_proba=lambda x: x[2]
        )
        self.flags = SimpleNamespace(predict_proba=lambda x: x[3])
        self.slope, self.bias, self.emergency_threshold, self.flag_threshold = (
            state.get("policy", (1, 0, 0.5, 0.5))
        )
        if (
            len(self.codes) != 30
            or len(set(self.codes)) != 30
            or len(self.department.classes_) != 13
            or len(set(self.department.classes_)) != 13
            or "Emergency/Casualty" not in self.department.classes_
            or not np.isfinite([self.slope, self.bias]).all()
            or self.slope <= 0
            or not 0 <= self.emergency_threshold <= 1
            or not 0 <= self.flag_threshold <= 1
        ):
            raise ValueError("Invalid checkpoint mapping or calibration")

    @torch.inference_mode()
    def probabilities(self, inputs):
        l, e, d, f = self.net(*(v.to(self.device) for v in inputs))
        raw = e.sigmoid().double().clamp(1e-7, 1 - 1e-7)
        p = (torch.logit(raw) * self.slope + self.bias).sigmoid()
        result = tuple(
            t.cpu().numpy()
            for t in (l.softmax(1), torch.cat([1 - p, p], 1), d.softmax(1), f.sigmoid())
        )
        if any(not torch.isfinite(t).all() for t in (l, e, d, f)) or not all(
            np.isfinite(x).all() for x in result
        ):
            raise ValueError("Invalid neural prediction")
        return result

    def matrix(self, rows, audits):
        return self.probabilities(
            self.inputs.transform(rows, audits, device=self.device)
        )
