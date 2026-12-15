"""Frozen multilingual E5 features. No labels or arrival data in encoder input."""

import hashlib
from functools import lru_cache

import numpy as np
import torch

from ..h1_data import PROJECT, labelled

BASE = PROJECT / ".opd"
OUT = BASE / "dl"
ENC = BASE / "nlp"
OUT.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(min(5, torch.get_num_threads()))


def prompt(row):
    return "query: " + " ".join(
        f"{field}: {row.get(field, '')}"
        for field in ("chief_complaint", "known_conditions", "current_medications")
    )


@lru_cache(maxsize=1)
def encoder(device):
    from transformers import AutoModel, AutoTokenizer

    return (
        AutoTokenizer.from_pretrained(ENC, local_files_only=True),
        AutoModel.from_pretrained(ENC, local_files_only=True).eval().to(device),
    )


@torch.inference_mode()
def embed(texts, device=DEVICE, cache=False):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = np.empty((len(texts), 384), dtype=np.float32)
    batch = 128 if device == "cuda" else 48
    for start in range(0, len(order), 512):
        ids = order[start : start + 512]
        strings = [texts[i] for i in ids]
        key = hashlib.sha256(
            (
                str((ENC / "model.safetensors").stat().st_mtime_ns) + repr(strings)
            ).encode()
        ).hexdigest()
        path = OUT / (key + ".npy")
        if cache and path.exists():
            result[ids] = np.load(path)
            continue
        tok, net = encoder(device)
        pos = 0
        while pos < len(ids):
            subset = ids[pos : pos + batch]
            try:
                inputs = tok(
                    strings[pos : pos + batch],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(device)
                with torch.autocast("cuda", enabled=device == "cuda"):
                    h = net(**inputs).last_hidden_state.float()
                mask = inputs.attention_mask.unsqueeze(-1)
                result[subset] = (
                    torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1))
                    .cpu()
                    .numpy()
                )
                pos += len(subset)
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    return embed(texts, "cpu", cache)
                batch //= 2
                torch.cuda.empty_cache()
        if cache:
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, result[ids])
            tmp.replace(path)
            print("encoded", start + len(ids), flush=True)
    return result


if __name__ == "__main__":
    import time

    start = time.perf_counter()
    embed(list(dict.fromkeys(map(prompt, labelled().to_dict("records")))), cache=True)
    print("embedding seconds", time.perf_counter() - start)
