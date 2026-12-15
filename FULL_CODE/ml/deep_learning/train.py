"""Chronological fitting. Local checkpoints are trusted Python objects."""

import hashlib
from time import perf_counter

import torch
import torch.nn.functional as F

from ..h1_data import INPUT, labelled, prepare, read, require
from ..h1_rules import clean
from .model import Inputs, Network
from .text import DEVICE, OUT, embed, prompt


def splits():
    audit = prepare()
    frame = labelled()
    a = int((frame.arrival_ts < "2026-08-23").sum())
    b = int((frame.arrival_ts < "2026-08-27").sum())
    require(
        (
            a,
            b,
            len(frame) - b,
            frame.iloc[b:].true_emergency.sum(),
            audit["true_emergencies"],
        )
        == (15922, 19170, 2285, 85, 855)
        and frame.arrival_ts.max() < "2026-08-30",
        "Unexpected H1 windows",
    )
    require(
        frame.iloc[a].arrival_ts.startswith("2026-08-23")
        and frame.iloc[b].arrival_ts.startswith("2026-08-27"),
        "Date mismatch",
    )
    manifest = OUT / "dataset.sha256"
    sha = hashlib.sha256(
        frame.to_csv(index=False).encode()
        + read("departments").to_csv(index=False).encode()
        + read("red_flag_codes").to_csv(index=False).encode()
    ).hexdigest()
    if manifest.exists():
        require(
            manifest.read_text() == sha,
            "Dataset changed. Archive .opd/dl before starting another experiment.",
        )
    else:
        manifest.write_text(sha)
    return frame, a, b


def save(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def vectors(frame):
    strings = list(map(prompt, frame[INPUT].to_dict("records")))
    keys = dict.fromkeys(strings)
    matrix = embed(list(keys), cache=True)
    index = {s: i for i, s in enumerate(keys)}
    return matrix[[index[s] for s in strings]]


def data(inputs, frame, vec, fit=False):
    rows = frame[INPUT].to_dict("records")
    return inputs.transform(rows, list(map(clean, rows)), fit, vec)


def objective(outputs, y, weights, focal):
    level, e, d, f = outputs
    target = y[:, 0].long()
    ce = F.cross_entropy(level, target, weight=weights[0])
    ordinal = (
        (level.softmax(1) * (torch.arange(5, device=y.device) - target[:, None]).abs())
        .sum(1)
        .mean()
    )
    binary = F.binary_cross_entropy_with_logits(
        e[:, 0], y[:, 1], pos_weight=weights[1], reduction="none"
    )
    if focal:
        binary = binary * (e[:, 0].sigmoid() - y[:, 1]).square()
    return (
        ce
        + 0.12 * ordinal
        + binary.mean()
        + F.cross_entropy(d, y[:, 2].long())
        + 2 * F.binary_cross_entropy_with_logits(f, y[:, 3:], pos_weight=weights[2])
    )


def fit(name, kind, train, vec, dev=None, epochs=16, focal=False):
    path = OUT / (name + ".pt")
    resume = OUT / (name + "-resume.pt")
    digest = hashlib.sha256(train.to_csv(index=False).encode()).hexdigest()
    if path.exists():
        state = load(path)
        require(
            state["digest"] == digest,
            "Training data changed, use a fresh experiment directory",
        )
        return state
    start = perf_counter()
    torch.manual_seed(42)
    inputs = Inputs(kind)
    n = len(train)
    x = data(inputs, train, None if vec is None else vec[:n], True)
    dims = [v.size(1) for v in x]
    codes = read("red_flag_codes").code.tolist()
    deps = read("departments").department.tolist()
    require(len(set(codes)) == 30 and len(set(deps)) == 13, "Mapping mismatch")
    y = torch.tensor(
        [
            [
                r.triage_level - 1,
                r.true_emergency,
                deps.index(r.department),
                *(int(c in r.red_flags.split(";")) for c in codes),
            ]
            for r in train.itertuples()
        ],
        dtype=torch.float,
    )
    weights = [
        (n / torch.bincount(y[:, 0].long())).sqrt(),
        torch.tensor(5.0),
        (n / y[:, 3:].sum(0).clamp_min(1)).sqrt().clamp_max(40),
    ]
    weights = [w.to(DEVICE) for w in weights]
    if dev is not None:
        val = data(inputs, dev, None if vec is None else vec[n : n + len(dev)])
    net = Network(*dims).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, 0.5 + i * 0.5) * (0.96**i)
    )
    state = {
        "inputs": inputs,
        "dims": dims,
        "codes": codes,
        "departments": deps,
        "digest": digest,
        "history": [],
        "best": float("inf"),
        "seconds": 0,
    }
    if resume.exists():
        state = load(resume)
        require(state["digest"] == digest, "Stale checkpoint")
        net.load_state_dict(state["last"])
        opt.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["scheduler"])
    if len(state["history"]) - state.get("epoch", 0) >= 3:
        epochs = len(state["history"])
    elapsed = state["seconds"]
    print("checkpoint", resume, flush=True)
    for epoch in range(len(state["history"]), epochs):
        torch.manual_seed(42 + epoch)
        net.train()
        loss_sum = 0
        for idx in torch.randperm(n).split(256):
            opt.zero_grad(set_to_none=True)
            loss = objective(
                net(*(v[idx].to(DEVICE) for v in x)), y[idx].to(DEVICE), weights, focal
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            loss_sum += loss.item() * len(idx)
        scheduler.step()
        record = {
            "epoch": epoch + 1,
            "loss": loss_sum / n,
            "gpu_peak": torch.cuda.max_memory_allocated() if DEVICE == "cuda" else None,
        }
        metric = -epoch
        if dev is not None:
            net.eval()
            with torch.no_grad():
                l, e, d, _f = net(*(v.to(DEVICE) for v in val))
                metric = (
                    F.cross_entropy(
                        l.cpu(),
                        torch.tensor(dev.triage_level.values - 1, dtype=torch.long),
                    )
                    + F.cross_entropy(
                        d.cpu(), torch.tensor([deps.index(s) for s in dev.department])
                    )
                    + F.binary_cross_entropy_with_logits(
                        e.cpu().flatten(),
                        torch.tensor(dev.true_emergency.values, dtype=torch.float),
                    )
                ).item()
                record["validation_loss"] = metric
        if metric < state["best"]:
            state.update(
                best=metric,
                epoch=epoch + 1,
                weights={
                    k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                },
            )
        state["seconds"] = elapsed + perf_counter() - start
        record["seconds"] = state["seconds"]
        state["history"].append(record)
        print(name, record, flush=True)
        save(
            dict(
                state,
                last=net.state_dict(),
                opt=opt.state_dict(),
                scheduler=scheduler.state_dict(),
            ),
            resume,
        )
        if epoch + 1 - state["epoch"] >= 3:
            break
    for key in ("last", "opt", "scheduler"):
        state.pop(key, None)
    save(state, path)
    return state
