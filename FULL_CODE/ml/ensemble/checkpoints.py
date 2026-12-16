from time import perf_counter

import joblib

from ..h1_data import ROOT, labelled, read, require
from ..h1_model import Predictor

DIR = ROOT / "ml/saved_models/hybrid"
DIR.mkdir(exist_ok=True, parents=True)


def split(frame, day):
    return frame[frame.arrival_ts < f"2026-08-{day}"]


def data():
    f = labelled()
    require(
        len(f) == 21455
        and f.visit_id.is_unique
        and set(f.visit_id)
        == set(read("train_labels").visit_id)
        == set(read("intake_train").visit_id),
        "Visit mismatch",
    )
    require(
        len(split(f, 27)) == 19170
        and f.iloc[19170:].true_emergency.sum() == 85
        and len(split(f, 30)) == len(f),
        "Holdout mismatch",
    )
    return f


def cached(name, frame, fn):
    path = DIR / (name + ".joblib")
    key = joblib.hash(frame)
    if path.exists():
        old, value, seconds = joblib.load(path)
        require(key == old, "Stale checkpoint " + name)
        return value, seconds
    start = perf_counter()
    value = fn()
    seconds = perf_counter() - start
    tmp = path.with_suffix(".tmp")
    joblib.dump((key, value, seconds), tmp)
    tmp.replace(path)
    print(name, seconds, flush=True)
    return value, seconds


def heads(f, day):
    train = split(f, day)
    model, t = cached(
        "heads" + str(day),
        train,
        lambda: Predictor(read("red_flag_codes").code).fit(train),
    )
    model.emergency_threshold = 0.12
    model.flag_threshold = 0.4
    return model, t


if __name__ == "__main__":
    frame = data()
    for day in (23, 27):
        heads(frame, day)
