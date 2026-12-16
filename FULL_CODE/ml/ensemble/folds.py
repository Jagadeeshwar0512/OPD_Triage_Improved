import torch
from threadpoolctl import threadpool_limits

from ..emergency_study import prepare_rows
from .base import Bases
from .checkpoints import cached, data, heads, split


def window(f, start, end):
    return split(f, end).iloc[len(split(f, start)) :].reset_index(drop=True)


def fold(f, start, end):
    train = split(f, start)
    test = window(f, start, end)

    def run():
        shared = heads(f, start)[0] if start >= 23 else None
        model = Bases().fit(train, shared)
        p = model.predict(*prepare_rows(test))
        return p, model.cnn.epochs, model if start == 27 else None

    return cached("fold" + str(start), split(f, end), run)


if __name__ == "__main__":
    torch.set_num_threads(4)
    print("CUDA", torch.cuda.is_available())
    with threadpool_limits(3):
        f = data()
        for pair in [(18, 21), (21, 23), (23, 27)]:
            fold(f, *pair)
