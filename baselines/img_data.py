"""Image-classification task data (Fashion-MNIST; KMNIST unreachable from this sandbox: codh.rois.ac.jp blocked).
Source: official repo raw files, https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/
stored under data/fashion/ (gitignored). Images scaled to [0, 1] float32, shape (n, 28, 28)."""
from __future__ import annotations

import gzip
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _read(path: str, off: int) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=off)


def load(name: str = "fashion"):
    d = os.path.join(ROOT, name)
    xtr = _read(os.path.join(d, "train-images-idx3-ubyte.gz"), 16).reshape(-1, 28, 28).astype(np.float32) / 255.0
    ytr = _read(os.path.join(d, "train-labels-idx1-ubyte.gz"), 8).astype(np.int64)
    xte = _read(os.path.join(d, "t10k-images-idx3-ubyte.gz"), 16).reshape(-1, 28, 28).astype(np.float32) / 255.0
    yte = _read(os.path.join(d, "t10k-labels-idx1-ubyte.gz"), 8).astype(np.int64)
    return xtr, ytr, xte, yte
