"""Load the canonical Fashion-MNIST splits and reserve a selection set."""

import gzip
import hashlib
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from sklearn.model_selection import train_test_split


SOURCE_REVISION = "b2617bb6d3ffa2e429640350f613e3291e10b141"
SOURCE = f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/{SOURCE_REVISION}/data/fashion"
FILES = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}
SELECTION_SEED = 42
SELECTION_ROWS = 6_000
TRAIN_POOL_ROWS = 60_000 - SELECTION_ROWS
CLASSES = np.arange(10)


@dataclass(frozen=True)
class Split:
    X: np.ndarray
    y: np.ndarray

    def take(self, rows):
        return Split(self.X[rows], self.y[rows])


def verify_asset(path, filename):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != FILES[filename]:
        raise ValueError(f"{path} failed the Fashion-MNIST checksum. Replace it with the original file.")


def cached_asset(cache, filename):
    target = cache / filename
    if target.exists():
        verify_asset(target, filename)
        return target

    with NamedTemporaryFile(dir=cache, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(f"{SOURCE}/{filename}", timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        verify_asset(temporary, filename)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def read_split(cache, prefix, rows):
    with gzip.open(cached_asset(cache, f"{prefix}-images-idx3-ubyte.gz"), "rb") as stream:
        header = stream.read(16)
        images = stream.read()
    with gzip.open(cached_asset(cache, f"{prefix}-labels-idx1-ubyte.gz"), "rb") as stream:
        label_header = stream.read(8)
        labels = stream.read()

    if header != struct.pack(">IIII", 2051, rows, 28, 28) or len(images) != rows * 784:
        raise ValueError(f"Unexpected Fashion-MNIST image file for {prefix}")
    if label_header != struct.pack(">II", 2049, rows) or len(labels) != rows:
        raise ValueError(f"Unexpected Fashion-MNIST label file for {prefix}")

    X = np.frombuffer(images, dtype=np.uint8).reshape(rows, 784).astype(np.float32)
    X /= 255.0
    return Split(X, np.frombuffer(labels, dtype=np.uint8))


def load_data(cache):
    cache.mkdir(parents=True, exist_ok=True)
    return read_split(cache, "train", 60_000), read_split(cache, "t10k", 10_000)


def selection_indices(labels):
    return train_test_split(
        np.arange(len(labels)),
        test_size=SELECTION_ROWS,
        stratify=labels,
        random_state=SELECTION_SEED,
    )


def training_indices(labels, pool, rows, seed):
    if rows == 0 or rows == len(pool):
        return pool
    train, _ = train_test_split(pool, train_size=rows, stratify=labels[pool], random_state=seed)
    return train
