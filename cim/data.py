"""Data: sklearn's built-in 8x8 'digits' (1797 images, works offline).
This is a sanity-check dataset for Experiment 0 -- NOT the final benchmark."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load(seed=0):
    d = load_digits()
    X = d.data / 16.0
    y = d.target
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)


# ---- Fashion-MNIST (Experiment 5) ------------------------------------------------
# Official files from the dataset authors (Zalando Research). SHA-256 checked on download.
FASHION_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FASHION_SHA256 = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def _fashion_file(name):
    import gzip, hashlib, os, urllib.request
    d = os.environ.get("VEQIC_DATA", os.path.expanduser("~/.cache/veqic"))
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    if not os.path.exists(p):
        urllib.request.urlretrieve(FASHION_URL + name, p)
    if hashlib.sha256(open(p, "rb").read()).hexdigest() != FASHION_SHA256[name]:
        raise RuntimeError(f"checksum mismatch for {p}")
    return gzip.open(p).read()


def load_fashion(pool=2):
    """Fashion-MNIST (60k train / 10k test, 10 clothing classes), 28x28 average-pooled
    by `pool` (pool=2 -> 14x14 = 196 inputs), scaled to [0, 1]."""
    def images(name):
        b = _fashion_file(name)
        X = np.frombuffer(b, np.uint8, offset=16).reshape(-1, 28, 28) / 255.0
        n = 28 // pool
        return X.reshape(-1, n, pool, n, pool).mean((2, 4)).reshape(len(X), -1)

    def labels(name):
        return np.frombuffer(_fashion_file(name), np.uint8, offset=8).astype(int)

    return (images("train-images-idx3-ubyte.gz"), images("t10k-images-idx3-ubyte.gz"),
            labels("train-labels-idx1-ubyte.gz"), labels("t10k-labels-idx1-ubyte.gz"))
