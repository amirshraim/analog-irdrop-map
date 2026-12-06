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


# ---- CIFAR-10 (Experiment 10) ------------------------------------------------------
# Official python archive from the dataset author's page (A. Krizhevsky, U. Toronto), which
# publishes its MD5: c58f30108f718f92721af3b95e74349a. Checked on every load.
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def load_cifar10():
    """CIFAR-10 as float32 arrays (N, 3, 32, 32), normalised per channel, + int labels.
    Returns Xtr (50000), Xte (10000), ytr, yte. Cached as .npz after the first load."""
    import hashlib, os, pickle, tarfile, urllib.request
    d = os.environ.get("VEQIC_DATA", os.path.expanduser("~/.cache/veqic"))
    os.makedirs(d, exist_ok=True)
    cache = os.path.join(d, "cifar10.npz")
    if not os.path.exists(cache):
        p = os.path.join(d, "cifar-10-python.tar.gz")
        if not os.path.exists(p):
            urllib.request.urlretrieve(CIFAR_URL, p)
        if hashlib.md5(open(p, "rb").read()).hexdigest() != CIFAR_MD5:
            raise RuntimeError(f"checksum mismatch for {p}")
        parts = {}
        with tarfile.open(p) as t:
            for mbr in t.getmembers():
                b = os.path.basename(mbr.name)
                if b.startswith("data_batch") or b == "test_batch":
                    parts[b] = pickle.load(t.extractfile(mbr), encoding="bytes")
        tr = [parts[f"data_batch_{i}"] for i in range(1, 6)]
        np.savez(cache, Xtr=np.concatenate([q[b"data"] for q in tr]),
                 ytr=np.concatenate([q[b"labels"] for q in tr]),
                 Xte=parts["test_batch"][b"data"], yte=np.array(parts["test_batch"][b"labels"]))
    z = np.load(cache)
    m = np.array(CIFAR_MEAN, np.float32)[None, :, None, None]
    s = np.array(CIFAR_STD, np.float32)[None, :, None, None]
    f = lambda X: ((X.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0) - m) / s
    return f(z["Xtr"]), f(z["Xte"]), z["ytr"].astype(np.int64), z["yte"].astype(np.int64)
