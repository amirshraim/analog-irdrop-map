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
