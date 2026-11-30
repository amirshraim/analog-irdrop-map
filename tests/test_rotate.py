"""Centring + Hadamard rotations must not change the computation on an ideal chip."""
import numpy as np
import torch
from cim import cnn, rotate


def _model():
    torch.manual_seed(3)
    model = cnn.ResNet20()
    X = torch.randn(64, 3, 32, 32)
    model.train()
    with torch.no_grad():
        model(X)
    model.eval()
    return model, X


def test_transforms_orthonormal():
    rng = np.random.default_rng(0)
    for N, M, t in ((27, 16, 512), (576, 64, 512), (144, 10, 64)):
        T, Ho, tiles = rotate.transforms(N, M, t, True, rng)
        assert np.allclose(T @ T.T, np.eye(N), atol=1e-12)
        assert np.allclose(Ho @ Ho.T, np.eye(Ho.shape[0]), atol=1e-12)
        assert sum(s.stop - s.start for s in tiles) == T.shape[1]


def test_rotation_is_exact_on_ideal_chip():
    model, X = _model()
    with torch.no_grad():
        z0 = model(X)
    for rot, cen in ((False, False), (True, False), (False, True), (True, True)):
        st = rotate.prepare(model, X, 64, rot, cen, np.random.default_rng(1))
        rotate.load_ideal(model, st)
        with torch.no_grad():
            z1 = model(X)
        assert torch.allclose(z0, z1, atol=2e-3, rtol=1e-3), (rot, cen, (z0 - z1).abs().max())
        model.set_mode(None)

