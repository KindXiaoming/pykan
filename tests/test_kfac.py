import math

import torch
import pytest

from kan import KAN, create_dataset
from kan.KANLayer import KANLayer
from kan.KFAC import KFAC


def test_layer_is_linear_in_features():
    torch.manual_seed(0)
    layer = KANLayer(in_dim=3, out_dim=2, num=5, k=3)
    layer.mask.data[1, 0] = 0.
    x = torch.rand(64, 3) * 2 - 1
    y = layer(x)[0]
    a = KFAC._features(layer, x)
    W = torch.cat([(layer.mask * layer.scale_base)[:, :, None],
                   (layer.mask * layer.scale_sp)[:, :, None] * layer.coef], dim=2)
    W = W.permute(1, 0, 2).reshape(layer.out_dim, -1)
    assert torch.allclose(a @ W.T, y, atol=1e-5)


def test_fit_decreases_loss():
    f = lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)
    dataset = create_dataset(f, n_var=2, train_num=200, test_num=200, seed=0)
    model = KAN(width=[2, 5, 1], grid=5, k=3, seed=0, auto_save=False)
    with torch.no_grad():
        loss0 = torch.mean((model(dataset['train_input']) - dataset['train_label']) ** 2).sqrt().item()
    res = model.fit(dataset, opt='KFAC', steps=30, update_grid=False)
    assert res['train_loss'][-1] < 0.1 * loss0
    assert all(math.isfinite(float(l)) for l in res['train_loss'])


def test_rejects_regularization():
    f = lambda x: x[:, [0]] ** 2
    dataset = create_dataset(f, n_var=1, train_num=50, test_num=50, seed=0)
    model = KAN(width=[1, 2, 1], grid=3, k=3, seed=0, auto_save=False)
    with pytest.raises(ValueError):
        model.fit(dataset, opt='KFAC', steps=2, lamb=1e-3)
