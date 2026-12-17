import numpy as np
import pytest
import scipy.sparse as sp

from b2.bai_toan import BaiToan


@pytest.mark.parametrize("mo_hinh", ["tuyen_tinh", "logistic"])
@pytest.mark.parametrize("dung_sparse", [False, True])
def test_gradient_gan_dung_va_dem_so_lan_tinh(mo_hinh, dung_sparse):
    X = np.array([
        [-1.0, 0.0], [0.5, 2.0], [1.0, -1.0], [2.0, 0.5],
    ])
    if dung_sparse:
        X = sp.csr_matrix(X)
    y = np.array([0.0, 1.0, 0.0, 1.0]) if mo_hinh == "logistic" else np.array([-1.0, 0.2, 0.5, 2.0])
    bt = BaiToan(X, y, mo_hinh, lam=0.3, trong_so_phat=np.array([0.5, 2.0]))
    theta = np.array([0.2, -0.4, 0.1])

    _, grad = bt.f_va_grad(theta)
    assert bt.so_lan_grad == 1
    assert bt.so_lan_f == 0
    h = 1e-6
    grad_fd = np.empty_like(theta)
    for j in range(theta.size):
        ej = np.zeros_like(theta)
        ej[j] = h
        grad_fd[j] = (bt.f(theta + ej) - bt.f(theta - ej)) / (2.0 * h)
    np.testing.assert_allclose(grad, grad_fd, rtol=2e-6, atol=2e-7)
    assert bt.so_lan_f == 2 * theta.size
