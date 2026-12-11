import numpy as np
import pytest

from b2.bai_toan import tao_bai_toan_bac_hai
from b2.thuat_toan import BoDung, nesterov


class HamBacHai:
    def __init__(self, eigenvalues):
        self.A = np.diag(np.asarray(eigenvalues, dtype=float))
        self.so_lan_f = 0
        self.so_lan_grad = 0

    def f(self, theta):
        self.so_lan_f += 1
        return 0.5 * float(theta @ self.A @ theta)

    def f_va_grad(self, theta):
        self.so_lan_grad += 1
        grad = self.A @ theta
        return 0.5 * float(theta @ grad), grad


@pytest.mark.parametrize("eigenvalues", [[1.0], [1.0, 9.0], [0.25, 4.0]])
def test_nesterov_giam_hut_tren_bac_hai(eigenvalues):
    bt = HamBacHai(eigenvalues)
    theta0 = np.linspace(0.5, 2.0, len(eigenvalues))
    mu, L = min(eigenvalues), max(eigenvalues)
    bd = BoDung(f_sao=0.0, nguong=1e-8, tran=5000, luu_lich_su=True)

    theta = nesterov(bt, theta0, bd, L=L, mu=mu)

    assert bd.hoi_tu
    assert bd.hut_cuoi <= 1e-8
    assert np.isfinite(bt.f(theta))
    # Mỗi bước ghi đúng một giá trị f; gradient dùng tại điểm nhìn trước.
    assert bt.so_lan_grad == bd.so_vong
    assert bt.so_lan_f == bd.so_vong + 2  # theta0, mỗi bước, và lần kiểm tra cuối ở trên
    assert len(bd.lich_su) == bd.so_vong + 1


def test_nesterov_mu_bang_L_giai_quadratic_mot_buoc():
    bt = HamBacHai([4.0])
    bd = BoDung(f_sao=0.0, nguong=1e-14, tran=5)
    theta = nesterov(bt, np.array([3.0]), bd, L=4.0, mu=4.0)
    np.testing.assert_allclose(theta, [0.0], atol=0.0)
    assert bd.hoi_tu
    assert bd.so_vong == 1


@pytest.mark.parametrize("L,mu", [(0.0, 1.0), (1.0, 0.0), (1.0, 2.0)])
def test_nesterov_tu_choi_can_mu_L_khong_hop_le(L, mu):
    with pytest.raises(ValueError):
        nesterov(HamBacHai([1.0]), np.array([1.0]),
                 BoDung(0.0, 1e-6, 10), L=L, mu=mu)


def test_tao_bai_toan_bac_hai_dat_dung_kappa_va_tai_lap_duoc():
    bt1, theta1 = tao_bai_toan_bac_hai(100.0, 8, np.random.default_rng(73))
    bt2, theta2 = tao_bai_toan_bac_hai(100.0, 8, np.random.default_rng(73))
    assert bt1.kappa == pytest.approx(100.0)
    np.testing.assert_array_equal(bt1.tri_rieng, bt2.tri_rieng)
    np.testing.assert_array_equal(theta1, theta2)

    bd = BoDung(f_sao=0.0, nguong=1e-7, tran=2000)
    theta = nesterov(bt1, theta1, bd, L=bt1.L, mu=bt1.mu)
    assert bd.hoi_tu
    assert bt1.f(theta) <= 1e-7 * bt1.f(theta1)
