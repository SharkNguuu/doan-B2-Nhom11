import numpy as np
import pytest

from b2.bai_toan import BaiToan, nghiem_doi_chung
from b2.thi_nghiem_nesterov import (
    chay_quet_kappa,
    chay_so_sanh_mu_logistic,
    lap_bang_ba_nguon_sai_so,
)


def test_quet_kappa_bao_cao_du_bon_muc_va_so_vong():
    bang, duong = chay_quet_kappa(
        kappas=[1.0, 4.0, 16.0, 64.0], d=6, hat_giong=20262,
        nguong=1e-5, tran=2000)
    assert len(bang) == 4
    assert bang.hoi_tu_nesterov.all()
    assert bang.hoi_tu_gd.all()
    assert bang.bac_loglog_nesterov.notna().all()
    assert set(duong.thuat_toan) == {"nesterov", "gd"}


def test_so_sanh_mu_logistic_tai_nghiem_va_khoi_tao():
    rng = np.random.default_rng(314)
    X = rng.normal(size=(80, 4))
    logits = X @ np.array([0.5, -0.3, 0.2, 0.1])
    y = (logits > np.median(logits)).astype(float)
    lam = 0.1
    bt = BaiToan(X, y, "logistic", lam, np.ones(X.shape[1]))
    theta_sao = nghiem_doi_chung(X, y, "logistic", lam)
    theta0 = np.zeros(X.shape[1] + 1)

    bang = chay_so_sanh_mu_logistic(bt, theta0, theta_sao, nguong=1e-5, tran=3000)

    assert list(bang.cach_chon_mu) == ["hessian_tai_nghiem", "hessian_tai_khoi_tao"]
    assert np.isfinite(bang.mu).all() and (bang.mu > 0.0).all()
    assert np.isfinite(bang.L_toan_cuc).all() and (bang.L_toan_cuc >= bang.mu).all()


def test_bang_ba_nguon_sai_so_tach_rieng_va_tinh_tay_duoc():
    class Q:
        mo_hinh, n, d = "bac_hai", 1, 1

        def f(self, x):
            return 0.5 * float(x[0] ** 2)

        def f_va_grad(self, x):
            return self.f(x), np.asarray(x, dtype=float)

    bang = lap_bang_ba_nguon_sai_so(
        Q(), theta_sao=np.array([0.0]), theta_dung=np.array([0.1]), kappa=10.0,
        theta_lstsq=np.array([0.02]), theta_trust_exact=np.array([0.0]),
        theta0=np.array([1.0]), so_vong=7)

    assert list(bang.nguon_sai_so) == ["nghiem_doi_chung", "sai_so_toi_uu", "san_epsilon_may"]
    assert bang.loc[0, "gia_tri"] == 0.0
    assert bang.loc[1, "gia_tri"] == pytest.approx(0.005)
    assert bang.loc[1, "gap_tuong_doi"] == pytest.approx(0.01)
    assert bang.loc[0, "delta_lstsq_trust"] == pytest.approx(0.02)
    assert bang.loc[2, "gia_tri"] == pytest.approx(np.finfo(float).eps * 10.0)
