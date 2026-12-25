"""Kiem thu cho phan cua Tran Ngoc Thong: sinh du lieu, Hessian, L, kappa, GD.

Khong thay the ba kiem thu bat buoc (Tuan phu trach); day la kiem thu don vi bo sung.
"""

import copy
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from b2.bai_toan import BaiToan, so_dieu_kien
from b2.cau_hinh import CauHinhDuLieu, cau_hinh_con, doc_cau_hinh, sinh_rng
from b2.sinh_du_lieu import do_dac_tinh, sinh_du_lieu
from b2.thi_nghiem import chay_luoi_chinh
from b2.thuat_toan import BoDung, gd

GOC = Path(__file__).resolve().parents[1]


def _sinh(c, hat, n=600, d=12):
    return sinh_du_lieu(c, n, d, sinh_rng(7, "thong", hat))


# ------------------------------------------------------------------ sinh du lieu
def test_sinh_du_lieu_xac_dinh_theo_hat_giong():
    c = CauHinhDuLieu(100, 0.5, 0.0, 1.0)
    a, b = _sinh(c, 1), _sinh(c, 1)
    assert np.array_equal(a.X, b.X)
    assert np.array_equal(a.y_tuyen_tinh, b.y_tuyen_tinh)
    assert np.array_equal(a.y_logistic, b.y_logistic)
    assert not np.array_equal(a.X, _sinh(c, 2).X)


@pytest.mark.parametrize("ti_le", [1, 10, 1000])
def test_sinh_du_lieu_ti_le_thang_do(ti_le):
    dt = do_dac_tinh(_sinh(CauHinhDuLieu(ti_le, 0.0, 0.0, 0.0), 3).X)
    assert dt["ti_le_thang_do_do"] == pytest.approx(ti_le, rel=0.25)


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9, 0.99])
def test_sinh_du_lieu_tuong_quan(rho):
    dt = do_dac_tinh(_sinh(CauHinhDuLieu(10, rho, 0.0, 0.0), 4).X)
    assert abs(dt["tuong_quan_do"] - rho) < 0.06


def test_sinh_du_lieu_thua_luu_csr_va_so_0_la_0_that():
    du = _sinh(CauHinhDuLieu(10, 0.0, 0.9, 5.0), 5)    # lech tam lon van giu so 0
    assert sp.issparse(du.X)
    assert do_dac_tinh(du.X)["do_thua_do"] == pytest.approx(0.9, abs=0.02)


def test_sinh_du_lieu_lech_tam():
    dt = do_dac_tinh(_sinh(CauHinhDuLieu(10, 0.0, 0.0, 3.0), 6).X)
    assert dt["lech_tam_do"] == pytest.approx(3.0, rel=0.15)


def test_sinh_du_lieu_nhan_hop_le():
    du = _sinh(CauHinhDuLieu(100, 0.0, 0.0, 0.0), 7)
    assert set(np.unique(du.y_logistic)) <= {0.0, 1.0}
    assert np.all(np.isfinite(du.y_tuyen_tinh))


def test_do_dac_tinh_bo_qua_cot_hang():
    X = np.column_stack([np.zeros(5), [1, 2, 3, 4, 5], [2, 4, 6, 8, 11]]).astype(float)
    dt = do_dac_tinh(X)
    assert dt["so_cot_hang"] == 1
    assert np.isfinite(dt["ti_le_thang_do_do"])


# ------------------------------------------------------------------ Hessian, L, kappa
def _bai_toan(mo_hinh, thua=False, hat=0):
    du = _sinh(CauHinhDuLieu(10, 0.3, 0.8 if thua else 0.0, 0.0), 10 + hat, n=200, d=6)
    y = du.y_tuyen_tinh if mo_hinh == "tuyen_tinh" else du.y_logistic
    pen = np.linspace(0.5, 2.0, 6)
    return BaiToan(du.X, y, mo_hinh, 1e-2, pen), du


def test_hessian_tuyen_tinh_bang_cong_thuc_tuong_minh():
    bt, du = _bai_toan("tuyen_tinh")
    A = np.hstack([du.X, np.ones((bt.n, 1))])
    D = np.diag(np.append(bt.pen, 0.0))                # khong phat he so chan
    H_tay = A.T @ A / bt.n + bt.lam * D
    assert np.allclose(bt.hessian(np.zeros(bt.d + 1)), H_tay)


@pytest.mark.parametrize("mo_hinh", ["tuyen_tinh", "logistic"])
def test_hessian_thua_va_day_cho_cung_ket_qua(mo_hinh):
    bt, du = _bai_toan(mo_hinh, thua=True)
    bt_day = BaiToan(du.X.toarray(), bt.y, mo_hinh, bt.lam, bt.pen)
    theta = np.linspace(-0.1, 0.1, bt.d + 1)
    assert np.allclose(bt.hessian(theta), bt_day.hessian(theta))


@pytest.mark.parametrize("hat", [0, 1, 2])
def test_L_logistic_la_can_tren_cua_hessian(hat):
    bt, _ = _bai_toan("logistic", hat=hat)
    L = bt.hang_so_lipschitz()
    rng = np.random.default_rng(hat)
    for _ in range(5):
        H = bt.hessian(rng.standard_normal(bt.d + 1))
        assert np.allclose(H, H.T)
        assert np.linalg.eigvalsh(H)[-1] <= L * (1 + 1e-12)


def test_L_tuyen_tinh_bang_tri_rieng_lon_nhat():
    bt, _ = _bai_toan("tuyen_tinh")
    assert bt.hang_so_lipschitz() == pytest.approx(
        np.linalg.eigvalsh(bt.hessian(np.zeros(bt.d + 1)))[-1])


def test_so_dieu_kien_tinh_tay():
    # Cot doc lap, trung binh 0, lambda = 0, n = 4: H = diag(8/4, 2/4, 1) => kappa = 2 / 0.5 = 4
    X = np.array([[2.0, 0], [-2, 0], [0, 1], [0, -1]])
    bt = BaiToan(X, np.zeros(4), "tuyen_tinh", 0.0, np.ones(2))
    assert so_dieu_kien(bt, np.zeros(3)) == pytest.approx(4.0)


# ------------------------------------------------------------------ GD
class _BacHai(BaiToan):
    """Bai toan bac hai f = 0.5 theta^T H theta - c^T theta, de thu gd ma khong can f_va_grad
    cua Tuan. Nghiem dong: theta* = H^{-1} c."""

    def __init__(self, H, c):
        self.H, self.c = H, c
        self.so_lan_grad = self.so_lan_f = 0

    def f_va_grad(self, theta):
        self.so_lan_grad += 1
        g = self.H @ theta - self.c
        return 0.5 * theta @ self.H @ theta - self.c @ theta, g


def test_gd_hoi_tu_ve_nghiem_dong():
    H = np.diag([1.0, 4.0, 10.0])
    c = np.array([1.0, -2.0, 3.0])
    bt = _BacHai(H, c)
    theta_sao = np.linalg.solve(H, c)
    f_sao = -0.5 * c @ theta_sao
    bd = BoDung(f_sao, 1e-10, 10_000)
    theta = gd(bt, np.zeros(3), bd, L=10.0)
    assert bd.hoi_tu
    assert np.allclose(theta, theta_sao, atol=1e-4)
    assert bt.so_lan_grad == bd.so_vong + 1          # dung 1 gradient moi vong (+1 cho theta_0)


def test_gd_so_vong_tang_theo_kappa():
    # Ly thuyet: GD buoc 1/L hoi tu voi he so (1 - 1/kappa) moi vong tren ham bac hai.
    vong = []
    for kappa in (10.0, 100.0):
        H = np.diag([1.0, kappa])
        bt = _BacHai(H, np.ones(2))
        theta_sao = np.linalg.solve(H, np.ones(2))
        bd = BoDung(-0.5 * np.ones(2) @ theta_sao, 1e-6, 100_000)
        gd(bt, np.zeros(2), bd, L=kappa)
        vong.append(bd.so_vong)
    assert 5 < vong[1] / vong[0] < 20                # gan ti le 10 cua kappa


def test_cau_hinh_con_giu_nguyen_lan_chay():
    """Luoi con (so tay) cho dung so vong nhu ca luoi, va khong sua cau hinh goc."""
    ch = doc_cau_hinh(GOC / "config_thu_nhanh.yaml")
    ch["do_dac"].update(so_hat_giong=1, do_bo_nho=False)
    truoc = copy.deepcopy(ch)
    con = cau_hinh_con(ch, {"ti_le_thang_do": [100]}, mo_hinh=["tuyen_tinh"],
                       trang_thai=["zscore"], thuat_toan=["gd", "lbfgs"])
    assert ch == truoc
    khoa = ["ma_cau_hinh", "mo_hinh", "trang_thai", "thuat_toan", "hat_giong"]
    ca = chay_luoi_chinh(cau_hinh_con(ch, {"ti_le_thang_do": [1, 100]}))[0]
    mot = chay_luoi_chinh(con)[0]
    g = mot.merge(ca, on=khoa, suffixes=("", "_ca"), validate="one_to_one")
    assert len(g) == len(mot) == 2
    assert (g.so_vong == g.so_vong_ca).all() and (g.hut_cuoi == g.hut_cuoi_ca).all()
    with pytest.raises(KeyError):
        cau_hinh_con(ch, {"khong_co": [1]})
    with pytest.raises(ValueError):
        cau_hinh_con(ch, {"ti_le_thang_do": [1]}, thuat_toan=["sgd"])
