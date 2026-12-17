"""Bon thuat toan toi uu, dung chung mot bo dung.

Tieu chuan dung chung (KHUNG CHUNG, da cai): do hut tuong doi
    (f(theta_k) - f*) / (f(theta_0) - f*) <= nguong,  hoac cham tran so vong lap.
QUY UOC: moi thuat toan goi bo_dung.ghi(f_k) DUNG MOT LAN cho theta_0 va mot lan sau moi
vong lap, va dung ngay khi ghi() tra True. Nho vay "so vong" co cung nghia o moi thuat toan.

Moi thuat toan co chu ky: ten(bt, theta0, bo_dung, **tham_so) -> theta cuoi.
Tham so nhan duoc (do thi_nghiem._tham_so truyen vao):
    gd, nesterov: L, mu          adam: buoc_hoc, beta1, beta2, epsilon
    lbfgs: so_cap_lich_su
Ham phai nhan **_ de bo qua tham so khong dung.

PHU TRACH: gd -> Thong · nesterov -> Tuan · adam -> Thien · lbfgs -> Thang
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import LoiDoDac
from .bai_toan import BaiToan


class BoDung:
    """Ghi lich su do hut tuong doi va quyet dinh dung. (KHUNG CHUNG — da cai.)

    f_sao = None: che do chi dem vong (dung cho do chi phi), dung khi so_vong >= tran.
    """

    def __init__(self, f_sao: float | None, nguong: float, tran: int,
                 nguong_am: float = 1e-9, luu_lich_su: bool = False):
        self.f_sao, self.nguong, self.tran, self.nguong_am = f_sao, nguong, tran, nguong_am
        self.luu_lich_su = luu_lich_su
        self.f0: float | None = None
        self.so_vong = -1
        self.hut_cuoi = float("nan")
        self.hoi_tu = False
        self.lich_su: list[float] = []

    def ghi(self, f_k: float) -> bool:
        """Ghi f tai diem hien tai; tra ve True neu phai dung."""
        self.so_vong += 1
        if self.f_sao is None:
            return self.so_vong >= self.tran
        if self.f0 is None:
            self.f0 = f_k
        mau = self.f0 - self.f_sao
        hut = (f_k - self.f_sao) / mau if mau > 0 else 0.0
        if hut < -self.nguong_am:
            raise LoiDoDac(f"f(theta_k) < f* : do hut tuong doi {hut:.3e}; nghiem doi chung sai")
        self.hut_cuoi = hut
        if self.luu_lich_su:
            self.lich_su.append(hut)
        if hut <= self.nguong:
            self.hoi_tu = True
            return True
        return self.so_vong >= self.tran


def gd(bt: BaiToan, theta0: np.ndarray, bo_dung: BoDung, L: float, **_) -> np.ndarray:
    """Ha gradient buoc co dinh 1/L."""
    theta = theta0.copy()
    f, g = bt.f_va_grad(theta)     # f va gradient tai cung mot diem: kiem tra dung khong ton them
    while not bo_dung.ghi(f):
        theta -= g / L
        f, g = bt.f_va_grad(theta)
    return theta


def nesterov(bt: BaiToan, theta0: np.ndarray, bo_dung: BoDung, L: float, mu: float,
             **_) -> np.ndarray:
    """Gia toc Nesterov cho ham loi manh.

    mu: hang so loi manh. Tuyen tinh: tri rieng nho nhat cua Hessian (chinh xac).
    Logistic: lay tai w* la uoc luong cuc bo — phai ban trong bao cao.
    """
    if not np.isfinite(L) or L <= 0.0:
        raise ValueError("L phai la so huu han duong")
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("mu phai la so huu han duong")
    if mu > L * (1.0 + 1e-12):
        raise ValueError("mu khong duoc lon hon L")

    x = np.asarray(theta0, dtype=float).copy()
    if x.ndim != 1:
        raise ValueError("theta0 phai la vector mot chieu")
    sqrt_ratio = np.sqrt(min(mu / L, 1.0))
    beta = (1.0 - sqrt_ratio) / (1.0 + sqrt_ratio)
    y = x.copy()

    # BoDung ghi f(x_0) va sau do dung mot lan cho moi x_k.
    if bo_dung.ghi(bt.f(x)):
        return x
    while True:
        _, grad_y = bt.f_va_grad(y)
        x_moi = y - grad_y / L
        if bo_dung.ghi(bt.f(x_moi)):
            return x_moi
        y = x_moi + beta * (x_moi - x)
        x = x_moi


def adam(bt: BaiToan, theta0: np.ndarray, bo_dung: BoDung, buoc_hoc: float,
         beta1: float, beta2: float, epsilon: float, **_) -> np.ndarray:
    """Adam dung gradient day du (khong ngau nhien), co hieu chinh do lech."""
    theta = theta0.copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    f, g = bt.f_va_grad(theta)
    k = 0
    while not bo_dung.ghi(f):
        k += 1
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        m_mu = m / (1.0 - beta1 ** k)          # hieu chinh do lech
        v_mu = v / (1.0 - beta2 ** k)
        theta -= buoc_hoc * m_mu / (np.sqrt(v_mu) + epsilon)
        f, g = bt.f_va_grad(theta)
    return theta


def lbfgs(bt: BaiToan, theta0: np.ndarray, bo_dung: BoDung, so_cap_lich_su: int,
          **_) -> np.ndarray:
    """L-BFGS lay tu thu vien (SciPy L-BFGS-B), nhung DUNG theo bo_dung chung.

    Phai tat moi tieu chuan dung noi bo cua thu vien, va goi bo_dung.ghi() moi vong
    (goi y: tham so callback; nem StopIteration de dung som).
    """
    theta_cuoi = theta0.astype(np.float64, copy=True)
    if bo_dung.ghi(bt.f(theta_cuoi)):
        return theta_cuoi

    gan_nhat: dict[str, object] = {"x": None, "f": None}

    def muc_tieu(x: np.ndarray) -> tuple[float, np.ndarray]:
        f_val, g_val = bt.f_va_grad(x)
        gan_nhat["x"] = x.copy()
        gan_nhat["f"] = float(f_val)
        return float(f_val), np.asarray(g_val, dtype=np.float64)

    def sau_moi_vong(xk: np.ndarray) -> None:
        nonlocal theta_cuoi
        theta_cuoi = xk.copy()
        if gan_nhat["x"] is not None and np.array_equal(xk, gan_nhat["x"]):
            f_k = float(gan_nhat["f"])
        else:
            f_k = bt.f(xk)
        if bo_dung.ghi(f_k):
            raise StopIteration

    try:
        kq = minimize(
            muc_tieu,
            theta_cuoi,
            method="L-BFGS-B",
            jac=True,
            callback=sau_moi_vong,
            options={
                "maxcor": int(so_cap_lich_su),
                "ftol": 0.0,
                "gtol": 0.0,
                "maxiter": int(bo_dung.tran) + 10,
                "maxfun": (int(bo_dung.tran) + 10) * 50,
            },
        )
        theta_cuoi = np.asarray(kq.x, dtype=np.float64)
    except StopIteration:
        pass
    return theta_cuoi


THUAT_TOAN = {"gd": gd, "nesterov": nesterov, "adam": adam, "lbfgs": lbfgs}
