"""Ham muc tieu, gradient, Hessian; bien doi chuan hoa; nghiem doi chung.

Tham so theta = (w_1..w_d, b): he so va he so chan (vector do dai d + 1, b o cuoi).
Ham muc tieu tren he goc:
    f(w, b) = (1/n) sum_i l(x_i^T w + b, y_i) + (lambda/2) sum_j w_j^2
    tuyen tinh: l(z, y) = (z - y)^2 / 2      logistic: l(z, y) = log(1 + e^z) - y z
Phat L2 luon tinh tren he so goc, KHONG phat he so chan. O trang thai chuan hoa, voi
v = sigma * w, so hang phat tro thanh (lambda/2) sum_j v_j^2 / sigma_j^2, nen moi trang
thai la CUNG MOT bai toan, chi khac cach tham so hoa: f* giong nhau, va w_0 o hai trang
thai ung voi cung mot mo hinh. Kiem thu 3 kiem chinh tinh chat nay.

PHU TRACH:
  BaiToan.f, BaiToan.f_va_grad, PhepChuanHoa, nghiem_doi_chung   -> Dong Thanh Tuan
  BaiToan.hessian, BaiToan.hang_so_lipschitz, so_dieu_kien       -> Tran Ngoc Thong
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

CAC_TRANG_THAI = ("tho", "zscore", "co_gian")


class BaiToan:
    """Bai toan toi uu o mot trang thai (tho / zscore / co_gian), dem so lan tinh.

    X: ma tran n x d (np.ndarray hoac scipy.sparse) DA o trang thai nay.
    trong_so_phat: vector do dai d; so hang phat la (lam/2) sum_j trong_so_phat_j * w_j^2.
    """

    def __init__(self, X, y: np.ndarray, mo_hinh: str, lam: float, trong_so_phat: np.ndarray):
        if mo_hinh not in ("tuyen_tinh", "logistic"):
            raise ValueError(f"mo hinh khong biet: {mo_hinh}")
        self.X, self.y, self.mo_hinh, self.lam = X, y, mo_hinh, lam
        self.pen = trong_so_phat
        self.n, self.d = X.shape
        self.so_lan_f = 0       # f() phai tang bien dem nay
        self.so_lan_grad = 0    # f_va_grad() phai tang bien dem nay

    def f(self, theta: np.ndarray) -> float:
        """Gia tri ham muc tieu tai theta. Tang self.so_lan_f."""
        # TODO(Tuan): cai dat. Logistic: dung np.logaddexp(0, z) de khong tran so.
        raise NotImplementedError("TODO(Tuan): BaiToan.f")

    def f_va_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Tinh f va gradient (do dai d + 1) cung luc, dung chung z = X w + b.

        Tinh la 1 lan gradient: tang self.so_lan_grad (khong tang so_lan_f).
        """
        # TODO(Tuan): cai dat. Logistic: dung scipy.special.expit cho sigmoid.
        raise NotImplementedError("TODO(Tuan): BaiToan.f_va_grad")

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        """Hessian day du (d + 1) x (d + 1). Tuyen tinh: khong phu thuoc theta.

        Phai chay duoc khi X la scipy.sparse.
        """
        if self.mo_hinh == "tuyen_tinh":
            s = np.ones(self.n)
        else:
            # Logistic: d^2 l / dz^2 = p (1 - p), p = sigmoid(z). Tinh z truc tiep, khong goi
            # self.f de khong lam lech bo dem so lan tinh f.
            p = expit(self.X @ theta[:-1] + theta[-1])
            s = p * (1.0 - p)
        return self._hessian_trong_so(s)

    def _hessian_trong_so(self, s: np.ndarray) -> np.ndarray:
        """H = (1/n) A^T diag(s) A + lam * diag(pen, 0), voi A = [X, 1].

        Khoi d x d la X^T S X / n + phat; hang/cot cuoi ung voi he so chan (khong phat).
        """
        X = self.X
        if sp.issparse(X):
            XtSX = (X.T @ X.multiply(s[:, None])).toarray()
            XtS1 = np.asarray(X.T @ s).ravel()
        else:
            XtSX = X.T @ (X * s[:, None])
            XtS1 = X.T @ s
        H = np.empty((self.d + 1, self.d + 1))
        H[:-1, :-1] = XtSX / self.n + self.lam * np.diag(self.pen)
        H[:-1, -1] = H[-1, :-1] = XtS1 / self.n
        H[-1, -1] = s.sum() / self.n
        return H

    def hang_so_lipschitz(self) -> float:
        """Hang so Lipschitz L TOAN CUC cua gradient (dung cho buoc 1/L).

        Logistic: dung p(1 - p) <= 1/4 de co can tren khong phu thuoc theta.
        """
        # Tuyen tinh: L = lambda_max(H) chinh xac. Logistic: H(theta) <= H voi s = 1/4 moi mau
        # (theo thu tu ma tran duong), nen lambda_max cua ma tran do la can tren toan cuc.
        s = np.full(self.n, 1.0 if self.mo_hinh == "tuyen_tinh" else 0.25)
        return float(np.linalg.eigvalsh(self._hessian_trong_so(s))[-1])

    @property
    def nnz(self) -> int:
        """So phan tu luu tru cua X (chi phi moi phep nhan ma tran - vector)."""
        return int(self.X.nnz) if hasattr(self.X, "nnz") else int(self.X.size)


class PhepChuanHoa:
    """Bien doi giua he goc (w, b) va he cua mot trang thai (v, c).

    zscore : x' = (x - mu) / sigma  ->  v = sigma w,  c = b + mu . w
    co_gian: x' = x / sigma          ->  v = sigma w,  c = b      (giu duoc do thua)
    tho    : khong doi (mu = 0, sigma = 1).
    Cot co do lech chuan 0: dat sigma = 1.
    """

    def __init__(self, X, trang_thai: str):
        if trang_thai not in CAC_TRANG_THAI:
            raise ValueError(f"trang thai khong biet: {trang_thai}")
        self.trang_thai = trang_thai
        # TODO(Tuan): tinh self.mu, self.sigma (vector do dai d) tu X; X co the la sparse.
        raise NotImplementedError("TODO(Tuan): PhepChuanHoa.__init__")

    def bien_doi_X(self, X):
        """Tra X o trang thai nay. zscore lam X thanh ma tran day dac (mat do thua)."""
        # TODO(Tuan): cai dat.
        raise NotImplementedError("TODO(Tuan): PhepChuanHoa.bien_doi_X")

    def sang_trang_thai(self, theta_goc: np.ndarray) -> np.ndarray:
        # TODO(Tuan): (w, b) -> (v, c) theo cong thuc o docstring lop.
        raise NotImplementedError("TODO(Tuan): PhepChuanHoa.sang_trang_thai")

    def ve_goc(self, theta_tt: np.ndarray) -> np.ndarray:
        # TODO(Tuan): (v, c) -> (w, b), nghich dao cua sang_trang_thai.
        raise NotImplementedError("TODO(Tuan): PhepChuanHoa.ve_goc")


def tao_bai_toan(X, y, mo_hinh: str, lam: float, trang_thai: str) -> tuple[BaiToan, PhepChuanHoa]:
    """Dung bai toan o mot trang thai: phat tinh tren he so goc => trong so 1 / sigma^2."""
    phep = PhepChuanHoa(X, trang_thai)
    bt = BaiToan(phep.bien_doi_X(X), y, mo_hinh, lam, trong_so_phat=1.0 / phep.sigma ** 2)
    return bt, phep


def nghiem_doi_chung(X, y, mo_hinh: str, lam: float, gtol: float = 1e-12,
                     maxiter: int = 200) -> np.ndarray:
    """Nghiem theta* tren HE GOC (do dai d + 1). Day la su that doi chung cua do an.

    Theo de xuat:
      tuyen tinh: giai truc tiep bang binh phuong toi thieu (QR/SVD), khong lap;
      logistic:   scipy.optimize.minimize(method="trust-exact") voi gtol rat chat.
    Bao cao phai neu duoc sai so cua chinh nghiem nay (vd. chuan gradient tai theta*).
    """
    # TODO(Tuan): cai dat. Goi y: giai trong he zscore (dieu kien tot) roi doi ve he goc.
    raise NotImplementedError("TODO(Tuan): nghiem_doi_chung")


def so_dieu_kien(bt: BaiToan, theta: np.ndarray) -> float:
    """kappa = tri rieng lon nhat / nho nhat cua Hessian tai theta."""
    tri_rieng = np.linalg.eigvalsh(bt.hessian(theta))   # tang dan; Hessian doi xung
    return float(tri_rieng[-1] / tri_rieng[0])
