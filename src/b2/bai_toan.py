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

from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit

from .cau_hinh import doc_cau_hinh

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
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.d + 1,):
            raise ValueError(f"theta phai co shape {(self.d + 1,)}")
        self.so_lan_f += 1
        z = np.asarray(self.X @ theta[:-1]).reshape(-1) + theta[-1]
        if self.mo_hinh == "tuyen_tinh":
            residual = z - self.y
            loss = 0.5 * np.mean(residual * residual)
        else:
            loss = np.mean(np.logaddexp(0.0, z) - self.y * z)
        return float(loss + 0.5 * self.lam * np.dot(self.pen, theta[:-1] ** 2))

    def f_va_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Tinh f va gradient (do dai d + 1) cung luc, dung chung z = X w + b.

        Tinh la 1 lan gradient: tang self.so_lan_grad (khong tang so_lan_f).
        """
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.d + 1,):
            raise ValueError(f"theta phai co shape {(self.d + 1,)}")
        self.so_lan_grad += 1
        z = np.asarray(self.X @ theta[:-1]).reshape(-1) + theta[-1]
        if self.mo_hinh == "tuyen_tinh":
            residual = z - self.y
            loss = 0.5 * np.mean(residual * residual)
        else:
            residual = expit(z) - self.y
            loss = np.mean(np.logaddexp(0.0, z) - self.y * z)
        grad_w = np.asarray(self.X.T @ residual).reshape(-1) / self.n
        grad_w += self.lam * self.pen * theta[:-1]
        grad = np.concatenate((grad_w, [np.mean(residual)]))
        value = loss + 0.5 * self.lam * np.dot(self.pen, theta[:-1] ** 2)
        return float(value), grad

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
        if len(X.shape) != 2:
            raise ValueError("X phai la ma tran hai chieu")
        d = X.shape[1]
        if trang_thai == "tho":
            self.mu = np.zeros(d, dtype=float)
            self.sigma = np.ones(d, dtype=float)
            return
        if sp.issparse(X):
            mean = np.asarray(X.mean(axis=0)).reshape(-1)
            mean_sq = np.asarray(X.multiply(X).mean(axis=0)).reshape(-1)
            variance = np.maximum(mean_sq - mean * mean, 0.0)
        else:
            X = np.asarray(X, dtype=float)
            mean = np.mean(X, axis=0)
            variance = np.var(X, axis=0)
        sigma = np.sqrt(variance)
        sigma[sigma == 0.0] = 1.0
        self.mu = mean if trang_thai == "zscore" else np.zeros(d, dtype=float)
        self.sigma = sigma

    def bien_doi_X(self, X):
        """Tra X o trang thai nay. zscore lam X thanh ma tran day dac (mat do thua)."""
        if self.trang_thai == "tho":
            return X.copy() if sp.issparse(X) else np.asarray(X, dtype=float).copy()
        if self.trang_thai == "co_gian" and sp.issparse(X):
            return X.multiply(1.0 / self.sigma).tocsr()
        X_dense = X.toarray() if sp.issparse(X) else np.asarray(X, dtype=float)
        return (X_dense - self.mu) / self.sigma

    def sang_trang_thai(self, theta_goc: np.ndarray) -> np.ndarray:
        theta_goc = np.asarray(theta_goc, dtype=float)
        if theta_goc.shape != (self.sigma.size + 1,):
            raise ValueError(f"theta phai co shape {(self.sigma.size + 1,)}")
        w = theta_goc[:-1]
        c = theta_goc[-1] + np.dot(self.mu, w)
        return np.concatenate((self.sigma * w, [c]))

    def ve_goc(self, theta_tt: np.ndarray) -> np.ndarray:
        theta_tt = np.asarray(theta_tt, dtype=float)
        if theta_tt.shape != (self.sigma.size + 1,):
            raise ValueError(f"theta phai co shape {(self.sigma.size + 1,)}")
        w = theta_tt[:-1] / self.sigma
        b = theta_tt[-1] - np.dot(self.mu, w)
        return np.concatenate((w, [b]))


class BaiToanBacHai:
    """Bài toán bậc hai chéo, có phổ Hessian và κ được đặt trực tiếp."""

    def __init__(self, tri_rieng: np.ndarray):
        self.tri_rieng = np.asarray(tri_rieng, dtype=float)
        if self.tri_rieng.ndim != 1 or self.tri_rieng.size == 0:
            raise ValueError("tri_rieng phai la vector khong rong")
        if np.any(~np.isfinite(self.tri_rieng)) or np.any(self.tri_rieng <= 0.0):
            raise ValueError("cac tri rieng phai huu han va duong")
        self.n, self.d = 1, self.tri_rieng.size
        self.so_lan_f = 0
        self.so_lan_grad = 0

    @property
    def L(self) -> float:
        return float(np.max(self.tri_rieng))

    @property
    def mu(self) -> float:
        return float(np.min(self.tri_rieng))

    @property
    def kappa(self) -> float:
        return self.L / self.mu

    def f(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.d,):
            raise ValueError(f"theta phai co shape {(self.d,)}")
        self.so_lan_f += 1
        return float(0.5 * np.dot(self.tri_rieng, theta * theta))

    def f_va_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.d,):
            raise ValueError(f"theta phai co shape {(self.d,)}")
        self.so_lan_grad += 1
        grad = self.tri_rieng * theta
        return float(0.5 * np.dot(self.tri_rieng, theta * theta)), grad


def tao_bai_toan_bac_hai(kappa: float, d: int, rng: np.random.Generator
                          ) -> tuple[BaiToanBacHai, np.ndarray]:
    """Tạo f(x)=xᵀHx/2 với phổ nằm trong [1/κ, 1] và điểm đầu xác định bởi rng."""
    if not np.isfinite(kappa) or kappa < 1.0:
        raise ValueError("kappa phai huu han va >= 1")
    if not isinstance(d, int) or d < 1 or (d == 1 and kappa > 1.0):
        raise ValueError("d phai >= 1; voi kappa > 1 can d >= 2")
    if kappa == 1.0:
        tri_rieng = np.ones(d, dtype=float)
    else:
        tri_rieng = np.geomspace(1.0 / kappa, 1.0, d)
    bt = BaiToanBacHai(tri_rieng)
    theta0 = np.asarray(rng.normal(size=d), dtype=float)
    return bt, theta0


def tao_bai_toan(X, y, mo_hinh: str, lam: float, trang_thai: str) -> tuple[BaiToan, PhepChuanHoa]:
    """Dung bai toan o mot trang thai: phat tinh tren he so goc => trong so 1 / sigma^2."""
    phep = PhepChuanHoa(X, trang_thai)
    bt = BaiToan(phep.bien_doi_X(X), y, mo_hinh, lam, trong_so_phat=1.0 / phep.sigma ** 2)
    return bt, phep


def nghiem_doi_chung(X, y, mo_hinh: str, lam: float, gtol: float = 1e-12,
                     maxiter: int = 200, *, grad_inf_min: float | None = None) -> np.ndarray:
    """Nghiem theta* tren HE GOC (do dai d + 1). Day la su that doi chung cua do an.

    Theo de xuat:
      tuyen tinh: giai truc tiep bang binh phuong toi thieu (QR/SVD), khong lap;
      logistic:   scipy.optimize.minimize(method="trust-exact") voi gtol rat chat.
    trust-exact co the dung vi sai so cua mo hinh gan bang sai so may, truoc khi dat gtol.
    Hau kiem chap nhan ||gradient||_inf <= max(10 * gtol, grad_inf_min).
    Neu goi truc tiep, mac dinh lay logistic_grad_inf_min tu config.yaml.
    """
    if mo_hinh not in ("tuyen_tinh", "logistic"):
        raise ValueError(f"mo hinh khong biet: {mo_hinh}")
    if lam < 0 or not np.isfinite(lam):
        raise ValueError("lam phai la so huu han khong am")
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.shape[0] != y.size:
        raise ValueError("X va y khong cung so mau")

    phep = PhepChuanHoa(X, "zscore")
    X_tt = phep.bien_doi_X(X)
    pen = 1.0 / (phep.sigma ** 2)
    bt = BaiToan(X_tt, y, mo_hinh, lam, pen)
    if mo_hinh == "tuyen_tinh":
        A = np.column_stack((np.asarray(X_tt, dtype=float), np.ones(y.size)))
        R = np.zeros((bt.d, bt.d + 1), dtype=float)
        R[:, :-1] = np.diag(np.sqrt(y.size * lam * pen))
        A_aug = np.vstack((A, R))
        y_aug = np.concatenate((y, np.zeros(bt.d)))
        theta_tt = np.linalg.lstsq(A_aug, y_aug, rcond=None)[0]
        return phep.ve_goc(theta_tt)

    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("nhan logistic chi duoc chua 0 va 1")
    ti_le_duong = float(np.mean(y))
    if ti_le_duong in (0.0, 1.0):
        raise ValueError("logistic khong co nghiem huu han khi moi nhan giong nhau")
    if grad_inf_min is None:
        ch = doc_cau_hinh(Path(__file__).resolve().parents[2] / "config.yaml")
        grad_inf_min = ch["bai_toan"]["doi_chung"]["logistic_grad_inf_min"]
    if not np.isfinite(grad_inf_min) or grad_inf_min < 0:
        raise ValueError("logistic_grad_inf_min phai la so huu han khong am")

    X_dense = np.asarray(X_tt, dtype=float)
    A = np.column_stack((X_dense, np.ones(y.size)))

    def hessian(theta):
        z = A @ theta
        p = expit(z)
        H = (A.T * (p * (1.0 - p) / y.size)) @ A
        H[:-1, :-1] += np.diag(lam * pen)
        return H

    theta0 = np.zeros(bt.d + 1, dtype=float)
    theta0[-1] = np.log(ti_le_duong / (1.0 - ti_le_duong))
    ket_qua = minimize(bt.f, theta0, method="trust-exact", jac=lambda t: bt.f_va_grad(t)[1],
                       hess=hessian, options={"gtol": gtol, "maxiter": maxiter})
    theta_tt = np.asarray(ket_qua.x, dtype=float)
    grad_inf = np.linalg.norm(bt.f_va_grad(theta_tt)[1], ord=np.inf)
    grad_inf_tol = max(10.0 * gtol, grad_inf_min)
    if not np.all(np.isfinite(theta_tt)) or not np.isfinite(grad_inf) or grad_inf > grad_inf_tol:
        raise RuntimeError("trust-exact khong dat gtol: "
                           f"success={ket_qua.success}, grad_inf={grad_inf:.3e}, "
                           f"grad_inf_tol={grad_inf_tol:.3e}, "
                           f"message={ket_qua.message}")
    return phep.ve_goc(theta_tt)


def so_dieu_kien(bt: BaiToan, theta: np.ndarray) -> float:
    """kappa = tri rieng lon nhat / nho nhat cua Hessian tai theta."""
    tri_rieng = np.linalg.eigvalsh(bt.hessian(theta))   # tang dan; Hessian doi xung
    return float(tri_rieng[-1] / tri_rieng[0])
