"""Thi nghiệm riêng cho Nesterov; tham số được truyền từ config của đồ án.

Các hàm này ghi bảng/hình chuyên biệt vào thư mục kết quả, không sửa bảng tổng ket_qua.csv.
Runner chung cần gọi chúng và gộp các dòng bảy cột theo hợp đồng ở scripts/run_all.py.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit

from . import LoiDoDac
from .bai_toan import BaiToan, tao_bai_toan_bac_hai
from .cau_hinh import sinh_rng
from .thuat_toan import BoDung, nesterov


def _hoi_tu_tuong_doi(bt, theta0: np.ndarray, L: float, f_sao: float,
                       nguong: float, tran: int, nguong_am: float):
    """Hạ gradient dùng cho đối chứng κ trên bài toán bậc hai, cùng BoDung."""
    bd = BoDung(f_sao, nguong, tran, nguong_am, luu_lich_su=True)
    x = np.asarray(theta0, dtype=float).copy()
    if bd.ghi(bt.f(x)):
        return x, bd
    while True:
        _, grad = bt.f_va_grad(x)
        x = x - grad / L
        if bd.ghi(bt.f(x)):
            return x, bd


def _doc_log_ti_le(lich_su: list[float]) -> float:
    """Ước lượng slope log(error) theo vòng bằng bình phương tối thiểu tự cài."""
    e = np.asarray(lich_su, dtype=float)
    k = np.arange(e.size, dtype=float)
    hop_le = (k >= 1) & np.isfinite(e) & (e > np.finfo(float).tiny)
    if np.count_nonzero(hop_le) < 2:
        return float("nan")
    A = np.column_stack((k[hop_le], np.ones(np.count_nonzero(hop_le))))
    return float(np.linalg.lstsq(A, np.log(e[hop_le]), rcond=None)[0][0])


def chay_quet_kappa(kappas: list[float], d: int, hat_giong: int,
                    nguong: float, tran: int, nguong_am: float = 1e-9,
                    thu_muc_ket_qua: str | Path | None = None,
                    dpi: int = 150) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đo số vòng GD/Nesterov và slope hội tụ trên phổ Hessian được đặt trực tiếp.

    Mỗi κ tạo H=diag(geomspace(1/κ, 1, d)); cùng một điểm đầu được dùng cho GD và
    Nesterov. Trả về (bảng κ, bảng đường hội tụ). Nếu có thư mục đầu ra, ghi CSV và PNG.
    """
    kappas = [float(k) for k in kappas]
    if len(kappas) < 4 or any((not np.isfinite(k)) or k < 1.0 for k in kappas):
        raise ValueError("can it nhat bon gia tri kappa huu han >= 1")
    if d < 1 or (d == 1 and any(k > 1.0 for k in kappas)):
        raise ValueError("can d >= 2 de tao pho co kappa > 1")
    if not 0.0 < nguong < 1.0 or tran < 1:
        raise ValueError("nguong phai nam trong (0,1), tran phai duong")

    dong_kappa, dong_hoi_tu = [], []
    for kappa in kappas:
        bt, theta0 = tao_bai_toan_bac_hai(
            kappa, d, sinh_rng(hat_giong, "nesterov_quadratic", kappa, d))
        f0 = bt.f(theta0)
        bd_n = BoDung(0.0, nguong, tran, nguong_am, luu_lich_su=True)
        t0 = time.perf_counter()
        theta_n = nesterov(bt, theta0, bd_n, L=bt.L, mu=bt.mu)
        thoi_gian_n = time.perf_counter() - t0
        err_n = list(bd_n.lich_su)

        bt.so_lan_f = bt.so_lan_grad = 0
        t0 = time.perf_counter()
        _, bd_gd = _hoi_tu_tuong_doi(bt, theta0, bt.L, 0.0, nguong, tran, nguong_am)
        thoi_gian_gd = time.perf_counter() - t0
        err_gd = list(bd_gd.lich_su)

        dong_kappa.append({
            "kappa": kappa, "sqrt_kappa": np.sqrt(kappa), "d": d,
            "hat_giong": hat_giong, "nguong": nguong,
            "so_vong_nesterov": bd_n.so_vong, "hoi_tu_nesterov": bd_n.hoi_tu,
            "thoi_gian_nesterov_s": thoi_gian_n,
            "so_vong_gd": bd_gd.so_vong, "hoi_tu_gd": bd_gd.hoi_tu,
            "thoi_gian_gd_s": thoi_gian_gd,
            "du_doan_vong_sqrt_kappa": np.sqrt(kappa) * np.log(1.0 / nguong),
            "du_doan_vong_kappa": kappa * np.log(1.0 / nguong),
            "slope_log_error_nesterov": _doc_log_ti_le(err_n),
            "slope_ly_thuyet": (np.log1p(-1.0 / np.sqrt(kappa)) if kappa > 1.0 else float("nan")),
            "slope_tham_chieu_f_gap_bac_hai": (2.0 * np.log1p(-1.0 / np.sqrt(kappa))
                                                 if kappa > 1.0 else float("nan")),
            "sai_so_cuoi_nesterov": bd_n.hut_cuoi,
            "sai_so_cuoi_gd": bd_gd.hut_cuoi,
            "f0": f0, "f_cuoi_nesterov": float(bt.f(theta_n)),
        })
        for ten, errors in (("nesterov", err_n), ("gd", err_gd)):
            for vong, error in enumerate(errors):
                dong_hoi_tu.append({"kappa": kappa, "sqrt_kappa": np.sqrt(kappa),
                                    "thuat_toan": ten, "vong": vong,
                                    "hut_tuong_doi": error})

    bang = pd.DataFrame(dong_kappa)
    hoi_tu = pd.DataFrame(dong_hoi_tu)
    hop_le = bang[(bang["hoi_tu_nesterov"]) & (bang["kappa"] > 1.0)
                  & (bang["so_vong_nesterov"] > 0)]
    if len(hop_le) >= 2:
        x = np.log(hop_le["sqrt_kappa"].to_numpy())
        y = np.log(hop_le["so_vong_nesterov"].to_numpy())
        slope, intercept = np.linalg.lstsq(np.column_stack((x, np.ones_like(x))), y, rcond=None)[0]
        bang["bac_loglog_nesterov"] = float(slope)
        bang["he_so_loglog_nesterov"] = float(np.exp(intercept))
    else:
        bang["bac_loglog_nesterov"] = np.nan
        bang["he_so_loglog_nesterov"] = np.nan

    if thu_muc_ket_qua is not None:
        ra = Path(thu_muc_ket_qua)
        ra.mkdir(parents=True, exist_ok=True)
        bang.to_csv(ra / "nesterov_quet_kappa.csv", index=False)
        hoi_tu.to_csv(ra / "nesterov_duong_hoi_tu.csv", index=False)
        _ve_duong_hoi_tu(hoi_tu, ra / "nesterov_duong_hoi_tu.png", dpi)
        _ve_vong_sqrt_kappa(bang, ra / "nesterov_vong_vs_sqrt_kappa.png", dpi)
    return bang, hoi_tu


def _ve_duong_hoi_tu(hoi_tu: pd.DataFrame, tep: Path, dpi: int) -> None:
    ks = sorted(hoi_tu["kappa"].unique())
    san = np.finfo(np.float64).eps
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), squeeze=False)
    for ax, kappa in zip(axes[0], ks):
        for ten, net in (("nesterov", "-"), ("gd", "--")):
            df = hoi_tu[(hoi_tu.kappa == kappa) & (hoi_tu.thuat_toan == ten)]
            if df.empty:
                continue
            ax.semilogy(df.vong, np.maximum(df.hut_tuong_doi, san),
                        net, label=ten)
        if kappa > 1.0:
            dfn = hoi_tu[(hoi_tu.kappa == kappa) & (hoi_tu.thuat_toan == "nesterov")]
            if not dfn.empty:
                ks_vong = dfn.vong.to_numpy()
                q = 1.0 - 1.0 / np.sqrt(kappa)
                ax.semilogy(ks_vong, np.maximum(q**ks_vong, san),
                            ":", label=r"$(1-1/\sqrt{\kappa})^k$")
                ax.semilogy(ks_vong, np.maximum(q**(2 * ks_vong), san),
                            "-.", label=r"$(1-1/\sqrt{\kappa})^{2k}$ (quadratic gap)")
        ax.set_title(rf"$\kappa={kappa:g}$")
        ax.set_xlabel("Vòng lặp k")
        ax.set_ylabel("Độ hụt tương đối")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(tep, dpi=dpi)
    plt.close(fig)


def _ve_vong_sqrt_kappa(bang: pd.DataFrame, tep: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for ten, cot in (("nesterov", "so_vong_nesterov"), ("gd", "so_vong_gd")):
        ax.loglog(bang.sqrt_kappa, bang[cot], "o-", label=ten)
    ax.set_xlabel(r"$\sqrt{\kappa}$")
    ax.set_ylabel("Số vòng đến ngưỡng")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(tep, dpi=dpi)
    plt.close(fig)


def _hessian_logistic(bt: BaiToan, theta: np.ndarray) -> np.ndarray:
    """Hessian logistic đúng tại theta, gồm intercept không phạt."""
    if bt.mo_hinh != "logistic":
        raise ValueError("hàm này chỉ nhận bài toán logistic")
    X = bt.X.toarray() if sp.issparse(bt.X) else np.asarray(bt.X, dtype=float)
    A = np.column_stack((X, np.ones(bt.n)))
    p = expit(A @ theta)
    H = (A.T * (p * (1.0 - p) / bt.n)) @ A
    H[:-1, :-1] += np.diag(bt.lam * bt.pen)
    return H


def _L_toan_cuc_logistic(bt: BaiToan) -> float:
    """Cận Lipschitz toàn cục từ p(1-p)<=1/4, kể cả intercept."""
    X = bt.X.toarray() if sp.issparse(bt.X) else np.asarray(bt.X, dtype=float)
    A = np.column_stack((X, np.ones(bt.n)))
    H = (A.T @ A) / (4.0 * bt.n)
    H[:-1, :-1] += np.diag(bt.lam * bt.pen)
    return float(np.linalg.eigvalsh(H)[-1])


def chay_so_sanh_mu_logistic(bt: BaiToan, theta0: np.ndarray, theta_sao: np.ndarray,
                             nguong: float, tran: int, nguong_am: float = 1e-9,
                             thu_muc_ket_qua: str | Path | None = None
                             ) -> pd.DataFrame:
    """So μ=λmin(H(theta*)) với μ thay thế λmin(H(theta0)); ghi vòng và độ ổn định."""
    if bt.mo_hinh != "logistic":
        raise ValueError("can bai toan logistic")
    f_sao = bt.f(theta_sao)
    L = _L_toan_cuc_logistic(bt)
    cac_mu = {
        "hessian_tai_nghiem": float(np.linalg.eigvalsh(_hessian_logistic(bt, theta_sao))[0]),
        "hessian_tai_khoi_tao": float(np.linalg.eigvalsh(_hessian_logistic(bt, theta0))[0]),
    }
    dong = []
    for ten, mu in cac_mu.items():
        bd = BoDung(f_sao, nguong, tran, nguong_am, luu_lich_su=True)
        t0 = time.perf_counter()
        loi = ""
        try:
            theta = nesterov(bt, theta0, bd, L=L, mu=mu)
            f_cuoi = bt.f(theta)
            excess = max(0.0, max(bd.lich_su, default=0.0) - 1.0)
        except (ValueError, LoiDoDac, FloatingPointError) as exc:
            f_cuoi = float("nan")
            excess = float("nan")
            loi = f"{type(exc).__name__}: {exc}"
        dong.append({"cach_chon_mu": ten, "mu": mu, "L_toan_cuc": L,
                     "kappa_dieu_chinh": L / mu if mu > 0 else float("inf"),
                     "so_vong": bd.so_vong, "hoi_tu": bd.hoi_tu,
                     "hut_cuoi": bd.hut_cuoi, "f_sao": f_sao, "f_cuoi": f_cuoi,
                     "vuot_hut_toi_da": excess, "thoi_gian_s": time.perf_counter() - t0,
                     "loi": loi})
    bang = pd.DataFrame(dong)
    if thu_muc_ket_qua is not None:
        ra = Path(thu_muc_ket_qua)
        ra.mkdir(parents=True, exist_ok=True)
        bang.to_csv(ra / "nesterov_anh_huong_mu.csv", index=False)
    return bang


def lap_bang_ba_nguon_sai_so(bt, theta_sao: np.ndarray, theta_dung: np.ndarray,
                              kappa: float, theta_lstsq: np.ndarray | None = None,
                              theta_trust_exact: np.ndarray | None = None,
                              theta0: np.ndarray | None = None,
                              so_vong: int | None = None,
                              thu_muc_ket_qua: str | Path | None = None) -> pd.DataFrame:
    """Tách sai số nghiệm đối chứng, tối ưu lúc dừng và sàn epsilon thành ba dòng.

    Với bài toán tuyến tính, truyền cả nghiệm từ lstsq và trust-exact để lưu thêm khoảng
    cách giữa hai nghiệm. `kappa` phải là số điều kiện Hessian đo được trên cùng bài toán.
    """
    theta_sao = np.asarray(theta_sao, dtype=float)
    theta_dung = np.asarray(theta_dung, dtype=float)
    f_sao = bt.f(theta_sao)
    grad_sao = bt.f_va_grad(theta_sao)[1]
    f_dung = bt.f(theta_dung)
    f0 = bt.f(np.asarray(theta0, dtype=float)) if theta0 is not None else float("nan")
    gap = float(f_dung - f_sao)
    gap_tuong_doi = gap / (f0 - f_sao) if np.isfinite(f0) and f0 > f_sao else float("nan")
    delta_lstsq_trust = float("nan")
    if theta_lstsq is not None and theta_trust_exact is not None:
        theta_lstsq = np.asarray(theta_lstsq, dtype=float)
        theta_trust_exact = np.asarray(theta_trust_exact, dtype=float)
        if theta_lstsq.shape != theta_trust_exact.shape:
            raise ValueError("hai nghiem tham chieu khong cung kich thuoc")
        delta_lstsq_trust = float(np.linalg.norm(theta_lstsq - theta_trust_exact))

    eps = float(np.finfo(np.float64).eps)
    chung = {"mo_hinh": getattr(bt, "mo_hinh", "bac_hai"), "n": getattr(bt, "n", np.nan),
             "d": getattr(bt, "d", theta_sao.size - 1), "kappa": float(kappa),
             "so_vong": so_vong, "f_sao": f_sao, "f_dung": f_dung,
             "gap_tuong_doi": gap_tuong_doi, "delta_lstsq_trust": delta_lstsq_trust}
    bang = pd.DataFrame([
        {**chung, "nguon_sai_so": "nghiem_doi_chung", "chi_so": "||grad f(w*)||_2",
         "gia_tri": float(np.linalg.norm(grad_sao)), "don_vi": "norm gradient",
         "epsilon_float64": eps, "epsilon_nhan_kappa": eps * kappa,
         "do_phan_giai_f_uoc_tinh": eps * max(1.0, abs(f_sao))},
        {**chung, "nguon_sai_so": "sai_so_toi_uu", "chi_so": "f(theta_dung)-f*",
         "gia_tri": gap, "don_vi": "objective", "epsilon_float64": eps,
         "epsilon_nhan_kappa": eps * kappa,
         "do_phan_giai_f_uoc_tinh": eps * max(1.0, abs(f_sao))},
        {**chung, "nguon_sai_so": "san_epsilon_may", "chi_so": "epsilon_float64*kappa",
         "gia_tri": eps * kappa, "don_vi": "relative scale estimate",
         "epsilon_float64": eps, "epsilon_nhan_kappa": eps * kappa,
         "do_phan_giai_f_uoc_tinh": eps * max(1.0, abs(f_sao))},
    ])
    if thu_muc_ket_qua is not None:
        ra = Path(thu_muc_ket_qua)
        ra.mkdir(parents=True, exist_ok=True)
        bang.to_csv(ra / "nesterov_ba_nguon_sai_so.csv", index=False)
    return bang
