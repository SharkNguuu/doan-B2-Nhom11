"""Sinh du lieu tong hop co dac tinh dieu khien duoc, va do lai dac tinh tren mau.

PHU TRACH: Tran Ngoc Thong
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

from .cau_hinh import CauHinhDuLieu


@dataclass
class DuLieu:
    X: np.ndarray | sp.csr_matrix   # du lieu tho, n x d (CSR neu do_thua > 0 va luu_csr)
    y_tuyen_tinh: np.ndarray        # nhan so thuc cho hoi quy tuyen tinh, do dai n
    y_logistic: np.ndarray          # nhan 0.0 / 1.0 cho hoi quy logistic, do dai n
    cau_hinh: CauHinhDuLieu


def sinh_du_lieu(c: CauHinhDuLieu, n: int, d: int, rng: np.random.Generator,
                 do_lech_nhieu: float = 0.5, luu_csr: bool = True) -> DuLieu:
    """Sinh X tho va hai bo nhan voi bon dac tinh trong c.

    Yeu cau:
      - Do lech chuan cac cot trai tu 1 toi c.ti_le_thang_do (max/min = ti_le_thang_do).
      - Moi cap cot co he so tuong quan xap xi c.tuong_quan.
      - Ti le phan tu bang 0 xap xi c.do_thua (so 0 phai la 0 that, khong bi lech tam).
      - Trung binh moi cot xap xi c.lech_tam lan do lech chuan cua cot do.
      - Moi ngau nhien CHI lay tu rng (cung rng => cung du lieu; kiem thu 1 kiem dieu nay).
      - Neu c.do_thua > 0 va luu_csr: tra X dang scipy.sparse.csr_matrix.
    """
    rho, s = c.tuong_quan, c.do_thua
    # Tuong quan deu: Z_j = sqrt(rho) g + sqrt(1 - rho) e_j, voi g chung cho moi cot.
    # Var(Z_j) = rho + (1 - rho) = 1 va Cov(Z_j, Z_k) = rho  =>  corr(Z_j, Z_k) = rho.
    g = rng.standard_normal((n, 1))
    e = rng.standard_normal((n, d))
    Z = np.sqrt(rho) * g + np.sqrt(1.0 - rho) * e
    # Thang do: sigma_j trai deu tren thang log tu 1 toi ti_le_thang_do.
    sigma = np.logspace(0.0, np.log10(c.ti_le_thang_do), d)
    # Lech tam cong TRUOC khi nhan mat na, de so 0 cua do thua van la 0 that.
    X = sigma * (Z + c.lech_tam)
    if s > 0:
        X = X * (rng.random((n, d)) >= s)

    # Nhan sinh tu X da chuan hoa: do kho cua phan tin hieu khong doi khi chi doi thang do.
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)          # cot hang (co the gap khi do_thua = 0.99)
    Xs = (X - mu) / sd
    v = rng.standard_normal(d) / np.sqrt(d)  # ||v||^2 ~ 1 => eta co phuong sai co 1 khi rho = 0
    b = rng.standard_normal()
    eta = Xs @ v + b
    y_tt = eta + do_lech_nhieu * rng.standard_normal(n)
    y_lg = (rng.random(n) < expit(eta)).astype(float)

    if s > 0 and luu_csr:
        X = sp.csr_matrix(X)
    return DuLieu(X=X, y_tuyen_tinh=y_tt, y_logistic=y_lg, cau_hinh=c)


def do_dac_tinh(X: np.ndarray | sp.spmatrix) -> dict[str, float]:
    """Do lai dac tinh tren mau that su sinh ra (khong tin con so danh nghia).

    Tra ve dict co dung cac khoa:
      ti_le_thang_do_do, tuong_quan_do, do_thua_do, lech_tam_do, so_cot_hang
    (so_cot_hang: so cot co do lech chuan bang 0 — can xu ly rieng khi chuan hoa).
    """
    Xd = X.toarray() if sp.issparse(X) else np.asarray(X)
    sd = Xd.std(axis=0)
    co_bien_thien = sd > 0                    # bo cot hang khoi cac ti so
    sd_duong = sd[co_bien_thien]
    mu = Xd.mean(axis=0)[co_bien_thien]
    R = np.atleast_2d(np.corrcoef(Xd[:, co_bien_thien], rowvar=False))
    ngoai_cheo = R[~np.eye(R.shape[0], dtype=bool)]
    return {
        "ti_le_thang_do_do": float(sd_duong.max() / sd_duong.min()),
        "tuong_quan_do": float(np.abs(ngoai_cheo).mean()) if ngoai_cheo.size else float("nan"),
        "do_thua_do": float(np.mean(Xd == 0)),
        "lech_tam_do": float(np.max(np.abs(mu) / sd_duong)),
        "so_cot_hang": int(np.sum(~co_bien_thien)),
    }
