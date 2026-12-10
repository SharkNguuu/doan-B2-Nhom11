"""Sinh du lieu tong hop co dac tinh dieu khien duoc, va do lai dac tinh tren mau.

PHU TRACH: Tran Ngoc Thong
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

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
    # TODO(Thong): cai dat. Goi y:
    #   - tuong quan deu rho: Z = sqrt(rho) * g + sqrt(1 - rho) * e, voi g ~ N(0,1) chung moi cot
    #   - thang do: sigma_j = np.logspace(0, log10(ti_le_thang_do), d)
    #   - nhan nen sinh tu du lieu da chuan hoa, de do kho phan tin hieu khong doi theo thang do;
    #     ghi ly do lua chon vao bao cao muc 1.
    raise NotImplementedError("TODO(Thong): sinh_du_lieu")


def do_dac_tinh(X: np.ndarray | sp.spmatrix) -> dict[str, float]:
    """Do lai dac tinh tren mau that su sinh ra (khong tin con so danh nghia).

    Tra ve dict co dung cac khoa:
      ti_le_thang_do_do, tuong_quan_do, do_thua_do, lech_tam_do, so_cot_hang
    (so_cot_hang: so cot co do lech chuan bang 0 — can xu ly rieng khi chuan hoa).
    """
    # TODO(Thong): cai dat; nho xu ly cot hang (do lech chuan = 0) khi do_thua = 0.99.
    raise NotImplementedError("TODO(Thong): do_dac_tinh")
