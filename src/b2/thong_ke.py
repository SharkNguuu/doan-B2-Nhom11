"""Khoang tin cay va do doc log-log.

PHU TRACH: khoang_tin_cay_log_ti_so -> Thien · do_doc_log_log -> Thang
"""

from __future__ import annotations

import numpy as np


def khoang_tin_cay_log_ti_so(tu: np.ndarray, mau: np.ndarray, muc: float = 0.95) -> dict:
    """Khoang tin cay kieu t cho trung binh log(tu / mau), ghep cap theo hat giong.

    Tra ve dict co dung cac khoa:
      k, tb_log, duoi_log, tren_log, ti_so, ti_so_duoi, ti_so_tren
    (ti_so* = exp cua cac gia tri log). Khi k < 2: cac gia tri la nan.
    Bao cao phai neu gia dinh cua khoang (doc lap, log ti so xap xi chuan).
    """
    # TODO(Thien): cai dat (scipy.stats.t.ppf).
    raise NotImplementedError("TODO(Thien): khoang_tin_cay_log_ti_so")


def do_doc_log_log(x: np.ndarray, y: np.ndarray) -> dict:
    """Hoi quy log y = a + p log x. Tra ve dict: do_doc, sai_so_chuan, r2."""
    # TODO(Thang): cai dat (scipy.stats.linregress).
    raise NotImplementedError("TODO(Thang): do_doc_log_log")
