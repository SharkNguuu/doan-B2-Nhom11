"""Khoang tin cay va do doc log-log.

PHU TRACH: khoang_tin_cay_log_ti_so -> Thien · do_doc_log_log -> Thang
"""

from __future__ import annotations

import numpy as np

from scipy import stats

def khoang_tin_cay_log_ti_so(tu: np.ndarray, mau: np.ndarray, muc: float = 0.95) -> dict:
    """Khoang tin cay kieu t cho trung binh log(tu / mau), ghep cap theo hat giong.

    Tra ve dict co dung cac khoa:
      k, tb_log, duoi_log, tren_log, ti_so, ti_so_duoi, ti_so_tren
    (ti_so* = exp cua cac gia tri log). Khi k < 2: cac gia tri la nan.
    Bao cao phai neu gia dinh cua khoang (doc lap, log ti so xap xi chuan).
    """
    tu = np.asarray(tu, dtype=float)
    mau = np.asarray(mau, dtype=float)
    dung = np.isfinite(tu) & np.isfinite(mau) & (tu > 0) & (mau > 0)
    d = np.log(tu[dung]) - np.log(mau[dung])      # log ti so cua tung cap hat giong
    k = int(d.size)
    nan = float("nan")
    if k < 2:
        return {"k": k, "tb_log": nan, "duoi_log": nan, "tren_log": nan,
                "ti_so": nan, "ti_so_duoi": nan, "ti_so_tren": nan}
    tb = float(d.mean())
    sai_so = float(d.std(ddof=1) / np.sqrt(k))
    t = float(stats.t.ppf(0.5 + muc / 2, k - 1))  # k - 1 bac tu do
    duoi, tren = tb - t * sai_so, tb + t * sai_so
    return {"k": k, "tb_log": tb, "duoi_log": duoi, "tren_log": tren,
            "ti_so": float(np.exp(tb)), "ti_so_duoi": float(np.exp(duoi)),
            "ti_so_tren": float(np.exp(tren))}


def do_doc_log_log(x: np.ndarray, y: np.ndarray) -> dict:
    """Hoi quy log y = a + p log x. Tra ve dict: do_doc, sai_so_chuan, r2."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x va y phai cung kich thuoc")
    dung = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    nan = float("nan")
    if int(np.count_nonzero(dung)) < 2:
        return {"do_doc": nan, "sai_so_chuan": nan, "r2": nan}
    lx, ly = np.log(x[dung]), np.log(y[dung])
    if np.all(lx == lx[0]):
        return {"do_doc": nan, "sai_so_chuan": nan, "r2": nan}
    kq = stats.linregress(lx, ly)
    return {
        "do_doc": float(kq.slope),
        "sai_so_chuan": float(kq.stderr),
        "r2": float(kq.rvalue ** 2),
    }
