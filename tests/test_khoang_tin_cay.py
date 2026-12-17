"""Kiem thu khoang tin cay kieu t cho log ti so (ghep cap theo hat giong).

PHU TRACH: Luong Trong Thien.
"""

import numpy as np
import pytest

from b2.thong_ke import khoang_tin_cay_log_ti_so


def test_khoang_tin_cay_tinh_tay():
    # log ti so = [1, 2, 3]: tb = 2, s = 1, k = 3, t(0,975; 2) = 4,302653
    # nua do rong = 4,302653 * 1 / sqrt(3) = 2,484138
    tu = np.exp([1.0, 2.0, 3.0])
    r = khoang_tin_cay_log_ti_so(tu, np.ones(3), 0.95)
    assert r["k"] == 3
    assert r["tb_log"] == pytest.approx(2.0)
    assert r["duoi_log"] == pytest.approx(2.0 - 2.484138, abs=1e-5)
    assert r["tren_log"] == pytest.approx(2.0 + 2.484138, abs=1e-5)
    assert r["ti_so"] == pytest.approx(np.exp(2.0))
    assert r["ti_so_duoi"] == pytest.approx(np.exp(r["duoi_log"]))


def test_khoang_tin_cay_it_hon_hai_cap_tra_nan():
    r = khoang_tin_cay_log_ti_so(np.array([100.0]), np.array([10.0]))
    assert r["k"] == 1
    assert np.isnan(r["duoi_log"]) and np.isnan(r["tren_log"]) and np.isnan(r["ti_so"])


def test_khoang_tin_cay_bo_cap_khong_hop_le():
    tu = np.array([100.0, np.nan, 90.0, 110.0])
    mau = np.array([10.0, 10.0, 0.0, 11.0])     # cap 2 co nan, cap 3 co mau = 0
    r = khoang_tin_cay_log_ti_so(tu, mau)
    assert r["k"] == 2


def test_khoang_tin_cay_ti_so_khong_doi_va_muc_rong_hon():
    r0 = khoang_tin_cay_log_ti_so(10.0 * np.ones(5), np.ones(5))
    assert r0["duoi_log"] == pytest.approx(np.log(10.0))
    assert r0["tren_log"] == pytest.approx(np.log(10.0))
    tu = np.array([100.0, 110.0, 95.0, 105.0, 102.0])
    mau = np.array([10.0, 11.0, 10.0, 10.0, 10.0])
    r95 = khoang_tin_cay_log_ti_so(tu, mau, 0.95)
    r99 = khoang_tin_cay_log_ti_so(tu, mau, 0.99)
    assert r99["tren_log"] - r99["duoi_log"] > r95["tren_log"] - r95["duoi_log"]