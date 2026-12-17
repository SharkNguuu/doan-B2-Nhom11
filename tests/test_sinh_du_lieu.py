"""Kiem thu 1 (bat buoc, de muc 5.5): ham sinh du lieu — cung hat giong cho cung du lieu.

PHU TRACH: Dong Thanh Tuan (kiem thu), phoi hop Tran Ngoc Thong (sinh du lieu).
"""

import numpy as np
import pytest

from b2.cau_hinh import CauHinhDuLieu, sinh_rng
from b2.sinh_du_lieu import do_dac_tinh, sinh_du_lieu


def test_cung_hat_giong_cung_du_lieu():
    c = CauHinhDuLieu(10, 0, 0.9, 0)

    def sinh(i, csr):
        return sinh_du_lieu(c, 200, 8, sinh_rng(20262, c.ma, i), luu_csr=csr)

    a, b = sinh(0, True), sinh(0, False)
    np.testing.assert_array_equal(a.X.toarray(), b.X)
    np.testing.assert_array_equal(a.y_tuyen_tinh, b.y_tuyen_tinh)
    np.testing.assert_array_equal(a.y_logistic, b.y_logistic)
    assert not np.array_equal(b.X, sinh(1, False).X)


def test_dac_tinh_do_lai_gan_danh_nghia():
    c = CauHinhDuLieu(100, 0.5, 0, 1)
    dt = do_dac_tinh(sinh_du_lieu(c, 4000, 8, sinh_rng(20262, c.ma)).X)
    assert dt["ti_le_thang_do_do"] == pytest.approx(c.ti_le_thang_do, rel=0.08)
    assert dt["tuong_quan_do"] == pytest.approx(c.tuong_quan, abs=0.04)
    assert dt["lech_tam_do"] == pytest.approx(c.lech_tam, abs=0.1)
    thua = CauHinhDuLieu(100, 0, 0.9, 0)
    dt = do_dac_tinh(sinh_du_lieu(thua, 4000, 8, sinh_rng(20262, thua.ma)).X)
    assert dt["do_thua_do"] == pytest.approx(thua.do_thua, abs=0.01)
