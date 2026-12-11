"""Kiem thu 2 (bat buoc, de muc 5.5): ham do sai so tren truong hop nho tinh tay duoc.

PHU TRACH: Dong Thanh Tuan.
"""

import numpy as np
import pytest

from b2 import LoiDoDac
from b2.thuat_toan import BoDung, nesterov

def test_do_hut_tuong_doi_tinh_tay():
    """Khung chung (da cai): bo dung tinh dung do hut tuong doi."""
    bd = BoDung(f_sao=1.0, nguong=1e-6, tran=100)
    bd.ghi(5.0)               # f0 - f* = 4
    bd.ghi(2.0)               # (2 - 1) / 4
    assert bd.hut_cuoi == pytest.approx(0.25)
    assert bd.so_vong == 1


class HamBinhPhuong:
    """Hàm kiểm thử f(x)=x^T x/2 có nghiệm đúng x*=0."""

    def f(self, x):
        return 0.5 * float(np.dot(x, x))

    def f_va_grad(self, x):
        return self.f(x), np.asarray(x, dtype=float)


def test_bo_dung_bat_loi_f_sao_sai():
    """Cố ý đưa f* cao hơn cực tiểu thật; phép đo phải phát hiện sai đối chứng."""
    bt = HamBinhPhuong()
    bd = BoDung(f_sao=0.1, nguong=1e-6, tran=10)
    with pytest.raises(LoiDoDac, match="nghiem doi chung sai"):
        nesterov(bt, np.array([2.0]), bd, L=1.0, mu=1.0)
