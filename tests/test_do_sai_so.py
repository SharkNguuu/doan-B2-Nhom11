"""Kiem thu 2 (bat buoc, de muc 5.5): ham do sai so tren truong hop nho tinh tay duoc.

PHU TRACH: Dong Thanh Tuan.
"""

import pytest

from b2.thuat_toan import BoDung

TODO = "TODO(Tuan): viet kiem thu khi ham tuong ung da cai xong"


def test_do_hut_tuong_doi_tinh_tay():
    """Khung chung (da cai): bo dung tinh dung do hut tuong doi."""
    bd = BoDung(f_sao=1.0, nguong=1e-6, tran=100)
    bd.ghi(5.0)               # f0 - f* = 4
    bd.ghi(2.0)               # (2 - 1) / 4
    assert bd.hut_cuoi == pytest.approx(0.25)
    assert bd.so_vong == 1


@pytest.mark.skip(reason=TODO)
def test_so_dieu_kien_tinh_tay():
    # Chon X nho co Hessian cheo tinh tay duoc (vd. X = [[2,0],[-2,0],[0,1],[0,-1]], lambda = 0)
    # roi so so_dieu_kien voi dap so tinh tay.
    pass


@pytest.mark.skip(reason=TODO)
def test_khoang_tin_cay_tinh_tay():
    # khoang_tin_cay_log_ti_so tren 2-3 so lieu, so voi cong thuc t tinh tay (phoi hop Thien).
    pass


@pytest.mark.skip(reason=TODO)
def test_bo_dung_bat_loi_f_sao_sai():
    # "Loi do co y" (muc Xuat sac cua T1): dua f* lon hon cuc tieu that vao BoDung,
    # chay gd => phai phat LoiDoDac (pytest.raises), khong duoc im lang.
    pass
