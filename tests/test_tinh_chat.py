"""Kiem thu 3 (bat buoc, de muc 5.5): mot tinh chat dung voi moi dau vao hop le.

PHU TRACH: Dong Thanh Tuan.
"""

import pytest

TODO = "TODO(Tuan): viet kiem thu khi bai_toan da cai xong"


@pytest.mark.skip(reason=TODO)
def test_f_bat_bien_qua_chuan_hoa():
    # Chuan hoa la doi bien: voi moi du lieu va moi theta_goc,
    # f o trang thai tho, zscore, co_gian tai phep.sang_trang_thai(theta_goc) phai bang nhau
    # (sai so tuong doi ~1e-10), va ve_goc(sang_trang_thai(theta)) == theta.
    # Nen chay voi nhieu cau hinh (pytest.mark.parametrize), ca du lieu thua.
    pass


@pytest.mark.skip(reason=TODO)
def test_gradient_bang_0_tai_nghiem_doi_chung():
    # Tai theta* tu nghiem_doi_chung, chuan gradient phai rat nho (tuyen tinh va logistic).
    pass
