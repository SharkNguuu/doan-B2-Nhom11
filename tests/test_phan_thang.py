"""Kiem thu don vi cho phan cua Vu Van Thang: L-BFGS."""

import numpy as np

from b2.bai_toan import tao_bai_toan_bac_hai
from b2.thuat_toan import BoDung, gd, lbfgs


def test_lbfgs_hoi_tu_va_it_vong_hon_gd():
    bt_lbfgs, theta0 = tao_bai_toan_bac_hai(200.0, 16, np.random.default_rng(42))
    bt_gd, _ = tao_bai_toan_bac_hai(200.0, 16, np.random.default_rng(42))

    bd_lbfgs = BoDung(f_sao=0.0, nguong=1e-6, tran=2000, luu_lich_su=True)
    theta = lbfgs(bt_lbfgs, theta0, bd_lbfgs, so_cap_lich_su=10)

    bd_gd = BoDung(f_sao=0.0, nguong=1e-6, tran=2000)
    gd(bt_gd, theta0, bd_gd, L=bt_gd.L)

    assert bd_lbfgs.hoi_tu
    assert bd_lbfgs.hut_cuoi <= 1e-6
    assert np.isfinite(bt_lbfgs.f(theta))
    assert bd_lbfgs.so_vong < bd_gd.so_vong
    assert len(bd_lbfgs.lich_su) == bd_lbfgs.so_vong + 1


def test_lbfgs_che_do_chi_dem_chay_dung_tran():
    # Chon d = 30 > tran = 5 de L-BFGS chua cham sai so may truoc khi dat tran.
    bt, theta0 = tao_bai_toan_bac_hai(500.0, 30, np.random.default_rng(7))
    bd = BoDung(f_sao=None, nguong=0.0, tran=5)

    lbfgs(bt, theta0, bd, so_cap_lich_su=3)

    assert bd.so_vong == 5
    assert not bd.hoi_tu


def test_lbfgs_dung_ngay_khi_diem_dau_da_dat_nguong():
    bt, _ = tao_bai_toan_bac_hai(50.0, 8, np.random.default_rng(0))
    bd = BoDung(f_sao=0.0, nguong=1e-6, tran=100)

    theta = lbfgs(bt, np.zeros(8), bd, so_cap_lich_su=5)

    assert bd.hoi_tu
    assert bd.so_vong == 0
    assert bt.so_lan_grad == 0
    np.testing.assert_array_equal(theta, np.zeros(8))
