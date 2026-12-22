"""Kiem thu don vi cho phan cua Vu Van Thang: L-BFGS, do bo nho dinh, do doc log-log."""

import importlib.util
from pathlib import Path
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from b2.bai_toan import tao_bai_toan_bac_hai
from b2.cau_hinh import doc_cau_hinh
from b2.do_dac import do_bo_nho_dinh
from b2.thi_nghiem import chay_chi_phi
from b2.thong_ke import do_doc_log_log
from b2.thuat_toan import BoDung, gd, lbfgs
from b2.ve_hinh import hinh_chi_phi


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


def test_do_bo_nho_dinh_tra_so_nguyen_duong_va_giu_nguyen_bo_dem():
    bt, theta0 = tao_bai_toan_bac_hai(100.0, 32, np.random.default_rng(11))
    bt.so_lan_f, bt.so_lan_grad = 3, 7

    dinh_gd = do_bo_nho_dinh("gd", bt, theta0, so_vong=10, tham_so={"L": bt.L})
    dinh_lbfgs = do_bo_nho_dinh("lbfgs", bt, theta0, so_vong=10, tham_so={"so_cap_lich_su": 5})

    assert isinstance(dinh_gd, int) and dinh_gd > 0
    assert isinstance(dinh_lbfgs, int) and dinh_lbfgs > 0
    assert not tracemalloc.is_tracing()
    assert (bt.so_lan_f, bt.so_lan_grad) == (3, 7)


def test_do_doc_log_log_khop_luat_luy_thua_chinh_xac():
    x = np.array([1000.0, 2000.0, 4000.0, 8000.0])
    y = 2.5e-6 * (x ** 1.5)
    kq = do_doc_log_log(x, y)

    assert kq["do_doc"] == pytest.approx(1.5, rel=1e-12)
    assert kq["sai_so_chuan"] == pytest.approx(0.0, abs=1e-12)
    assert kq["r2"] == pytest.approx(1.0, rel=1e-12)


def test_do_doc_log_log_tra_nan_khi_khong_du_diem_hop_le():
    kq = do_doc_log_log(np.array([1000.0, -5.0]), np.array([1.0, 2.0]))
    assert np.isnan(kq["do_doc"])
    assert np.isnan(kq["sai_so_chuan"])
    assert np.isnan(kq["r2"])


def test_chay_chi_phi_va_hinh_chi_phi_dung_cot_va_tao_png(tmp_path):
    ch = doc_cau_hinh("config_thu_nhanh.yaml")
    ch["dau_ra"]["thu_muc"] = str(tmp_path)
    ch["du_lieu"]["d"] = 8
    ch["bai_toan"]["mo_hinh"] = ["tuyen_tinh"]
    ch["do_dac"]["chi_phi"] = {
        "kich_co_n": [100, 200, 400, 800],
        "so_vong_co_dinh": 15,
        "so_lan_lap": 2,
        "so_lan_lap_lbfgs": 3,
        "mo_rong_thua": {
            "kich_co_n": [1600],
            "so_vong_co_dinh": 10,
            "so_lan_lap": 2,
        },
    }

    cp, dd = chay_chi_phi(ch)

    cot_cp = {
        "ma_cau_hinh", "mo_hinh", "trang_thai", "thuat_toan", "n", "nnz",
        "so_vong", "so_lan_grad", "thoi_gian_s", "thoi_gian_moi_vong_s",
        "thoi_gian_moi_grad_s", "la_mo_rong",
    }
    assert cot_cp <= set(cp.columns)
    cot_dd = {
        "ma_cau_hinh", "mo_hinh", "trang_thai", "thuat_toan",
        "do_doc", "sai_so_chuan", "r2",
        "do_doc_moi_grad", "sai_so_chuan_moi_grad", "r2_moi_grad",
    }
    assert cot_dd <= set(dd.columns)
    # Co ca cau hinh goc (day) va cau hinh thua nhat (0.9); mo_rong_thua chi chay tren cau hinh thua.
    assert cp["ma_cau_hinh"].nunique() == 2
    mr = cp[cp["la_mo_rong"]]
    assert not mr.empty
    assert set(mr["n"]) == {1600}
    assert mr["ma_cau_hinh"].nunique() == 1
    assert "th=0.9" in mr["ma_cau_hinh"].iloc[0]

    # Bo nho duoc ghi rieng, moi co n goc co dung mot phep do trong moi nhom.
    bn = pd.read_csv(tmp_path / "bo_nho.csv")
    khoa = ["ma_cau_hinh", "mo_hinh", "trang_thai", "thuat_toan"]
    cot = khoa + ["n"]
    assert list(bn.columns) == cot + ["bo_nho_byte", "do_doc", "sai_so_chuan", "r2"]
    assert "bo_nho_byte" not in cp and "bo_nho_byte" not in dd
    assert not bn.duplicated(cot).any()
    pd.testing.assert_frame_equal(
        bn[cot].sort_values(cot, ignore_index=True),
        cp.loc[~cp["la_mo_rong"], cot].sort_values(cot, ignore_index=True),
    )
    assert (bn["bo_nho_byte"] > 0).all()
    for _, nhom in bn.groupby(khoa):
        hq = do_doc_log_log(nhom["n"].to_numpy(), nhom["bo_nho_byte"].to_numpy())
        for ten, gia_tri in hq.items():
            np.testing.assert_allclose(nhom[ten], gia_tri, rtol=1e-10, atol=1e-12)

    # Kiem tra cac diem la_mo_rong KHONG duoc dua vao hoi quy do doc.
    for _, hang in dd.iterrows():
        nhom_goc = cp[
            (~cp["la_mo_rong"])
            & (cp["ma_cau_hinh"] == hang["ma_cau_hinh"])
            & (cp["mo_hinh"] == hang["mo_hinh"])
            & (cp["trang_thai"] == hang["trang_thai"])
            & (cp["thuat_toan"] == hang["thuat_toan"])
        ].sort_values("n")
        hq_goc = do_doc_log_log(
            nhom_goc["n"].to_numpy(float),
            nhom_goc["thoi_gian_moi_vong_s"].to_numpy(float),
        )
        assert hang["do_doc"] == pytest.approx(hq_goc["do_doc"], rel=1e-12)
    assert np.all(cp["so_vong"] > 0)
    assert np.all(cp["so_lan_grad"] > 0)
    assert np.all(np.isfinite(cp["thoi_gian_moi_vong_s"]))
    assert np.all(np.isfinite(cp["thoi_gian_moi_grad_s"]))
    assert np.allclose(cp["thoi_gian_moi_vong_s"], cp["thoi_gian_s"] / cp["so_vong"])
    assert np.allclose(cp["thoi_gian_moi_grad_s"], cp["thoi_gian_s"] / cp["so_lan_grad"])
    assert np.all(np.isfinite(dd["do_doc"]))
    assert np.all(np.isfinite(dd["do_doc_moi_grad"]))

    tep = hinh_chi_phi(ch, cp, tmp_path)
    assert tep == tmp_path / "h4_chi_phi_log_log.png"
    assert tep.is_file() and tep.stat().st_size > 0


def _nap_run_all():
    duong = Path(__file__).resolve().parents[1] / "scripts" / "run_all.py"
    spec = importlib.util.spec_from_file_location("run_all_kiem_thu", duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("so_vong, hoi_tu, ket_thuc", [
    (19, False, "dung_som"),
    (20, False, "cham_tran"),
    (20, True, "hoi_tu"),
])
def test_bang_ket_qua_phan_loai_trang_thai_dung(so_vong, hoi_tu, ket_thuc):
    mod = _nap_run_all()
    ch = doc_cau_hinh("config.yaml")
    ch["thuat_toan"]["dung"]["tran_vong_lap"] = 20
    luoi = pd.DataFrame([{
        "ma_cau_hinh": "td=100|tq=0|th=0|lt=0",
        "mo_hinh": "tuyen_tinh",
        "trang_thai": "tho",
        "thuat_toan": "lbfgs",
        "hat_giong": 0,
        "n": 2000,
        "so_vong": so_vong,
        "so_lan_grad": 25,
        "thoi_gian_s": 0.01,
        "bo_nho_byte": None,
        "hut_cuoi": 1e-7 if hoi_tu else 1e-3,
        "hoi_tu": hoi_tu,
    }])

    kq = mod.bang_ket_qua(ch, luoi, None)
    assert f"ket_thuc={ket_thuc}," in kq.loc[0, "ghi_chu"]


def test_bang_ket_qua_du_7_cot_va_ghi_chu_khong_phu_thuoc_thoi_gian():
    mod = _nap_run_all()
    ch = doc_cau_hinh("config.yaml")
    luoi = pd.DataFrame([
        {
            "ma_cau_hinh": "td=100|tq=0|th=0|lt=0",
            "mo_hinh": "tuyen_tinh",
            "trang_thai": "tho",
            "thuat_toan": "lbfgs",
            "hat_giong": 0,
            "n": 2000,
            "so_vong": 38,
            "so_lan_grad": 42,
            "thoi_gian_s": 0.015,
            "bo_nho_byte": 16384,
            "hut_cuoi": 4.2e-7,
            "hoi_tu": True,
        },
        {
            "ma_cau_hinh": "td=1000|tq=0|th=0|lt=0",
            "mo_hinh": "logistic",
            "trang_thai": "tho",
            "thuat_toan": "gd",
            "hat_giong": 1,
            "n": 2000,
            "so_vong": 10000,
            "so_lan_grad": 10001,
            "thoi_gian_s": 0.85,
            "bo_nho_byte": None,
            "hut_cuoi": 1.3e-2,
            "hoi_tu": False,
        },
    ])
    chi_phi = pd.DataFrame([
        {
            "ma_cau_hinh": "td=100|tq=0|th=0.99|lt=0",
            "mo_hinh": "tuyen_tinh",
            "trang_thai": "tho",
            "thuat_toan": "lbfgs",
            "n": 4000,
            "nnz": 2000,
            "so_vong": 50,
            "so_lan_grad": 55,
            "thoi_gian_s": 0.025,
            "thoi_gian_moi_vong_s": 0.0005,
        }
    ])

    kq1 = mod.bang_ket_qua(ch, luoi, chi_phi)
    luoi2 = luoi.assign(thoi_gian_s=[9.99, 8.88], bo_nho_byte=[99999, None])
    chi_phi2 = chi_phi.assign(thoi_gian_s=[7.77], thoi_gian_moi_vong_s=[0.1554])
    kq2 = mod.bang_ket_qua(ch, luoi2, chi_phi2)

    assert list(kq1.columns) == mod.COT_BAT_BUOC
    assert len(kq1) == 3
    assert "Vu Van Thang" in kq1.loc[0, "ghi_chu"]
    assert "ket_thuc=hoi_tu" in kq1.loc[0, "ghi_chu"]
    assert "Tran Ngoc Thong" in kq1.loc[1, "ghi_chu"]
    assert "ket_thuc=cham_tran" in kq1.loc[1, "ghi_chu"]
    assert "che_do=chi_dem," in kq1.loc[2, "ghi_chu"]
    assert "ket_thuc=" not in kq1.loc[2, "ghi_chu"]
    cot_xac_dinh = [c for c in mod.COT_BAT_BUOC if c not in ("thoi_gian_s", "bo_nho_byte")]
    pd.testing.assert_frame_equal(kq1[cot_xac_dinh], kq2[cot_xac_dinh])
