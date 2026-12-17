from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from b2.bai_toan import BaiToan, nghiem_doi_chung
from b2.cau_hinh import cau_hinh_goc, doc_cau_hinh
from b2.thi_nghiem import chay_luoi_chinh
from b2.ve_hinh import hinh_hoi_tu
from b2.thi_nghiem_nesterov import (
    chay_bo_sung,
    chay_quet_kappa,
    chay_so_sanh_mu_logistic,
    lap_bang_ba_nguon_sai_so,
)


@pytest.mark.parametrize("tep", ["config.yaml", "config_thu_nhanh.yaml"])
def test_hinh_hoi_tu_tu_lich_su_hat_dau(tep, tmp_path):
    ch = doc_cau_hinh(Path(__file__).parents[1] / tep)
    c = cau_hinh_goc(ch)
    if tep == "config.yaml":
        c = c.thay("tuong_quan", 0.99)
    lich_su = {(c.ma, mh, tt, ten): [1., 0.1, 0.]
               for mh in ch["bai_toan"]["mo_hinh"]
               for tt in ch["bai_toan"]["trang_thai"]
               for ten in ch["thuat_toan"]["danh_sach"]}
    tep_hinh = hinh_hoi_tu(ch, lich_su, tmp_path)
    assert tep_hinh == tmp_path / "h5_duong_hoi_tu.png"
    assert tep_hinh.read_bytes().startswith(b"\x89PNG")
    assert all(day[-1] == 0. for day in lich_su.values())


def test_quet_kappa_bao_cao_du_bon_muc_va_so_vong():
    bang, duong = chay_quet_kappa(
        kappas=[1.0, 4.0, 16.0, 64.0], d=6, hat_giong=20262,
        nguong=1e-5, tran=2000)
    assert len(bang) == 4
    assert bang.hoi_tu_nesterov.all()
    assert bang.hoi_tu_gd.all()
    assert (bang.so_lan_grad_gd == bang.so_vong_gd + 1).all()
    assert (bang.so_lan_f_gd == 0).all()
    assert bang.bac_loglog_gd.notna().all()
    assert bang.bac_loglog_nesterov.notna().all()
    assert set(duong.thuat_toan) == {"nesterov", "gd"}


def test_so_sanh_mu_logistic_tai_nghiem_va_khoi_tao():
    rng = np.random.default_rng(314)
    X = rng.normal(size=(80, 4))
    logits = X @ np.array([0.5, -0.3, 0.2, 0.1])
    y = (logits > np.median(logits)).astype(float)
    lam = 0.1
    bt = BaiToan(X, y, "logistic", lam, np.ones(X.shape[1]))
    theta_sao = nghiem_doi_chung(X, y, "logistic", lam)
    theta0 = np.zeros(X.shape[1] + 1)

    bang = chay_so_sanh_mu_logistic(bt, theta0, theta_sao, nguong=1e-5, tran=3000)

    assert list(bang.cach_chon_mu) == ["hessian_tai_nghiem", "hessian_tai_khoi_tao"]
    assert np.isfinite(bang.mu).all() and (bang.mu > 0.0).all()
    assert np.isfinite(bang.L_toan_cuc).all() and (bang.L_toan_cuc >= bang.mu).all()


def test_bang_ba_nguon_sai_so_tach_rieng_va_tinh_tay_duoc():
    class Q:
        mo_hinh, n, d = "bac_hai", 1, 1

        def f(self, x):
            return 0.5 * float(x[0] ** 2)

        def f_va_grad(self, x):
            return self.f(x), np.asarray(x, dtype=float)

    bang = lap_bang_ba_nguon_sai_so(
        Q(), theta_sao=np.array([0.0]), theta_dung=np.array([0.1]), kappa=10.0,
        theta_lstsq=np.array([0.02]), theta_trust_exact=np.array([0.0]),
        theta0=np.array([1.0]), so_vong=7)

    assert list(bang.nguon_sai_so) == ["nghiem_doi_chung", "sai_so_toi_uu", "san_epsilon_may"]
    assert bang.loc[0, "gia_tri"] == 0.0
    assert bang.loc[1, "gia_tri"] == pytest.approx(0.005)
    assert bang.loc[1, "gap_tuong_doi"] == pytest.approx(0.01)
    assert bang.loc[0, "delta_lstsq_trust"] == pytest.approx(0.02)
    assert bang.loc[2, "gia_tri"] == pytest.approx(np.finfo(float).eps * 10.0)


def test_bo_sung_ghep_dung_hat_va_do_hut_cua_luoi(tmp_path):
    ch = doc_cau_hinh(Path(__file__).parents[1] / "config_thu_nhanh.yaml")
    ch["du_lieu"].update(n=100, d=5, ho_du_lieu={"ti_le_thang_do": [100]})
    ch["thuat_toan"]["danh_sach"] = ["gd", "nesterov"]
    ch["thuat_toan"]["dung"]["tran_vong_lap"] = 100
    ch["do_dac"].update(so_hat_giong=2, do_bo_nho=False)
    ch["dau_ra"]["dpi"] = 50
    luoi, _ = chay_luoi_chinh(ch)
    tong = chay_bo_sung(ch, luoi, tmp_path)
    assert list(tong) == ["phuong_an", "bai_toan", "kich_co", "sai_so", "thoi_gian_s",
                          "bo_nho_byte", "ghi_chu"]
    assert len(tong) == 2 * len(ch["do_dac"]["kappa_bac_hai"]) + 2 * 2 * 2
    assert tong.ghi_chu.str.contains("hat_giong=").all()
    for ten in ("nesterov_duong_hoi_tu.png", "nesterov_vong_vs_sqrt_kappa.png",
                "nesterov_duong_hoi_tu.csv", "nesterov_quet_kappa.csv"):
        assert (tmp_path / ten).stat().st_size > 0
    mu = pd.read_csv(tmp_path / "nesterov_anh_huong_mu.csv")
    assert (mu.groupby(["hat_giong", "trang_thai"]).cach_chon_mu.nunique() == 2).all()
    goc = luoi.query("mo_hinh == 'logistic' and thuat_toan == 'nesterov'")
    cap = mu.query("cach_chon_mu == 'hessian_tai_nghiem'").merge(
        goc, on=["hat_giong", "trang_thai"], validate="one_to_one")
    assert len(cap) == len(goc)
    np.testing.assert_array_equal(cap.so_vong_x, cap.so_vong_y)
    sai_so = pd.read_csv(tmp_path / "nesterov_ba_nguon_sai_so.csv")
    khoa = ["hat_giong", "trang_thai", "mo_hinh", "thuat_toan"]
    assert len(sai_so) == 3 * len(luoi)
    assert (sai_so.groupby(khoa).nguon_sai_so.nunique() == 3).all()
    toi_uu = sai_so.query("nguon_sai_so == 'sai_so_toi_uu'").merge(luoi, on=khoa, validate="one_to_one")
    np.testing.assert_allclose(toi_uu.gap_tuong_doi, toi_uu.hut_cuoi)
    assert sai_so.query("mo_hinh == 'tuyen_tinh'").delta_lstsq_trust_tuong_doi.max() < 1e-8
