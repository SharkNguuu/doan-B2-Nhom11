"""Ba thi nghiem: luoi chinh, do chi phi theo n, kiem tra do phu cua khoang tin cay.

PHU TRACH: chuan_bi, chay_luoi_chinh -> KHUNG CHUNG (da cai; ai sua thi bao ca nhom)
           tinh_khoang_tin_cay, kiem_tra_do_phu -> Thien · chay_chi_phi -> Thang
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .bai_toan import BaiToan, PhepChuanHoa, nghiem_doi_chung, tao_bai_toan
from .cau_hinh import CauHinhDuLieu, cau_hinh_goc, liet_ke_cau_hinh, sinh_rng
from .do_dac import chay_mot_lan, do_bo_nho_dinh, do_buoc_hoc_adam
from .sinh_du_lieu import do_dac_tinh, sinh_du_lieu
from .thong_ke import do_doc_log_log, khoang_tin_cay_log_ti_so

log = logging.getLogger("b2")


@dataclass
class BaiToanDaChuanBi:
    bt: BaiToan
    theta0: np.ndarray
    f_sao: float
    L: float
    mu: float
    kappa: float
    grad_inf_theta_sao: float


def chuan_bi(ch: dict, c: CauHinhDuLieu, nhan_hat_giong: tuple, mo_hinh: str,
             n: int | None = None) -> tuple[dict[str, BaiToanDaChuanBi], dict]:
    """Sinh du lieu, tinh nghiem doi chung, dung bai toan o moi trang thai.

    Diem khoi tao sinh MOT lan tren he zscore roi doi ve he goc, nen o moi trang thai
    theta_0 ung voi cung mot mo hinh.
    """
    dl_ch, bt_ch = ch["du_lieu"], ch["bai_toan"]
    n = n or dl_ch["n"]
    goc = ch["hat_giong_goc"]
    du_lieu = sinh_du_lieu(c, n, dl_ch["d"], sinh_rng(goc, "du_lieu", c.ma, n, *nhan_hat_giong),
                           dl_ch["do_lech_nhieu"], dl_ch["luu_thua_dang_csr"])
    X = du_lieu.X
    y = du_lieu.y_tuyen_tinh if mo_hinh == "tuyen_tinh" else du_lieu.y_logistic
    lam = bt_ch["lambda_l2"]
    dc = bt_ch["doi_chung"]
    theta_sao_goc = nghiem_doi_chung(
        X, y, mo_hinh, lam, dc["logistic_gtol"], dc["logistic_maxiter"],
        grad_inf_min=dc["logistic_grad_inf_min"],
    )
    bt_goc = BaiToan(X, y, mo_hinh, lam, trong_so_phat=np.ones(X.shape[1]))
    _, grad_sao_goc = bt_goc.f_va_grad(theta_sao_goc)
    grad_inf_theta_sao = float(np.linalg.norm(grad_sao_goc, ord=np.inf))
    rng0 = sinh_rng(goc, "khoi_tao", c.ma, n, mo_hinh, *nhan_hat_giong)
    u = rng0.normal(0.0, ch["thuat_toan"]["khoi_tao"]["do_lech_chuan"], X.shape[1] + 1)
    theta0_goc = PhepChuanHoa(X, "zscore").ve_goc(u)

    ket_qua = {}
    for tt in bt_ch["trang_thai"]:
        bt, phep = tao_bai_toan(X, y, mo_hinh, lam, tt)
        theta_sao = phep.sang_trang_thai(theta_sao_goc)
        ev = np.linalg.eigvalsh(bt.hessian(theta_sao))
        ket_qua[tt] = BaiToanDaChuanBi(
            bt=bt,
            theta0=phep.sang_trang_thai(theta0_goc),
            f_sao=bt.f(theta_sao),
            L=bt.hang_so_lipschitz(),
            mu=float(ev[0]),
            kappa=float(ev[-1] / ev[0]),
            grad_inf_theta_sao=grad_inf_theta_sao,
        )
    return ket_qua, do_dac_tinh(X)


def _tham_so(ch: dict, ten: str, p: BaiToanDaChuanBi, buoc_hoc: float | None) -> dict:
    tt = ch["thuat_toan"]
    if ten == "adam":
        return {k: tt["adam"][k] for k in ("beta1", "beta2", "epsilon")} | {"buoc_hoc": buoc_hoc}
    if ten == "lbfgs":
        return {"so_cap_lich_su": tt["lbfgs"]["so_cap_lich_su"]}
    return {"L": p.L, "mu": p.mu}


def chay_luoi_chinh(ch: dict) -> tuple[pd.DataFrame, dict]:
    """Luoi chinh: cau hinh x mo hinh x trang thai x thuat toan x hat giong."""
    dung = ch["thuat_toan"]["dung"]
    nguong, tran, am = dung["nguong_hut_tuong_doi"], dung["tran_vong_lap"], dung["nguong_am_cho_phep"]
    ds_tt = ch["thuat_toan"]["danh_sach"]
    adam_ch = ch["thuat_toan"]["adam"]
    dong, lich_su = [], {}
    cac_cau_hinh = liet_ke_cau_hinh(ch)
    for ci, c in enumerate(cac_cau_hinh):
        log.info("cau hinh %d/%d: %s", ci + 1, len(cac_cau_hinh), c.ma)
        for mo_hinh in ch["bai_toan"]["mo_hinh"]:
            buoc_adam = {}
            if "adam" in ds_tt:   # do buoc hoc tren hat giong rieng
                pb, _ = chuan_bi(ch, c, ("do_buoc", adam_ch["hat_giong_do_buoc"]), mo_hinh)
                for tt, p in pb.items():
                    buoc_adam[tt] = do_buoc_hoc_adam(p.bt, p.theta0, p.f_sao,
                                                     adam_ch["luoi_buoc_hoc"], nguong, tran, am,
                                                     _tham_so(ch, "adam", p, None))
                log.info("  %s: buoc hoc Adam chon duoc %s", mo_hinh, buoc_adam)
            for i in range(ch["do_dac"]["so_hat_giong"]):
                pb, dac_tinh = chuan_bi(ch, c, ("danh_gia", i), mo_hinh)
                for tt, p in pb.items():
                    for ten in ds_tt:
                        ts = _tham_so(ch, ten, p, buoc_adam.get(tt))
                        kq = chay_mot_lan(ten, p.bt, p.theta0, p.f_sao, nguong, tran, am, ts,
                                          luu_lich_su=(i == 0))
                        bo_nho = None
                        if ch["do_dac"]["do_bo_nho"] and i == 0:
                            bo_nho = do_bo_nho_dinh(ten, p.bt, p.theta0,
                                                    ch["do_dac"]["so_vong_do_bo_nho"], ts)
                        if i == 0:
                            lich_su[(c.ma, mo_hinh, tt, ten)] = kq.lich_su
                        dong.append({**c.__dict__, "ma_cau_hinh": c.ma, **dac_tinh,
                                     "mo_hinh": mo_hinh, "trang_thai": tt, "thuat_toan": ten,
                                     "hat_giong": i, "n": p.bt.n, "nnz": p.bt.nnz,
                                     "kappa": p.kappa, "L": p.L, "mu": p.mu,
                                     "grad_inf_theta_sao": p.grad_inf_theta_sao,
                                     "buoc_hoc": ts.get("buoc_hoc"),
                                     "so_vong": kq.so_vong, "so_lan_grad": kq.so_lan_grad,
                                     "so_lan_f": kq.so_lan_f, "thoi_gian_s": kq.thoi_gian_s,
                                     "bo_nho_byte": bo_nho, "hut_cuoi": kq.hut_cuoi,
                                     "hoi_tu": kq.hoi_tu})
            log.info("  %s: xong %d hat giong", mo_hinh, ch["do_dac"]["so_hat_giong"])
    return pd.DataFrame(dong), lich_su


def tinh_khoang_tin_cay(ch: dict, df: pd.DataFrame, tu: str = "tho",
                        mau: str = "zscore") -> pd.DataFrame:
    """Ti so tu / mau cua so vong VA cua thoi gian, ghep cap theo hat giong.

    (Giu nguyen cac cot cu.) Cot them:
      cap: "tu/mau"
      ti_so_vong_can_duoi, ti_so_thoi_gian_can_duoi: trung binh nhan cua ti so tren cac cap
        co mau hoi tu (tu co the cham tran -> day la CAN DUOI cua ti so that)
      la_can_duoi: True neu co lan tu cham tran trong cac cap do
    """
    muc_tin = ch["do_dac"]["khoang_tin_cay"]["muc"]
    goc = cau_hinh_goc(ch)
    dong = []
    for ho, cac_muc in ch["du_lieu"]["ho_du_lieu"].items():
        for muc in cac_muc:
            con = df[df["ma_cau_hinh"] == goc.thay(ho, muc).ma]
            for mo_hinh in ch["bai_toan"]["mo_hinh"]:
                for ten in ch["thuat_toan"]["danh_sach"]:
                    nhom = con[(con["mo_hinh"] == mo_hinh) & (con["thuat_toan"] == ten)]
                    a = nhom[nhom["trang_thai"] == tu].set_index("hat_giong")
                    b = nhom[nhom["trang_thai"] == mau].set_index("hat_giong")
                    chung = a.index.intersection(b.index).sort_values()   # ghep cap theo hat giong
                    a, b = a.loc[chung], b.loc[chung]
                    hoi_a = a["hoi_tu"].to_numpy(dtype=bool)
                    hoi_b = b["hoi_tu"].to_numpy(dtype=bool)
                    dung = hoi_a & hoi_b                                   # loai cap co lan cham tran
                    kv = khoang_tin_cay_log_ti_so(a["so_vong"].to_numpy(float)[dung],
                                                  b["so_vong"].to_numpy(float)[dung], muc_tin)
                    kt = khoang_tin_cay_log_ti_so(a["thoi_gian_s"].to_numpy(float)[dung],
                                                  b["thoi_gian_s"].to_numpy(float)[dung], muc_tin)

                    def can_duoi(cot: str) -> float:
                        if not hoi_b.any():
                            return float("nan")
                        r = a[cot].to_numpy(float)[hoi_b] / b[cot].to_numpy(float)[hoi_b]
                        return float(np.exp(np.mean(np.log(r))))

                    dong.append({"ho": ho, "muc": muc, "mo_hinh": mo_hinh, "thuat_toan": ten,
                                 "cap": f"{tu}/{mau}",
                                 "so_cap_dung": int(dung.sum()),
                                 "so_cap_cham_tran": int((~dung).sum()),
                                 "ti_so_vong": kv["ti_so"],
                                 "ti_so_vong_duoi": kv["ti_so_duoi"],
                                 "ti_so_vong_tren": kv["ti_so_tren"],
                                 "ti_so_thoi_gian": kt["ti_so"],
                                 "ti_so_thoi_gian_duoi": kt["ti_so_duoi"],
                                 "ti_so_thoi_gian_tren": kt["ti_so_tren"],
                                 "ti_so_vong_can_duoi": can_duoi("so_vong"),
                                 "ti_so_thoi_gian_can_duoi": can_duoi("thoi_gian_s"),
                                 "la_can_duoi": bool((~hoi_a[hoi_b]).any())})
    return pd.DataFrame(dong)


def chay_chi_phi(ch: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Do thoi gian moi vong theo n (ch["do_dac"]["chi_phi"]), va do doc log-log.

    Neu bat do_bo_nho, do rieng tren cac co n goc va ghi bo_nho.csv vao thu muc
    dau ra. Moi dong gom so byte tai mot co n va ket qua hoi quy cua ca nhom.

    Tra ve (bang_chi_phi, bang_do_doc).
      bang_chi_phi: moi dong mot (cau hinh, mo hinh, trang thai, thuat toan, n), co cot
        ma_cau_hinh, mo_hinh, trang_thai, thuat_toan, n, nnz, so_vong, so_lan_grad,
        thoi_gian_s, thoi_gian_moi_vong_s, thoi_gian_moi_grad_s, la_mo_rong
      bang_do_doc: moi dong mot (ma_cau_hinh, mo_hinh, trang_thai, thuat_toan) kem do_doc
        (theo vong) va do_doc_moi_grad (theo lan tinh gradient), chi tinh tren kich_co_n goc
        (la_mo_rong == False).
    Goi y: chay so vong co dinh voi BoDung che do chi dem (f_sao=None); lap vai lan, lay
    trung vi; do ca cau hinh goc va cau hinh thua nhat (thi nghiem nghich).
    """
    cp_ch = ch["do_dac"]["chi_phi"]
    kich_co_n = [int(n) for n in cp_ch["kich_co_n"]]
    so_vong_cd = int(cp_ch["so_vong_co_dinh"])
    so_lan_lap = int(cp_ch["so_lan_lap"])
    so_lan_lap_lbfgs = int(cp_ch.get("so_lan_lap_lbfgs", so_lan_lap))
    ds_tt = ch["thuat_toan"]["danh_sach"]
    lr_adam = float(ch["thuat_toan"]["adam"]["luoi_buoc_hoc"][0]) if "adam" in ds_tt else None

    goc = cau_hinh_goc(ch)
    cac_cau_hinh = [goc]
    thua_nhat = None
    cac_do_thua = ch["du_lieu"]["ho_du_lieu"].get("do_thua", [])
    if cac_do_thua:
        thua_nhat = goc.thay("do_thua", max(cac_do_thua))
        if thua_nhat not in cac_cau_hinh:
            cac_cau_hinh.append(thua_nhat)

    dong_cp = []
    dong_bo_nho = []

    def _do_nhom(cac_c: list[CauHinhDuLieu], ds_n: list[int], sv_cd: int,
                 lap_thuong: int, lap_lbfgs: int, la_mo_rong: bool) -> None:
        for c in cac_c:
            for mo_hinh in ch["bai_toan"]["mo_hinh"]:
                for n in ds_n:
                    pb, _ = chuan_bi(ch, c, ("chi_phi", 0), mo_hinh, n=n)
                    for tt, p in pb.items():
                        for ten in ds_tt:
                            ts = _tham_so(ch, ten, p, lr_adam if ten == "adam" else None)
                            lan_lap = lap_lbfgs if ten == "lbfgs" else lap_thuong
                            cac_kq = [
                                chay_mot_lan(ten, p.bt, p.theta0, None, 0.0, sv_cd, 0.0, ts)
                                for _ in range(lan_lap)
                            ]
                            sv = int(cac_kq[0].so_vong)
                            sl_grad = int(cac_kq[0].so_lan_grad)
                            tg = float(np.median([k.thoi_gian_s for k in cac_kq]))
                            tg_moi_vong = tg / sv if sv > 0 else float("nan")
                            tg_moi_grad = tg / sl_grad if sl_grad > 0 else float("nan")
                            khoa = {
                                "ma_cau_hinh": c.ma,
                                "mo_hinh": mo_hinh,
                                "trang_thai": tt,
                                "thuat_toan": ten,
                                "n": n,
                            }
                            dong_cp.append({
                                **khoa,
                                "nnz": p.bt.nnz,
                                "so_vong": sv,
                                "so_lan_grad": sl_grad,
                                "thoi_gian_s": tg,
                                "thoi_gian_moi_vong_s": tg_moi_vong,
                                "thoi_gian_moi_grad_s": tg_moi_grad,
                                "la_mo_rong": la_mo_rong,
                            })
                            # Chay rieng sau khi do thoi gian, tren cung bai toan va diem dau.
                            if not la_mo_rong and ch["do_dac"]["do_bo_nho"]:
                                dinh = do_bo_nho_dinh(
                                    ten, p.bt, p.theta0, ch["do_dac"]["so_vong_do_bo_nho"], ts
                                )
                                dong_bo_nho.append({**khoa, "bo_nho_byte": dinh})

    _do_nhom(cac_cau_hinh, kich_co_n, so_vong_cd, so_lan_lap, so_lan_lap_lbfgs, la_mo_rong=False)

    mo_rong = cp_ch.get("mo_rong_thua")
    if mo_rong and thua_nhat is not None:
        ds_n_mr = [int(n) for n in mo_rong.get("kich_co_n", [])]
        if ds_n_mr:
            sv_mr = int(mo_rong["so_vong_co_dinh"])
            lap_mr = int(mo_rong["so_lan_lap"])
            lap_lbfgs_mr = int(mo_rong.get("so_lan_lap_lbfgs", lap_mr))
            _do_nhom([thua_nhat], ds_n_mr, sv_mr, lap_mr, lap_lbfgs_mr, la_mo_rong=True)

    bang_chi_phi = pd.DataFrame(dong_cp)
    bang_goc = bang_chi_phi[~bang_chi_phi["la_mo_rong"]]
    dong_dd = []
    khoa_nhom = ["ma_cau_hinh", "mo_hinh", "trang_thai", "thuat_toan"]
    for (ma, mh, tt, ten), g in bang_goc.groupby(khoa_nhom, sort=False):
        g_sx = g.sort_values("n")
        n_arr = g_sx["n"].to_numpy(dtype=float)
        hq = do_doc_log_log(
            n_arr,
            g_sx["thoi_gian_moi_vong_s"].to_numpy(dtype=float),
        )
        hq_grad = do_doc_log_log(
            n_arr,
            g_sx["thoi_gian_moi_grad_s"].to_numpy(dtype=float),
        )
        dong_dd.append({
            "ma_cau_hinh": ma,
            "mo_hinh": mh,
            "trang_thai": tt,
            "thuat_toan": ten,
            **hq,
            "do_doc_moi_grad": hq_grad["do_doc"],
            "sai_so_chuan_moi_grad": hq_grad["sai_so_chuan"],
            "r2_moi_grad": hq_grad["r2"],
        })
    bang_do_doc = pd.DataFrame(dong_dd)

    if dong_bo_nho:
        bang_bo_nho = pd.DataFrame(dong_bo_nho)
        cac_nhom = []
        for _, nhom in bang_bo_nho.groupby(khoa_nhom, sort=False):
            nhom = nhom.sort_values("n")
            hq_bo_nho = do_doc_log_log(nhom["n"].to_numpy(), nhom["bo_nho_byte"].to_numpy())
            cac_nhom.append(nhom.assign(**hq_bo_nho))
        ra = Path(__file__).resolve().parents[2] / ch["dau_ra"]["thu_muc"]
        ra.mkdir(parents=True, exist_ok=True)
        pd.concat(cac_nhom, ignore_index=True).to_csv(ra / "bo_nho.csv", index=False)

    return bang_chi_phi, bang_do_doc


def _vong_tho_zscore(ch: dict, c: CauHinhDuLieu, mo_hinh: str, ten: str,
                     nhan: tuple) -> tuple[int, int] | None:
    """Chay thuat toan o hai trang thai tren MOT hat giong; tra ve (vong_tho, vong_zscore).
    Tra ve None neu mot trong hai lan cham tran (cap bi loai)."""
    if ten == "adam":
        raise ValueError("kiem_tra_do_phu chua ho tro adam (can buoc hoc da chon)")
    dung = ch["thuat_toan"]["dung"]
    pb, _ = chuan_bi(ch, c, nhan, mo_hinh)
    vong = {}
    for tt in ("tho", "zscore"):
        p = pb[tt]
        kq = chay_mot_lan(ten, p.bt, p.theta0, p.f_sao, dung["nguong_hut_tuong_doi"],
                          dung["tran_vong_lap"], dung["nguong_am_cho_phep"],
                          _tham_so(ch, ten, p, None))
        if not kq.hoi_tu:
            return None
        vong[tt] = kq.so_vong
    return vong["tho"], vong["zscore"]


def kiem_tra_do_phu(ch: dict) -> pd.DataFrame:
    """Dung lai khoang tin cay nhieu lan (ch["do_dac"]["do_phu"]) va dem ti le khoang chua
    gia tri tham chieu (trung binh tren nhieu hat giong RIENG).

    Tra ve bang co cot: lan, k, duoi_log, tren_log, chua_tham_chieu.
    """
    dp = ch["do_dac"]["do_phu"]
    muc_tin = ch["do_dac"]["khoang_tin_cay"]["muc"]
    c = cau_hinh_goc(ch).thay(dp["ho"], dp["muc"])
    mo_hinh, ten = dp["mo_hinh"], dp["thuat_toan"]

    # Gia tri tham chieu: trung binh log ti so tren nhieu hat giong rieng (nhan "tham_chieu").
    cap = [_vong_tho_zscore(ch, c, mo_hinh, ten, ("tham_chieu", j))
           for j in range(dp["so_hat_giong_tham_chieu"])]
    cap = [x for x in cap if x is not None]
    tham_chieu = float(np.mean([np.log(a / b) for a, b in cap]))
    log.info("do phu: tham chieu = %.4f (tu %d hat giong)", tham_chieu, len(cap))

    dong = []
    for lan in range(dp["so_lan_mo_phong"]):
        # Moi lan dung lai: so_hat_giong hat giong moi (nhan "mo_phong"), khong dung lai tham chieu.
        cap = [_vong_tho_zscore(ch, c, mo_hinh, ten, ("mo_phong", lan, i))
               for i in range(ch["do_dac"]["so_hat_giong"])]
        cap = [x for x in cap if x is not None]
        ktc = khoang_tin_cay_log_ti_so(np.array([a for a, _ in cap], dtype=float),
                                       np.array([b for _, b in cap], dtype=float), muc_tin)
        dong.append({"lan": lan, "k": ktc["k"], "duoi_log": ktc["duoi_log"],
                     "tren_log": ktc["tren_log"],
                     "chua_tham_chieu": bool(ktc["duoi_log"] <= tham_chieu <= ktc["tren_log"])})
    return pd.DataFrame(dong)
