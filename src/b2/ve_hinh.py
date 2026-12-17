"""Ve hinh vao results/. Moi hinh doc so lieu tu cac bang da ghi, khong tinh lai.

Moi hinh: co nhan truc, don vi, chu giai; luu .png voi dpi = ch["dau_ra"]["dpi"];
tra ve duong dan tep. KHONG dung plt.show().

PHU TRACH: h1, h2 -> Thong · h3 (KET QUA CHINH) -> Thien · h4 -> Thang · h5 -> Tuan
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .cau_hinh import cau_hinh_goc  # noqa: E402

MAU = {"gd": "#1f77b4", "nesterov": "#ff7f0e", "adam": "#2ca02c", "lbfgs": "#d62728"}
NET = {"tho": "-", "zscore": "--", "co_gian": ":"}
TEN_HO = {"ti_le_thang_do": "Ti le thang do (sd max/min)", "tuong_quan": "He so tuong quan",
          "do_thua": "Do thua", "lech_tam": "Lech tam (|mu|/sd)"}


def _duong_ho(ch: dict, df: pd.DataFrame, ten_ho: str) -> pd.DataFrame:
    goc = cau_hinh_goc(ch)
    ma = {goc.thay(ten_ho, m).ma: m for m in ch["du_lieu"]["ho_du_lieu"][ten_ho]}
    con = df[df.ma_cau_hinh.isin(ma)].copy()
    con["muc"] = con.ma_cau_hinh.map(ma)
    return con


def hinh_so_vong(ch: dict, df: pd.DataFrame, ra: Path) -> Path:
    """h1_so_vong_theo_dac_tinh.png: so vong (trung vi tren hat giong) theo tung ho dac tinh,
    moi thuat toan mot mau, tho / zscore hai kieu net; danh dau tran vong lap."""
    cac_ho = list(ch["du_lieu"]["ho_du_lieu"])
    mo_hinh = ch["bai_toan"]["mo_hinh"]
    tran = ch["thuat_toan"]["dung"]["tran_vong_lap"]
    fig, ax = plt.subplots(len(mo_hinh), len(cac_ho), squeeze=False, sharey=True,
                           figsize=(4 * len(cac_ho), 3.4 * len(mo_hinh)))
    for i, mh in enumerate(mo_hinh):
        for j, ho in enumerate(cac_ho):
            a = ax[i, j]
            con = _duong_ho(ch, df[df.mo_hinh == mh], ho)
            for (ten, tt), g in con.groupby(["thuat_toan", "trang_thai"]):
                s = g.groupby("muc").so_vong.median()
                x = np.arange(len(s))          # cac muc cach deu: muc 0 khong ve duoc tren log
                a.plot(x, s.values, NET.get(tt, "-"), color=MAU.get(ten), marker="o", ms=3,
                       label=f"{ten} / {tt}")
                a.set_xticks(x, [f"{m:g}" for m in s.index])
            a.axhline(tran, color="grey", lw=0.8, ls=":")
            a.set_yscale("log")
            a.set_xlabel(TEN_HO.get(ho, ho))
            if j == 0:
                a.set_ylabel(f"{mh}\nSo vong lap (trung vi, truc log)")
    ax[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("So vong lap toi nguong hut tuong doi; duong cham xam = tran vong lap "
                 "(diem nam tren duong nay la CHAM TRAN, chua hoi tu)")
    fig.tight_layout()
    duong = ra / "h1_so_vong_theo_dac_tinh.png"
    fig.savefig(duong, dpi=ch["dau_ra"]["dpi"])
    plt.close(fig)
    return duong


def hinh_so_dieu_kien(ch: dict, df: pd.DataFrame, ra: Path) -> Path:
    """h2_so_dieu_kien.png: kappa Hessian truoc va sau chuan hoa theo tung ho dac tinh (truc log)."""
    cac_ho = list(ch["du_lieu"]["ho_du_lieu"])
    mo_hinh = ch["bai_toan"]["mo_hinh"]
    fig, ax = plt.subplots(len(mo_hinh), len(cac_ho), squeeze=False,
                           figsize=(4 * len(cac_ho), 3.2 * len(mo_hinh)))
    mot = df[df.thuat_toan == df.thuat_toan.iloc[0]]    # kappa khong phu thuoc thuat toan
    for i, mh in enumerate(mo_hinh):
        for j, ho in enumerate(cac_ho):
            a = ax[i, j]
            con = _duong_ho(ch, mot[mot.mo_hinh == mh], ho)
            for tt, g in con.groupby("trang_thai"):
                s = g.groupby("muc").kappa.median()
                x = np.arange(len(s))
                a.plot(x, s.values, NET.get(tt, "-"), color="k", marker="o", label=tt)
                a.set_xticks(x, [f"{m:g}" for m in s.index])
            a.set_yscale("log")
            a.set_xlabel(TEN_HO.get(ho, ho))
            if j == 0:
                a.set_ylabel(f"{mh}\nkappa Hessian (khong don vi, truc log)")
    ax[0, 0].legend()
    fig.suptitle("So dieu kien Hessian truoc va sau chuan hoa (trung vi tren hat giong; "
                 "logistic: tai w*)")
    fig.tight_layout()
    duong = ra / "h2_so_dieu_kien.png"
    fig.savefig(duong, dpi=ch["dau_ra"]["dpi"])
    plt.close(fig)
    return duong


def hinh_ket_qua_chinh(ch: dict, ktc: pd.DataFrame, ra: Path) -> Path:
    """h3_ket_qua_chinh_ti_so.png — KET QUA CHINH: ti so tho / zscore (so vong va thoi gian)
    kem khoang tin cay 95%, cho moi thuat toan, moi ho / muc. ktc: bang tu tinh_khoang_tin_cay."""
    from matplotlib.lines import Line2D

    if "cap" in ktc.columns:
        ktc = ktc[ktc["cap"] == "tho/zscore"]
    ho_du_lieu = ch["du_lieu"]["ho_du_lieu"]
    thuat_toan = ch["thuat_toan"]["danh_sach"]
    mo_hinh = ch["bai_toan"]["mo_hinh"]
    chi_so = [("số vòng", "ti_so_vong"), ("thời gian", "ti_so_thoi_gian")]
    mau = [MAU.get(t) for t in thuat_toan]
    net = ["-", "--", ":", "-."]

    fig, truc = plt.subplots(len(chi_so), len(ho_du_lieu), squeeze=False,
                             figsize=(4.2 * len(ho_du_lieu), 3.6 * len(chi_so) + 0.8))
    for h, (nhan, cot) in enumerate(chi_so):
        for c, (ho, cac_muc) in enumerate(ho_du_lieu.items()):
            ax = truc[h][c]
            vi_tri = {float(m): i for i, m in enumerate(cac_muc)}
            ax.axhline(1.0, color="gray", lw=0.8)         # ti so 1: chuan hoa khong doi gi
            for j, ten in enumerate(thuat_toan):
                for k, mh in enumerate(mo_hinh):
                    d = ktc[(ktc["ho"] == ho) & (ktc["thuat_toan"] == ten)
                            & (ktc["mo_hinh"] == mh)]
                    x = d["muc"].astype(float).map(vi_tri).to_numpy(float)
                    y = d[cot].to_numpy(float)
                    duoi = np.clip(y - d[cot + "_duoi"].to_numpy(float), 0, None)
                    tren = np.clip(d[cot + "_tren"].to_numpy(float) - y, 0, None)
                    ax.errorbar(x, y, yerr=[duoi, tren], color=mau[j], ls=net[k % len(net)],
                                marker="o", ms=4, capsize=3, lw=1.2)
                    cd = d[cot + "_can_duoi"].to_numpy(float)
                    la_cd = d["la_can_duoi"].to_numpy(bool)
                    ax.plot(x[la_cd], cd[la_cd], ls="none", marker="^", ms=7,
                            mfc="none", mec=mau[j])      # can duoi: lan cham tran
            ax.set_yscale("log")
            ax.set_xticks(range(len(cac_muc)))
            ax.set_xticklabels([f"{m:g}" for m in cac_muc])
            ax.set_title(TEN_HO.get(ho, ho))
            ax.set_xlabel("mức")
            ax.set_ylabel(f"tỉ số thô / z-score ({nhan})")

    cu_giai = [Line2D([], [], color=mau[j], marker="o", label=ten)
               for j, ten in enumerate(thuat_toan)]
    cu_giai += [Line2D([], [], color="k", ls=net[k % len(net)], label=mh)
                for k, mh in enumerate(mo_hinh)]
    cu_giai.append(Line2D([], [], ls="none", marker="^", mfc="none", mec="k",
                          label="cận dưới (có lần chạm trần)"))
    fig.legend(handles=cu_giai, loc="lower center", ncol=len(cu_giai), fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    duong = ra / "h3_ket_qua_chinh_ti_so.png"
    fig.savefig(duong, dpi=ch["dau_ra"]["dpi"])
    plt.close(fig)
    return duong


def hinh_chi_phi(ch: dict, cp: pd.DataFrame, ra: Path) -> Path:
    """h4_chi_phi_log_log.png: thoi gian moi vong theo n tren thang log hai chieu."""
    cot_n = next((c for c in ("n", "so_chieu", "kich_thuoc", "kích_thước") if c in cp.columns), None)
    cot_chi_phi = next((c for c in (
        "thoi_gian_moi_vong", "thoi_gian_mot_vong", "chi_phi", "thoi_gian"
    ) if c in cp.columns), None)
    if cot_n is None or cot_chi_phi is None:
        raise ValueError("Bang chi phi can co cot kich thuoc va thoi gian moi vong")

    mo_hinh = ch["bai_toan"]["mo_hinh"]
    thuat_toan = ch["thuat_toan"]["danh_sach"]
    mau = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    net = ["-", "--", ":", "-."]

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ve_duong = False
    for i, ten in enumerate(thuat_toan):
        for k, mh in enumerate(mo_hinh):
            d = cp
            if "thuat_toan" in d.columns:
                d = d[d["thuat_toan"] == ten]
            if "mo_hinh" in d.columns:
                d = d[d["mo_hinh"] == mh]
            d = d.dropna(subset=[cot_n, cot_chi_phi]).sort_values(cot_n)
            if d.empty:
                continue
            ax.loglog(d[cot_n].to_numpy(float), d[cot_chi_phi].to_numpy(float),
                      color=mau[i % len(mau)], ls=net[k % len(net)], marker="o", ms=4,
                      lw=1.2, label=f"{ten} / {mh}")
            ve_duong = True

    if not ve_duong:
        d = cp.dropna(subset=[cot_n, cot_chi_phi]).sort_values(cot_n)
        ax.loglog(d[cot_n].to_numpy(float), d[cot_chi_phi].to_numpy(float),
                  color=mau[0], marker="o", ms=4, lw=1.2)

    ax.set_xlabel("Kích thước bài toán n (log)")
    ax.set_ylabel("Thời gian trung bình mỗi vòng (giây, log)")
    ax.set_title("Chi phí tính toán theo kích thước bài toán")
    ax.grid(True, which="both", ls=":", lw=0.7, alpha=0.7)
    if ve_duong:
        ax.legend(fontsize=8)
    fig.tight_layout()
    duong = ra / "h4_chi_phi_log_log.png"
    fig.savefig(duong, dpi=ch["dau_ra"]["dpi"])
    plt.close(fig)
    return duong


def hinh_hoi_tu(ch: dict, lich_su: dict, ra: Path) -> Path:
    """h5_duong_hoi_tu.png: do hut tuong doi theo vong lap (hat giong 0) o mot cau hinh kho.
    lich_su: dict khoa (ma_cau_hinh, mo_hinh, trang_thai, thuat_toan) -> list do hut."""
    mau = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ve_duong = False
    for i, (khoa, gia_tri) in enumerate(lich_su.items()):
        if isinstance(khoa, (tuple, list)):
            ma = khoa[0] if len(khoa) > 0 else ""
            mh = khoa[1] if len(khoa) > 1 else ""
            tt = khoa[3] if len(khoa) > 3 else (khoa[2] if len(khoa) > 2 else "")
            nhan = f"{tt} / {mh} / {ma}".strip(" /")
        else:
            nhan = str(khoa)

        if isinstance(gia_tri, pd.DataFrame):
            cot = next((c for c in ("do_hut_tuong_doi", "do_hut", "loss", "gia_tri")
                        if c in gia_tri.columns), None)
            if cot is None:
                continue
            y = gia_tri[cot].dropna().to_numpy(float)
        else:
            try:
                y = np.asarray(gia_tri, dtype=float)
            except (TypeError, ValueError):
                continue
        y = y[np.isfinite(y)]
        if y.size == 0:
            continue
        ax.plot(np.arange(1, y.size + 1), y, lw=1.2, color=mau[i % len(mau)],
                label=nhan)
        ve_duong = True

    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel("Độ hụt tương đối")
    ax.set_title("Đường hội tụ (hạt giống 0)")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", lw=0.7, alpha=0.7)
    if ve_duong:
        ax.legend(fontsize=8)
    fig.tight_layout()
    duong = ra / "h5_duong_hoi_tu.png"
    fig.savefig(duong, dpi=ch["dau_ra"]["dpi"])
    plt.close(fig)
    return duong
