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


def _tieu_de_cau_hinh_chi_phi(ma: str) -> str:
    """Doi chuoi ma 'td=100|tq=0|th=0.99|lt=0' thanh mo ta tieng Viet de doc."""
    kv = dict(p.split("=", 1) for p in ma.split("|") if "=" in p)
    try:
        r = float(kv.get("td", "100"))
        th = float(kv.get("th", "0"))
        tq = float(kv.get("tq", "0"))
        lt = float(kv.get("lt", "0"))
    except ValueError:
        return ma
    phu = [f"r = {r:g}"]
    if tq > 0:
        phu.append(f"ρ = {tq:g}".replace(".", ","))
    if lt > 0:
        phu.append(f"lệch tâm {lt:g}".replace(".", ","))
    chuoi_phu = ", ".join(phu)
    if th > 0:
        pt = f"{th * 100:g}".replace(".", ",")
        return f"Dữ liệu thưa {pt}% ({chuoi_phu})"
    return f"Dữ liệu dày ({chuoi_phu})"


def _nhan_moc_thoi_gian_log(gia_tri: float, _vi_tri: int) -> str:
    """Dinh dang moc 1, 2, 5 tren truc log giay/vong de de doc con so trung gian."""
    if not np.isfinite(gia_tri) or gia_tri <= 0:
        return ""
    mu = int(np.floor(np.log10(gia_tri) + 1e-9))
    he_so = gia_tri / (10.0 ** mu)
    for chuan in (1.0, 2.0, 5.0):
        if abs(he_so - chuan) < 0.08 * chuan:
            if chuan == 1.0:
                return rf"$10^{{{mu}}}$"
            return rf"${int(chuan)}\cdot10^{{{mu}}}$"
    return ""


def hinh_chi_phi(ch: dict, cp: pd.DataFrame, ra: Path) -> Path:
    """h4_chi_phi_log_log.png: thoi gian moi vong theo n tren thang log hai chieu."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

    cac_ma = list(dict.fromkeys(cp["ma_cau_hinh"]))
    cac_mh = [mh for mh in ch["bai_toan"]["mo_hinh"] if mh in set(cp["mo_hinh"])]
    cac_tt = [tt for tt in ch["bai_toan"]["trang_thai"] if tt in set(cp["trang_thai"])]
    ds_ten = [t for t in ch["thuat_toan"]["danh_sach"] if t in set(cp["thuat_toan"])]
    ten_mh = {"tuyen_tinh": "Tuyến tính", "logistic": "Logistic"}
    nhan_tt = {"tho": "thô", "zscore": "z-score", "co_gian": "chỉ co giãn"}
    co_cot_mr = "la_mo_rong" in cp.columns and bool(cp["la_mo_rong"].any())

    fig, axes = plt.subplots(
        len(cac_mh),
        len(cac_ma),
        squeeze=False,
        sharey="row",
        figsize=(5.3 * len(cac_ma), 3.7 * len(cac_mh) + 0.9),
    )
    for i, mh in enumerate(cac_mh):
        for j, ma in enumerate(cac_ma):
            ax = axes[i, j]
            con = cp[(cp["mo_hinh"] == mh) & (cp["ma_cau_hinh"] == ma)]
            for ten in ds_ten:
                for tt in cac_tt:
                    g = con[(con["thuat_toan"] == ten) & (con["trang_thai"] == tt)].sort_values("n")
                    if g.empty:
                        continue
                    ax.loglog(
                        g["n"].to_numpy(dtype=float),
                        g["thoi_gian_moi_vong_s"].to_numpy(dtype=float),
                        linestyle=NET.get(tt, "-"),
                        color=MAU.get(ten),
                        marker="o",
                        ms=4,
                        lw=1.3,
                    )
            if not con.empty:
                ns = np.sort(con["n"].unique().astype(float))
                y0 = float(con[con["n"] == ns[0]]["thoi_gian_moi_vong_s"].median())
                if np.isfinite(y0) and y0 > 0 and ns.size >= 2:
                    ax.loglog(ns, y0 * (ns / ns[0]), color="0.45", ls="-.", lw=0.9)
                if co_cot_mr and bool(con["la_mo_rong"].any()) and bool((~con["la_mo_rong"]).any()):
                    n_goc_max = float(con[~con["la_mo_rong"]]["n"].max())
                    n_mr_min = float(con[con["la_mo_rong"]]["n"].min())
                    if n_mr_min > n_goc_max:
                        ax.axvline(np.sqrt(n_goc_max * n_mr_min), color="0.55", ls="--", lw=0.8)
                ax.set_xticks(ns)
                ax.set_xticklabels(
                    [f"{int(n) // 1000}k" if n >= 10000 and int(n) % 1000 == 0 else f"{int(n)}" for n in ns]
                )
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=20))
            ax.yaxis.set_major_formatter(FuncFormatter(_nhan_moc_thoi_gian_log))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="y", which="major", labelleft=True, labelsize=8.5)
            ax.set_title(f"{ten_mh.get(mh, mh)} · {_tieu_de_cau_hinh_chi_phi(ma)}", fontsize=10)
            ax.set_xlabel("Số mẫu n (trục log)")
            if j == 0:
                ax.set_ylabel("Thời gian mỗi vòng (giây/vòng, trục log)")
            ax.grid(True, which="major", alpha=0.28)

    chu_giai = [Line2D([], [], color=MAU.get(t), marker="o", lw=1.3, label=t) for t in ds_ten]
    chu_giai += [
        Line2D([], [], color="k", ls=NET.get(tt, "-"), lw=1.3, label=nhan_tt.get(tt, tt))
        for tt in cac_tt
    ]
    chu_giai.append(Line2D([], [], color="0.45", ls="-.", lw=0.9, label="tham chiếu O(n) (độ dốc 1)"))
    if co_cot_mr:
        chu_giai.append(
            Line2D([], [], color="0.55", ls="--", lw=0.8, label="ranh giới cỡ mở rộng (ngoài hồi quy)")
        )
    fig.suptitle("Chi phí thời gian mỗi vòng lặp theo kích cỡ mẫu n trên thang log-log", fontsize=11)
    fig.legend(handles=chu_giai, loc="lower center", ncol=min(len(chu_giai), 5), fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    duong = ra / "h4_chi_phi_log_log.png"
    fig.savefig(duong, dpi=ch["dau_ra"]["dpi"])
    plt.close(fig)
    return duong


def hinh_hoi_tu(ch: dict, lich_su: dict, ra: Path) -> Path:
    """h5_duong_hoi_tu.png: do hut tuong doi theo vong lap (hat giong 0) o mot cau hinh kho.
    lich_su: dict khoa (ma_cau_hinh, mo_hinh, trang_thai, thuat_toan) -> list do hut."""
    # Chọn mức tương quan cao nhất trong lưới. Bản thử nhanh chỉ quét thang đo và độ thưa.
    ho = ch["du_lieu"]["ho_du_lieu"]
    goc = cau_hinh_goc(ch)
    kho = goc.thay("tuong_quan", max(ho["tuong_quan"])) if ho.get("tuong_quan") else goc
    ma = kho.ma
    if not any(k[0] == ma for k in lich_su):
        raise ValueError(f"Thiếu lịch sử hội tụ cho {ma}")
    mo_hinh = ch["bai_toan"]["mo_hinh"]
    trang_thai = ch["bai_toan"]["trang_thai"]
    nguong = ch["thuat_toan"]["dung"]["nguong_hut_tuong_doi"]
    fig, axes = plt.subplots(len(mo_hinh), len(trang_thai), squeeze=False, sharey=True,
                             figsize=(4.3 * len(trang_thai), 3.2 * len(mo_hinh) + 0.9))
    nhan = {"tho": "Thô", "zscore": "Z-score", "co_gian": "Chỉ co giãn"}
    ten_mh = {"tuyen_tinh": "Tuyến tính", "logistic": "Logistic"}
    for i, mh in enumerate(mo_hinh):
        for j, tt in enumerate(trang_thai):
            ax = axes[i, j]
            for ten in ch["thuat_toan"]["danh_sach"]:
                hut = np.asarray(lich_su[ma, mh, tt, ten], dtype=float)
                # Giá trị bằng 0 hoặc âm do làm tròn không biểu diễn được trên trục log.
                ax.semilogy(np.arange(hut.size), np.maximum(hut, np.finfo(float).eps),
                            color=MAU.get(ten), label=ten, alpha=0.9)
            ax.axhline(nguong, ls="--", color="0.35", lw=1, label=f"Ngưỡng {nguong:g}")
            ax.set_title(f"{ten_mh[mh]} · {nhan[tt]}")
            ax.set_xlabel("Vòng lặp k")
            if j == 0:
                ax.set_ylabel("Độ hụt tương đối (log)")
            ax.grid(alpha=0.2)
    fig.suptitle(f"Hội tụ trên cấu hình {ma} · hạt đánh giá 0", fontsize=11)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.99))
    duong = ra / "h5_duong_hoi_tu.png"
    fig.savefig(duong, dpi=ch["dau_ra"]["dpi"])
    plt.close(fig)
    return duong
