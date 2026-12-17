"""Kham pha phan cua Thong: kappa va so vong GD tren moi cau hinh du lieu.

Chi chay GD (mot hat giong), khong thay the luoi chinh cua run_all. Dung de doi chieu
voi du doan D2.1-D2.4 trong report/du_doan.md va lam so lieu nhap cho muc 1, 3.

    python scripts/kham_pha_kappa.py --config config.yaml

Dau ra (thu muc dau_ra.thu_muc_kham_pha hoac results_kham_pha/):
    kappa_gd.csv          mot dong / (cau hinh, mo hinh, trang thai)
    do_doc_log_log.csv    do doc log(so vong) theo log(kappa), chi cac lan hoi tu
                          (bo cac lan cham tran => do doc la uoc luong tren mien kappa vua)
    dac_tinh_do_duoc.csv  dac tinh danh nghia va do lai tren mau that (muc 1)
    sai_so_doi_chung.csv  ||grad||_inf tai nghiem doi chung, he goc (muc 1, 3)
"""

from __future__ import annotations

import os

for _bien in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_bien, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC / "src"))

from b2.cau_hinh import CAC_DAC_TINH, cau_hinh_goc, doc_cau_hinh, liet_ke_cau_hinh, thuoc_ho  # noqa: E402
from b2.do_dac import chay_mot_lan  # noqa: E402
from b2.thi_nghiem import chuan_bi  # noqa: E402


def chay(ch: dict) -> pd.DataFrame:
    dung = ch["thuat_toan"]["dung"]
    nguong, tran, am = dung["nguong_hut_tuong_doi"], dung["tran_vong_lap"], dung["nguong_am_cho_phep"]
    goc = cau_hinh_goc(ch)
    dong = []
    cac_cau_hinh = liet_ke_cau_hinh(ch)
    for ci, c in enumerate(cac_cau_hinh):
        ho = [h for h in ch["du_lieu"]["ho_du_lieu"] if thuoc_ho(c, goc, h)]
        for mo_hinh in ch["bai_toan"]["mo_hinh"]:
            t0 = time.perf_counter()
            pb, dac_tinh = chuan_bi(ch, c, ("kham_pha", 0), mo_hinh)
            for tt, p in pb.items():
                kq = chay_mot_lan("gd", p.bt, p.theta0, p.f_sao, nguong, tran, am,
                                  {"L": p.L, "mu": p.mu})
                dong.append({"ma_cau_hinh": c.ma, "ho": ",".join(ho), **c.__dict__, **dac_tinh,
                             "mo_hinh": mo_hinh, "trang_thai": tt, "kappa": p.kappa,
                             "grad_inf_theta_sao": p.grad_inf_theta_sao,
                             "L_tren_mu": p.L / p.mu, "so_vong_gd": kq.so_vong,
                             "hoi_tu": kq.hoi_tu, "hut_cuoi": kq.hut_cuoi,
                             "du_bao_kappa_ln": p.kappa * np.log(1.0 / nguong)})
            print(f"[{ci + 1}/{len(cac_cau_hinh)}] {c.ma} {mo_hinh}: "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)
    return pd.DataFrame(dong)


def do_doc(df: pd.DataFrame) -> pd.DataFrame:
    """Hoi quy log10(so vong) theo log10(kappa) tren cac lan GD hoi tu, theo mo hinh."""
    ra = []
    for mo_hinh, g in df[df["hoi_tu"] & (df["so_vong_gd"] > 0)].groupby("mo_hinh"):
        x, y = np.log10(g["kappa"].to_numpy()), np.log10(g["so_vong_gd"].to_numpy())
        if len(g) >= 3 and np.ptp(x) > 0:
            he_so = np.polyfit(x, y, 1)
            ra.append({"mo_hinh": mo_hinh, "so_diem": len(g), "do_doc": he_so[0],
                       "chan": he_so[1]})
    return pd.DataFrame(ra)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    ch = doc_cau_hinh(GOC / args.config)
    ra = GOC / ch["dau_ra"].get("thu_muc_kham_pha", "results_kham_pha")
    ra.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    df = chay(ch)
    df.to_csv(ra / "kappa_gd.csv", index=False)
    dd = do_doc(df)
    dd.to_csv(ra / "do_doc_log_log.csv", index=False)
    cot_dac_tinh = ["ma_cau_hinh", "ho", *CAC_DAC_TINH,
                    "ti_le_thang_do_do", "tuong_quan_do", "do_thua_do", "lech_tam_do", "so_cot_hang"]
    dac_tinh = df[cot_dac_tinh].drop_duplicates("ma_cau_hinh")
    dac_tinh.to_csv(ra / "dac_tinh_do_duoc.csv", index=False)
    doi_chung = df.pivot_table(index="ma_cau_hinh", columns="mo_hinh",
                               values="grad_inf_theta_sao", aggfunc="first", sort=False)
    doi_chung.to_csv(ra / "sai_so_doi_chung.csv")

    with pd.option_context("display.width", 200, "display.max_rows", 200,
                           "display.float_format", "{:.3g}".format):
        print(df.pivot_table(index=["ho", "ma_cau_hinh", "mo_hinh"], columns="trang_thai",
                             values=["kappa", "so_vong_gd"], sort=False))
        print(dd)
        print(dac_tinh.drop(columns="ho").to_string(index=False))
        print("grad_inf tai theta* (he goc):")
        print(doi_chung)
    print(f"Xong sau {time.perf_counter() - t0:.0f}s -> {ra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
