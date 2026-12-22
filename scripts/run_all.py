"""Diem vao duy nhat: sinh lai toan bo results/ tu config.yaml.

    python scripts/run_all.py --config config.yaml
"""

from __future__ import annotations

import os

# Mot luong BLAS: thu tu cong co dinh => ket qua xac dinh, thoi gian on dinh hon.
# Phai dat TRUOC khi nhap NumPy.
for _bien in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_bien, "1")

import argparse  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC / "src"))

import pandas as pd  # noqa: E402

from b2 import thi_nghiem, thi_nghiem_nesterov, ve_hinh  # noqa: E402
from b2.cau_hinh import doc_cau_hinh  # noqa: E402

COT_BAT_BUOC = ["phuong_an", "bai_toan", "kich_co", "sai_so", "thoi_gian_s", "bo_nho_byte", "ghi_chu"]


def bang_ket_qua(ch: dict, luoi, chi_phi) -> pd.DataFrame:
    """Gop moi lan do vao mot bang co DUNG bay cot bat buoc (de muc 5.3), theo thu tu COT_BAT_BUOC.

    luoi: bang tu chay_luoi_chinh; chi_phi: bang tu chay_chi_phi.
    Goi y noi dung:
      phuong_an = ten thuat toan;  bai_toan = "luoi/<mo_hinh>/<ma_cau_hinh>/<trang_thai>"
      kich_co = n;  sai_so = do hut tuong doi cuoi;  thoi_gian_s;  bo_nho_byte
      ghi_chu = so vong, so lan gradient, trang thai dung hoac che do dem, hat giong, NGUOI PHU TRACH
      (lay tu ch["thuat_toan"]["nguoi_phu_trach"]).
    ghi_chu khong duoc chua gia tri thoi gian (de hai lan chay cho cung ket qua).
    """
    phu_trach = ch["thuat_toan"]["nguoi_phu_trach"]
    dong = []

    if luoi is not None and not luoi.empty:
        tran = ch["thuat_toan"]["dung"]["tran_vong_lap"]
        for r in luoi.itertuples(index=False):
            so_vong = int(r.so_vong)
            if r.hoi_tu:
                ket_thuc = "hoi_tu"
            elif so_vong >= tran:
                ket_thuc = "cham_tran"
            else:
                # L-BFGS co the dung truoc tran khi chua dat nguong cua BoDung.
                ket_thuc = "dung_som"
            bo_nho = None if pd.isna(r.bo_nho_byte) else int(r.bo_nho_byte)
            dong.append({
                "phuong_an": r.thuat_toan,
                "bai_toan": f"luoi/{r.mo_hinh}/{r.ma_cau_hinh}/{r.trang_thai}",
                "kich_co": int(r.n),
                "sai_so": float(r.hut_cuoi),
                "thoi_gian_s": float(r.thoi_gian_s),
                "bo_nho_byte": bo_nho,
                "ghi_chu": (
                    f"so_vong={so_vong}, so_lan_grad={int(r.so_lan_grad)}, "
                    f"ket_thuc={ket_thuc}, hat_giong={int(r.hat_giong)}, "
                    f"phu_trach={phu_trach[r.thuat_toan]}"
                ),
            })

    if chi_phi is not None and not chi_phi.empty:
        for r in chi_phi.itertuples(index=False):
            che_do = "chi_dem_mo_rong" if bool(getattr(r, "la_mo_rong", False)) else "chi_dem"
            dong.append({
                "phuong_an": r.thuat_toan,
                "bai_toan": f"chi_phi/{r.mo_hinh}/{r.ma_cau_hinh}/{r.trang_thai}",
                "kich_co": int(r.n),
                "sai_so": None,
                "thoi_gian_s": float(r.thoi_gian_s),
                "bo_nho_byte": None,
                "ghi_chu": (
                    f"so_vong={int(r.so_vong)}, so_lan_grad={int(r.so_lan_grad)}, "
                    f"nnz={int(r.nnz)}, che_do={che_do}, hat_giong=chi_phi_0, "
                    f"phu_trach={phu_trach[r.thuat_toan]}"
                ),
            })

    return pd.DataFrame(dong, columns=COT_BAT_BUOC)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--chi-nesterov", action="store_true",
                    help="Kiểm tra riêng GD và Nesterov trong thư mục con kiem_tra_nesterov")
    args = ap.parse_args()

    ch = doc_cau_hinh(GOC / args.config)
    ra = GOC / ch["dau_ra"]["thu_muc"]
    if args.chi_nesterov:
        ra = ra / "kiem_tra_nesterov"
        ch["thuat_toan"]["danh_sach"] = ["gd", "nesterov"]
        ch["do_dac"]["do_bo_nho"] = False
    if ra.exists():
        shutil.rmtree(ra)          # results/ luon sinh lai tu dau
    ra.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ra / "nhat_ky.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("b2")
    import numpy, scipy  # noqa: E401
    log.info("python %s | numpy %s | scipy %s", sys.version.split()[0],
             numpy.__version__, scipy.__version__)
    t0 = time.perf_counter()

    luoi, lich_su = thi_nghiem.chay_luoi_chinh(ch)
    luoi.to_csv(ra / "chi_tiet_luoi.csv", index=False)
    log.info("luoi chinh: %d lan chay, %.1f s", len(luoi), time.perf_counter() - t0)

    ve_hinh.hinh_hoi_tu(ch, lich_su, ra)
    bo_sung = thi_nghiem_nesterov.chay_bo_sung(ch, luoi, ra)
    if args.chi_nesterov:
        log.info("Kiem tra rieng GD va Nesterov: %.1f s", time.perf_counter() - t0)
        return 0

    ktc = thi_nghiem.tinh_khoang_tin_cay(ch, luoi)
    ktc.to_csv(ra / "khoang_tin_cay.csv", index=False)
    ktc_cg = thi_nghiem.tinh_khoang_tin_cay(ch, luoi, tu="co_gian", mau="zscore")
    ktc_cg.to_csv(ra / "khoang_tin_cay_co_gian.csv", index=False)

    chi_phi, do_doc = thi_nghiem.chay_chi_phi(ch)
    chi_phi.to_csv(ra / "chi_phi.csv", index=False)
    do_doc.to_csv(ra / "do_doc_log_log.csv", index=False)
    log.info("chi phi: xong, %.1f s", time.perf_counter() - t0)

    if ch["do_dac"]["do_phu"]["bat"]:
        dp = thi_nghiem.kiem_tra_do_phu(ch)
        dp.to_csv(ra / "do_phu.csv", index=False)
        log.info("do phu: xong, %.1f s", time.perf_counter() - t0)

    tong = pd.concat([bang_ket_qua(ch, luoi, chi_phi), bo_sung], ignore_index=True)
    tong[COT_BAT_BUOC].to_csv(ra / "ket_qua.csv", index=False)

    ve_hinh.hinh_so_vong(ch, luoi, ra)
    ve_hinh.hinh_so_dieu_kien(ch, luoi, ra)
    ve_hinh.hinh_ket_qua_chinh(ch, ktc, ra)
    ve_hinh.hinh_chi_phi(ch, chi_phi, ra)
    log.info("xong toan bo trong %.1f s", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except NotImplementedError as loi:   # khung chua cai xong: bao ro phan nao con thieu
        print(f"Chua cai xong: {loi}. Tim cac phan con lai bang: git grep \"TODO(\"")
        sys.exit(1)
