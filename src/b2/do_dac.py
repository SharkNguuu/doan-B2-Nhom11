"""Chay mot lan do: so vong, so lan tinh gradient, thoi gian, bo nho dinh.

PHU TRACH: chay_mot_lan -> KHUNG CHUNG (da cai) · do_bo_nho_dinh -> Thang
           do_buoc_hoc_adam -> Thien
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass

import numpy as np

from .bai_toan import BaiToan
from .thuat_toan import THUAT_TOAN, BoDung


@dataclass
class KetQuaChay:
    thuat_toan: str
    so_vong: int
    so_lan_grad: int
    so_lan_f: int
    thoi_gian_s: float
    hut_cuoi: float
    hoi_tu: bool
    lich_su: list[float]


def chay_mot_lan(ten: str, bt: BaiToan, theta0: np.ndarray, f_sao: float | None,
                 nguong: float, tran: int, nguong_am: float, tham_so: dict,
                 luu_lich_su: bool = False) -> KetQuaChay:
    """Chay mot thuat toan tu theta0 toi khi bo dung chung bao dung. Do thoi gian thuc."""
    bt.so_lan_f = bt.so_lan_grad = 0
    bo_dung = BoDung(f_sao, nguong, tran, nguong_am, luu_lich_su)
    t0 = time.perf_counter()
    THUAT_TOAN[ten](bt, theta0, bo_dung, **tham_so)
    thoi_gian = time.perf_counter() - t0
    return KetQuaChay(ten, bo_dung.so_vong, bt.so_lan_grad, bt.so_lan_f, thoi_gian,
                      bo_dung.hut_cuoi, bo_dung.hoi_tu, bo_dung.lich_su)


def do_bo_nho_dinh(ten: str, bt: BaiToan, theta0: np.ndarray, so_vong: int,
                   tham_so: dict) -> int:
    """Bo nho cap phat them lon nhat (byte) khi chay so_vong vong dau.

    Do trong mot lan chay RIENG (cong cu do bo nho lam cham chuong trinh, khong duoc
    lam sai thoi gian cua lan do chinh).
    """
    if so_vong < 0:
        raise ValueError("so_vong phai >= 0")
    dang_theo_doi = tracemalloc.is_tracing()
    dem_cu = (bt.so_lan_f, bt.so_lan_grad)
    bo_dung = BoDung(None, 0.0, int(so_vong))
    if dang_theo_doi:
        nen, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
    else:
        nen = 0
        tracemalloc.start()
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            THUAT_TOAN[ten](bt, theta0, bo_dung, **tham_so)
        _, dinh = tracemalloc.get_traced_memory()
    finally:
        if not dang_theo_doi:
            tracemalloc.stop()
        bt.so_lan_f, bt.so_lan_grad = dem_cu
    return int(max(0, dinh - nen))


def do_buoc_hoc_adam(bt: BaiToan, theta0: np.ndarray, f_sao: float, luoi: list[float],
                     nguong: float, tran: int, nguong_am: float, tham_so: dict) -> float:
    """Chon buoc hoc Adam tren luoi, cung luoi va cung tran vong cho moi trang thai.

    Tra ve buoc hoc duoc chon. Tieu chi chon phai ghi ro trong bao cao.
    """
    tot_nhat, khoa_tot = None, None
    with np.errstate(over="ignore", invalid="ignore"):
        for lr in luoi:
            kq = chay_mot_lan("adam", bt, theta0, f_sao, nguong, tran, nguong_am,
                              tham_so | {"buoc_hoc": lr})
            hut = kq.hut_cuoi if np.isfinite(kq.hut_cuoi) else float("inf")
            # Hoi tu: chon so vong it nhat. Khong buoc nao hoi tu: chon hut cuoi nho nhat.
            khoa = (0, kq.so_vong) if kq.hoi_tu else (1, hut)
            if khoa_tot is None or khoa < khoa_tot:
                tot_nhat, khoa_tot = lr, khoa
    return float(tot_nhat)
