"""Doc config.yaml va liet ke cac cau hinh du lieu can chay."""

from __future__ import annotations

import copy
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

CAC_DAC_TINH = ("ti_le_thang_do", "tuong_quan", "do_thua", "lech_tam")


def doc_cau_hinh(duong_dan: str | Path) -> dict:
    """Doc tep YAML va kiem tra cac khoa bat buoc."""
    with open(duong_dan, encoding="utf-8") as f:
        ch = yaml.safe_load(f)
    for khoa in ("hat_giong_goc", "du_lieu", "bai_toan", "thuat_toan", "do_dac", "dau_ra"):
        if khoa not in ch:
            raise KeyError(f"config thieu khoa '{khoa}'")
    for ten in ch["du_lieu"]["ho_du_lieu"]:
        if ten not in CAC_DAC_TINH:
            raise KeyError(f"ho du lieu '{ten}' khong nam trong {CAC_DAC_TINH}")
    return ch


@dataclass(frozen=True)
class CauHinhDuLieu:
    """Mot diem trong luoi du lieu: bon dac tinh danh nghia."""

    ti_le_thang_do: float
    tuong_quan: float
    do_thua: float
    lech_tam: float

    @property
    def ma(self) -> str:
        return (f"td={self.ti_le_thang_do:g}|tq={self.tuong_quan:g}"
                f"|th={self.do_thua:g}|lt={self.lech_tam:g}")

    def thay(self, ten: str, gia_tri: float) -> "CauHinhDuLieu":
        tham_so = dict(self.__dict__)
        tham_so[ten] = float(gia_tri)
        return CauHinhDuLieu(**tham_so)


def cau_hinh_goc(ch: dict) -> CauHinhDuLieu:
    g = ch["du_lieu"]["cau_hinh_goc"]
    return CauHinhDuLieu(**{k: float(g[k]) for k in CAC_DAC_TINH})


def liet_ke_cau_hinh(ch: dict) -> list[CauHinhDuLieu]:
    """Cac cau hinh khong trung nhau: cau hinh goc doi tung dac tinh mot."""
    goc = cau_hinh_goc(ch)
    ket_qua: list[CauHinhDuLieu] = []
    for ten, cac_muc in ch["du_lieu"]["ho_du_lieu"].items():
        for muc in cac_muc:
            c = goc.thay(ten, muc)
            if c not in ket_qua:
                ket_qua.append(c)
    return ket_qua


def cau_hinh_con(ch: dict, ho_du_lieu: dict[str, list], mo_hinh: list[str] | None = None,
                 trang_thai: list[str] | None = None,
                 thuat_toan: list[str] | None = None) -> dict:
    """Ban sao cua ch chi giu mot phan luoi (dung cho so tay). Khong sua ch.

    Hat giong suy ra tu nhan cua tung cau hinh (sinh_rng), khong tu vi tri trong luoi,
    nen phan luoi con cho dung du lieu va diem dau nhu khi chay ca luoi.
    """
    con = copy.deepcopy(ch)
    for ten in ho_du_lieu:
        if ten not in CAC_DAC_TINH:
            raise KeyError(f"ho du lieu '{ten}' khong nam trong {CAC_DAC_TINH}")
    con["du_lieu"]["ho_du_lieu"] = {k: list(v) for k, v in ho_du_lieu.items()}
    for khoi, khoa, chon in (("bai_toan", "mo_hinh", mo_hinh),
                             ("bai_toan", "trang_thai", trang_thai),
                             ("thuat_toan", "danh_sach", thuat_toan)):
        if chon is None:
            continue
        la = [x for x in chon if x not in ch[khoi][khoa]]
        if la:
            raise ValueError(f"{khoa} khong co trong config: {la}")
        con[khoi][khoa] = list(chon)
    return con


def thuoc_ho(c: CauHinhDuLieu, goc: CauHinhDuLieu, ten_ho: str) -> bool:
    """Cau hinh c co nam tren duong cua ho ten_ho (cac dac tinh khac giu nhu goc) khong."""
    return all(getattr(c, k) == getattr(goc, k) for k in CAC_DAC_TINH if k != ten_ho)


def sinh_rng(hat_giong_goc: int, *nhan: object) -> np.random.Generator:
    """Bo sinh ngau nhien xac dinh, suy ra tu hat giong goc va cac nhan (chuoi/so)."""
    khoa = [hat_giong_goc] + [zlib.crc32(str(x).encode("utf-8")) for x in nhan]
    return np.random.default_rng(np.random.SeedSequence(khoa))
