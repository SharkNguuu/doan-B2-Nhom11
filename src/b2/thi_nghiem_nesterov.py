"""Thí nghiệm Nesterov do scripts/run_all.py gọi sau khi đo lưới chính."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize

from . import LoiDoDac
from .bai_toan import BaiToan, PhepChuanHoa, nghiem_doi_chung, tao_bai_toan_bac_hai
from .cau_hinh import cau_hinh_goc, sinh_rng
from .thi_nghiem import chuan_bi
from .thuat_toan import BoDung, gd, nesterov


def _doc_log_ti_le(lich_su: list[float]) -> float:
    """Ước lượng slope log(error) theo vòng bằng bình phương tối thiểu tự cài."""
    e = np.asarray(lich_su, dtype=float)
    k = np.arange(e.size, dtype=float)
    hop_le = (k >= 1) & np.isfinite(e) & (e > np.finfo(float).tiny)
    if np.count_nonzero(hop_le) < 2:
        return float("nan")
    A = np.column_stack((k[hop_le], np.ones(np.count_nonzero(hop_le))))
    return float(np.linalg.lstsq(A, np.log(e[hop_le]), rcond=None)[0][0])


def chay_quet_kappa(kappas: list[float], d: int, hat_giong: int,
                    nguong: float, tran: int, nguong_am: float = 1e-9,
                    thu_muc_ket_qua: str | Path | None = None,
                    dpi: int = 150) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đo số vòng GD/Nesterov và slope hội tụ trên phổ Hessian được đặt trực tiếp.

    Mỗi κ tạo H=diag(geomspace(1/κ, 1, d)); cùng một điểm đầu được dùng cho GD và
    Nesterov. Trả về (bảng κ, bảng đường hội tụ). Nếu có thư mục đầu ra, ghi CSV và PNG.
    """
    kappas = [float(k) for k in kappas]
    if len(set(kappas)) < 4 or any((not np.isfinite(k)) or k < 1.0 for k in kappas):
        raise ValueError("can it nhat bon gia tri kappa huu han >= 1")
    if d < 1 or (d == 1 and any(k > 1.0 for k in kappas)):
        raise ValueError("can d >= 2 de tao pho co kappa > 1")
    if not 0.0 < nguong < 1.0 or tran < 1:
        raise ValueError("nguong phai nam trong (0,1), tran phai duong")

    dong_kappa, dong_hoi_tu = [], []
    for kappa in kappas:
        bt, theta0 = tao_bai_toan_bac_hai(
            kappa, d, sinh_rng(hat_giong, "nesterov_quadratic", kappa, d))
        f0 = bt.f(theta0)
        bd_n = BoDung(0.0, nguong, tran, nguong_am, luu_lich_su=True)
        L, mu = bt.L, bt.mu
        t0 = time.perf_counter()
        theta_n = nesterov(bt, theta0, bd_n, L=L, mu=mu)
        thoi_gian_n = time.perf_counter() - t0
        err_n = list(bd_n.lich_su)

        bt.so_lan_f = bt.so_lan_grad = 0
        bd_gd = BoDung(0.0, nguong, tran, nguong_am, luu_lich_su=True)
        t0 = time.perf_counter()
        gd(bt, theta0, bd_gd, L=L)
        thoi_gian_gd = time.perf_counter() - t0
        err_gd = list(bd_gd.lich_su)

        dong_kappa.append({
            "kappa": kappa, "sqrt_kappa": np.sqrt(kappa), "d": d,
            "hat_giong": hat_giong, "nguong": nguong,
            "so_vong_nesterov": bd_n.so_vong, "hoi_tu_nesterov": bd_n.hoi_tu,
            "thoi_gian_nesterov_s": thoi_gian_n,
            "so_vong_gd": bd_gd.so_vong, "hoi_tu_gd": bd_gd.hoi_tu,
            "so_lan_grad_gd": bt.so_lan_grad, "so_lan_f_gd": bt.so_lan_f,
            "thoi_gian_gd_s": thoi_gian_gd,
            "du_doan_vong_sqrt_kappa": np.sqrt(kappa) * np.log(1.0 / nguong),
            "du_doan_vong_kappa": kappa * np.log(1.0 / nguong),
            "slope_log_error_nesterov": _doc_log_ti_le(err_n),
            "slope_ly_thuyet": (np.log1p(-1.0 / np.sqrt(kappa)) if kappa > 1.0 else float("nan")),
            "slope_tham_chieu_f_gap_bac_hai": (2.0 * np.log1p(-1.0 / np.sqrt(kappa))
                                                 if kappa > 1.0 else float("nan")),
            "sai_so_cuoi_nesterov": bd_n.hut_cuoi,
            "sai_so_cuoi_gd": bd_gd.hut_cuoi,
            "f0": f0, "f_cuoi_nesterov": float(bt.f(theta_n)),
        })
        for ten, errors in (("nesterov", err_n), ("gd", err_gd)):
            for vong, error in enumerate(errors):
                dong_hoi_tu.append({"kappa": kappa, "sqrt_kappa": np.sqrt(kappa),
                                    "thuat_toan": ten, "vong": vong,
                                    "hut_tuong_doi": error})

    bang = pd.DataFrame(dong_kappa)
    hoi_tu = pd.DataFrame(dong_hoi_tu)
    for ten, truc in (("nesterov", "sqrt_kappa"), ("gd", "kappa")):
        hop_le = bang[bang[f"hoi_tu_{ten}"] & (bang.kappa > 1) & (bang[f"so_vong_{ten}"] > 0)]
        slope = intercept = np.nan
        if hop_le.kappa.nunique() >= 2:
            x = np.log(hop_le[truc].to_numpy())
            y = np.log(hop_le[f"so_vong_{ten}"].to_numpy())
            slope, intercept = np.linalg.lstsq(np.column_stack((x, np.ones_like(x))), y, rcond=None)[0]
        bang[f"bac_loglog_{ten}"] = slope
        bang[f"he_so_loglog_{ten}"] = np.exp(intercept)

    if thu_muc_ket_qua is not None:
        ra = Path(thu_muc_ket_qua)
        ra.mkdir(parents=True, exist_ok=True)
        bang.to_csv(ra / "nesterov_quet_kappa.csv", index=False)
        hoi_tu.to_csv(ra / "nesterov_duong_hoi_tu.csv", index=False)
        _ve_duong_hoi_tu(hoi_tu, ra / "nesterov_duong_hoi_tu.png", dpi)
        _ve_vong_sqrt_kappa(bang, ra / "nesterov_vong_vs_sqrt_kappa.png", dpi)
    return bang, hoi_tu


def _ve_duong_hoi_tu(hoi_tu: pd.DataFrame, tep: Path, dpi: int) -> None:
    ks = sorted(hoi_tu["kappa"].unique())
    san = np.finfo(np.float64).eps
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), squeeze=False)
    for ax, kappa in zip(axes[0], ks):
        for ten, net in (("nesterov", "-"), ("gd", "--")):
            df = hoi_tu[(hoi_tu.kappa == kappa) & (hoi_tu.thuat_toan == ten)]
            if df.empty:
                continue
            ax.semilogy(df.vong, np.maximum(df.hut_tuong_doi, san),
                        net, label=ten)
        if kappa > 1.0:
            dfn = hoi_tu[(hoi_tu.kappa == kappa) & (hoi_tu.thuat_toan == "nesterov")]
            if not dfn.empty:
                ks_vong = dfn.vong.to_numpy()
                q = 1.0 - 1.0 / np.sqrt(kappa)
                ax.semilogy(ks_vong, np.maximum(q**ks_vong, san),
                            ":", label=r"$(1-1/\sqrt{\kappa})^k$")
                ax.semilogy(ks_vong, np.maximum(q**(2 * ks_vong), san),
                            "-.", label=r"$(1-1/\sqrt{\kappa})^{2k}$ (quadratic gap)")
        ax.set_title(rf"$\kappa={kappa:g}$")
        ax.set_xlabel("Vòng lặp k")
        ax.set_ylabel("Độ hụt tương đối")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(tep, dpi=dpi)
    plt.close(fig)


def _ve_vong_sqrt_kappa(bang: pd.DataFrame, tep: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for ten, cot in (("nesterov", "so_vong_nesterov"), ("gd", "so_vong_gd")):
        ax.loglog(bang.sqrt_kappa, bang[cot], "o-", label=ten)
    ax.set_xlabel(r"$\sqrt{\kappa}$")
    ax.set_ylabel("Số vòng đến ngưỡng")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(tep, dpi=dpi)
    plt.close(fig)


def chay_so_sanh_mu_logistic(bt: BaiToan, theta0: np.ndarray, theta_sao: np.ndarray,
                             nguong: float, tran: int, nguong_am: float = 1e-9,
                             thu_muc_ket_qua: str | Path | None = None
                             ) -> pd.DataFrame:
    """So μ=λmin(H(theta*)) với μ thay thế λmin(H(theta0)); ghi vòng và độ ổn định."""
    if bt.mo_hinh != "logistic":
        raise ValueError("can bai toan logistic")
    f_sao = bt.f(theta_sao)
    L = bt.hang_so_lipschitz()
    cac_mu = {
        "hessian_tai_nghiem": float(np.linalg.eigvalsh(bt.hessian(theta_sao))[0]),
        "hessian_tai_khoi_tao": float(np.linalg.eigvalsh(bt.hessian(theta0))[0]),
    }
    dong = []
    for ten, mu in cac_mu.items():
        bd = BoDung(f_sao, nguong, tran, nguong_am, luu_lich_su=True)
        t0 = time.perf_counter()
        loi = ""
        try:
            theta = nesterov(bt, theta0, bd, L=L, mu=mu)
            thoi_gian = time.perf_counter() - t0
            f_cuoi = bt.f(theta)
            excess = max(0.0, max(bd.lich_su, default=0.0) - 1.0)
        except (ValueError, FloatingPointError) as exc:
            thoi_gian = time.perf_counter() - t0
            f_cuoi = float("nan")
            excess = float("nan")
            loi = f"{type(exc).__name__}: {exc}"
        dong.append({"cach_chon_mu": ten, "mu": mu, "L_toan_cuc": L,
                     "kappa_dieu_chinh": L / mu if mu > 0 else float("inf"),
                     "so_vong": bd.so_vong, "hoi_tu": bd.hoi_tu,
                     "hut_cuoi": bd.hut_cuoi, "f_sao": f_sao, "f_cuoi": f_cuoi,
                     "vuot_hut_toi_da": excess, "thoi_gian_s": thoi_gian,
                     "loi": loi})
    bang = pd.DataFrame(dong)
    if thu_muc_ket_qua is not None:
        ra = Path(thu_muc_ket_qua)
        ra.mkdir(parents=True, exist_ok=True)
        bang.to_csv(ra / "nesterov_anh_huong_mu.csv", index=False)
    return bang


def lap_bang_ba_nguon_sai_so(bt, theta_sao: np.ndarray, theta_dung: np.ndarray | None,
                              kappa: float, theta_lstsq: np.ndarray | None = None,
                              theta_trust_exact: np.ndarray | None = None,
                              theta0: np.ndarray | None = None,
                              so_vong: int | None = None,
                              thu_muc_ket_qua: str | Path | None = None, *,
                              hut_cuoi: float | None = None) -> pd.DataFrame:
    """Tách sai số nghiệm đối chứng, tối ưu lúc dừng và sàn epsilon thành ba dòng.

    Với bài toán tuyến tính, truyền cả nghiệm từ lstsq và trust-exact để lưu thêm khoảng
    cách giữa hai nghiệm. `kappa` phải là số điều kiện Hessian đo được trên cùng bài toán.
    """
    theta_sao = np.asarray(theta_sao, dtype=float)
    f_sao = bt.f(theta_sao)
    grad_sao = bt.f_va_grad(theta_sao)[1]
    f0 = bt.f(np.asarray(theta0, dtype=float)) if theta0 is not None else float("nan")
    if theta_dung is not None:
        f_dung = bt.f(np.asarray(theta_dung, dtype=float))
        gap = float(f_dung - f_sao)
    elif hut_cuoi is not None and np.isfinite(f0) and f0 > f_sao:
        # Lưới chỉ lưu độ hụt tương đối. Đảo công thức BoDung, không chạy lại thuật toán.
        gap = float(hut_cuoi * (f0 - f_sao))
        f_dung = f_sao + gap
    else:
        raise ValueError("Cần điểm dừng hoặc độ hụt và điểm đầu có f0 > f*")
    gap_tuong_doi = gap / (f0 - f_sao) if np.isfinite(f0) and f0 > f_sao else float("nan")
    delta_lstsq_trust = float("nan")
    delta_tuong_doi = float("nan")
    if theta_lstsq is not None and theta_trust_exact is not None:
        theta_lstsq = np.asarray(theta_lstsq, dtype=float)
        theta_trust_exact = np.asarray(theta_trust_exact, dtype=float)
        if theta_lstsq.shape != theta_trust_exact.shape:
            raise ValueError("hai nghiem tham chieu khong cung kich thuoc")
        delta_lstsq_trust = float(np.linalg.norm(theta_lstsq - theta_trust_exact))
        chuan = np.linalg.norm(theta_lstsq)
        if chuan > 0:
            delta_tuong_doi = delta_lstsq_trust / chuan

    eps = float(np.finfo(np.float64).eps)
    chung = {"mo_hinh": getattr(bt, "mo_hinh", "bac_hai"), "n": getattr(bt, "n", np.nan),
             "d": getattr(bt, "d", theta_sao.size - 1), "kappa": float(kappa),
             "so_vong": so_vong, "f_sao": f_sao, "f_dung": f_dung,
             "gap_tuong_doi": gap_tuong_doi, "delta_lstsq_trust": delta_lstsq_trust,
             "delta_lstsq_trust_tuong_doi": delta_tuong_doi}
    bang = pd.DataFrame([
        {**chung, "nguon_sai_so": "nghiem_doi_chung", "chi_so": "||grad f(theta*)||_inf",
         "gia_tri": float(np.linalg.norm(grad_sao, ord=np.inf)), "don_vi": "norm gradient",
         "epsilon_float64": eps, "epsilon_nhan_kappa": eps * kappa,
         "do_phan_giai_f_uoc_tinh": eps * max(1.0, abs(f_sao))},
        {**chung, "nguon_sai_so": "sai_so_toi_uu", "chi_so": "f(theta_dung)-f*",
         "gia_tri": gap, "don_vi": "objective", "epsilon_float64": eps,
         "epsilon_nhan_kappa": eps * kappa,
         "do_phan_giai_f_uoc_tinh": eps * max(1.0, abs(f_sao))},
        {**chung, "nguon_sai_so": "san_epsilon_may", "chi_so": "epsilon_float64*kappa",
         "gia_tri": eps * kappa, "don_vi": "relative scale estimate",
         "epsilon_float64": eps, "epsilon_nhan_kappa": eps * kappa,
         "do_phan_giai_f_uoc_tinh": eps * max(1.0, abs(f_sao))},
    ])
    if thu_muc_ket_qua is not None:
        ra = Path(thu_muc_ket_qua)
        ra.mkdir(parents=True, exist_ok=True)
        bang.to_csv(ra / "nesterov_ba_nguon_sai_so.csv", index=False)
    return bang


def _doi_chieu_tuyen_tinh(bt: BaiToan, theta0: np.ndarray, dc: dict) -> OptimizeResult:
    """Giải độc lập trên hệ gốc để đối chiếu với lstsq trên hệ tăng cường."""
    kq = minimize(bt.f_va_grad, theta0, method="trust-exact", jac=True, hess=bt.hessian,
                  options={"gtol": dc["logistic_gtol"], "maxiter": dc["logistic_maxiter"]})
    if not np.isfinite(kq.x).all() or not np.isfinite(kq.jac).all():
        raise LoiDoDac("Nghiệm tuyến tính đối chiếu không hữu hạn")
    return kq


def chay_bo_sung(ch: dict, luoi: pd.DataFrame, ra: Path) -> pd.DataFrame:
    """Quét κ, ghép cặp μ và tách sai số trên cấu hình gốc, cùng hạt với lưới."""
    tt = ch["thuat_toan"]
    dung = tt["dung"]
    tham_so = dict(nguong=dung["nguong_hut_tuong_doi"], tran=dung["tran_vong_lap"],
                   nguong_am=dung["nguong_am_cho_phep"])
    quet, _ = chay_quet_kappa(ch["do_dac"]["kappa_bac_hai"], ch["du_lieu"]["d"],
                             ch["hat_giong_goc"], **tham_so, thu_muc_ket_qua=ra,
                             dpi=ch["dau_ra"]["dpi"])
    c = cau_hinh_goc(ch)
    dc = ch["bai_toan"]["doi_chung"]
    bang_mu, bang_loi = [], []
    goc = luoi[luoi.ma_cau_hinh == c.ma]
    # Cần hệ gốc để đối chiếu ngay cả khi chỉ vẽ các trạng thái đã chuẩn hoá.
    trang_thai_do = list(dict.fromkeys(["tho", *ch["bai_toan"]["trang_thai"]]))
    ch_goc = {**ch, "bai_toan": {**ch["bai_toan"], "trang_thai": trang_thai_do}}
    for (mh, i), nhom in goc.groupby(["mo_hinh", "hat_giong"]):
        pb, _ = chuan_bi(ch_goc, c, ("danh_gia", i), mh)
        tho = pb["tho"]
        bt = tho.bt
        sao = nghiem_doi_chung(
            bt.X, bt.y, mh, bt.lam, dc["logistic_gtol"], dc["logistic_maxiter"],
            grad_inf_min=dc["logistic_grad_inf_min"],
        )
        doi_chieu = _doi_chieu_tuyen_tinh(bt, tho.theta0, dc) if mh == "tuyen_tinh" else None
        for trang_thai, cac_lan in nhom.groupby("trang_thai"):
            p = pb[trang_thai]
            sao_tt = PhepChuanHoa(bt.X, trang_thai).sang_trang_thai(sao)
            khoa = dict(ma_cau_hinh=c.ma, hat_giong=i, trang_thai=trang_thai)
            if mh == "logistic":
                mu = chay_so_sanh_mu_logistic(p.bt, p.theta0, sao_tt, **tham_so)
                bang_mu.append(mu.assign(**khoa, n=bt.n))
            for lan in cac_lan.itertuples():
                bang = lap_bang_ba_nguon_sai_so(
                    p.bt, sao_tt, None, p.kappa, theta0=p.theta0, so_vong=lan.so_vong,
                    hut_cuoi=lan.hut_cuoi, theta_lstsq=sao if doi_chieu is not None else None,
                    theta_trust_exact=doi_chieu.x if doi_chieu is not None else None)
                if doi_chieu is not None:
                    bang["grad_inf_trust_goc"] = np.linalg.norm(doi_chieu.jac, ord=np.inf)
                    bang["trust_success"] = doi_chieu.success
                bang_loi.append(bang.assign(**khoa, thuat_toan=lan.thuat_toan, hoi_tu=lan.hoi_tu,
                                           grad_inf_theta_sao=lan.grad_inf_theta_sao))
    if bang_loi:
        pd.concat(bang_loi, ignore_index=True).to_csv(ra / "nesterov_ba_nguon_sai_so.csv", index=False)
    mu = pd.concat(bang_mu, ignore_index=True) if bang_mu else pd.DataFrame()
    if not mu.empty:
        mu.to_csv(ra / "nesterov_anh_huong_mu.csv", index=False)
    return _dong_ket_qua(quet, mu, tt["nguoi_phu_trach"])


def _dong_ket_qua(quet: pd.DataFrame, mu: pd.DataFrame, phu_trach: dict) -> pd.DataFrame:
    """Bảy cột của ket_qua.csv. Các phép đo phụ không đo bộ nhớ đỉnh."""
    dong = []
    for lan in quet.to_dict("records"):
        for ten in ("gd", "nesterov"):
            dong.append(dict(
                phuong_an=ten, bai_toan=f"bac_hai/kappa={lan['kappa']:g}", kich_co=lan["d"],
                sai_so=lan[f"sai_so_cuoi_{ten}"], thoi_gian_s=lan[f"thoi_gian_{ten}_s"],
                bo_nho_byte=None,
                ghi_chu=(f"so_vong={lan['so_vong_' + ten]}, hoi_tu={lan['hoi_tu_' + ten]}, "
                         f"hat_giong={lan['hat_giong']}, phu_trach={phu_trach[ten]}")))
    for lan in mu.itertuples():
        dong.append(dict(
            phuong_an="nesterov",
            bai_toan=f"mu/logistic/{lan.ma_cau_hinh}/{lan.trang_thai}/{lan.cach_chon_mu}",
            kich_co=lan.n, sai_so=lan.hut_cuoi, thoi_gian_s=lan.thoi_gian_s, bo_nho_byte=None,
            ghi_chu=(f"so_vong={lan.so_vong}, hoi_tu={lan.hoi_tu}, hat_giong={lan.hat_giong}, "
                     f"phu_trach={phu_trach['nesterov']}, loi={lan.loi}")))
    return pd.DataFrame(dong)
