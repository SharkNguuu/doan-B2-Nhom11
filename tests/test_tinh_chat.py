"""Kiem thu 3 (bat buoc, de muc 5.5): mot tinh chat dung voi moi dau vao hop le.

PHU TRACH: Dong Thanh Tuan.
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import OptimizeResult

from b2.bai_toan import BaiToan, PhepChuanHoa, nghiem_doi_chung
from b2.cau_hinh import doc_cau_hinh


X_DAY = np.array([
    [-2.0, 0.0, 1.0], [-1.0, 2.0, 1.0], [0.0, -1.0, 1.0],
    [1.0, 1.0, 1.0], [2.0, -2.0, 1.0], [3.0, 0.5, 1.0],
])
Y_THEO_MO_HINH = {
    "tuyen_tinh": np.array([-1.0, 0.4, 0.1, 1.3, 2.0, -0.2]),
    "logistic": np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]),
}


@pytest.mark.parametrize("mo_hinh", ["tuyen_tinh", "logistic"])
@pytest.mark.parametrize("dung_sparse", [False, True])
def test_f_bat_bien_qua_chuan_hoa(mo_hinh, dung_sparse):
    """Đổi tham số phải giữ nguyên đúng một hàm mục tiêu, kể cả khi X ban đầu thưa."""
    X = sp.csr_matrix(X_DAY) if dung_sparse else X_DAY
    y = Y_THEO_MO_HINH[mo_hinh]
    theta_goc = np.array([0.3, -0.7, 0.2, 0.15])
    bt_goc = BaiToan(X, y, mo_hinh, lam=0.2, trong_so_phat=np.ones(X.shape[1]))
    f_goc = bt_goc.f(theta_goc)

    for trang_thai in ("tho", "zscore", "co_gian"):
        phep = PhepChuanHoa(X, trang_thai)
        bt = BaiToan(phep.bien_doi_X(X), y, mo_hinh, lam=0.2,
                     trong_so_phat=1.0 / phep.sigma**2)
        theta_tt = phep.sang_trang_thai(theta_goc)
        assert bt.f(theta_tt) == pytest.approx(f_goc, rel=1e-11, abs=1e-12)
        np.testing.assert_allclose(phep.ve_goc(theta_tt), theta_goc, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mo_hinh", ["tuyen_tinh", "logistic"])
def test_gradient_bang_0_tai_nghiem_doi_chung(mo_hinh):
    y = Y_THEO_MO_HINH[mo_hinh]
    theta_sao = nghiem_doi_chung(X_DAY, y, mo_hinh, lam=0.2)
    bt = BaiToan(X_DAY, y, mo_hinh, lam=0.2, trong_so_phat=np.ones(X_DAY.shape[1]))
    _, grad = bt.f_va_grad(theta_sao)
    assert np.linalg.norm(grad, ord=np.inf) < 2e-9


@pytest.mark.parametrize("tep", ["config.yaml", "config_thu_nhanh.yaml"])
def test_nguong_hau_kiem_logistic(tep, monkeypatch):
    dc = doc_cau_hinh(Path(__file__).parents[1] / tep)["bai_toan"]["doi_chung"]
    assert dc["logistic_grad_inf_min"] == 1e-8
    # Mỗi lớp có cùng hai giá trị X. Chỉ gradient hệ số chặn khác 0, xấp xỉ 5e-9.
    X = np.array([[-1.0], [1.0], [-1.0], [1.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    kq = OptimizeResult(x=np.array([0.0, 2e-8]), success=False, message="dung som")
    monkeypatch.setattr("b2.bai_toan.minimize", lambda *args, **kwargs: kq)
    args = (X, y, "logistic", 0.2)
    sao = nghiem_doi_chung(*args, gtol=dc["logistic_gtol"], grad_inf_min=dc["logistic_grad_inf_min"])
    np.testing.assert_allclose(sao, kq.x)
    with pytest.raises(RuntimeError, match="grad_inf_tol"):
        nghiem_doi_chung(*args, gtol=dc["logistic_gtol"], grad_inf_min=1e-10)
    # Khi 10 * gtol lớn hơn ngưỡng cấu hình, hậu kiểm phải dùng 10 * gtol.
    np.testing.assert_allclose(nghiem_doi_chung(*args, gtol=1e-9, grad_inf_min=1e-10), kq.x)
