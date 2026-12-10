"""Do an B2 — Chuan hoa dac trung doi dieu gi.

Cac mo-dun:
    cau_hinh     doc config.yaml, liet ke cac cau hinh du lieu can chay
    sinh_du_lieu sinh du lieu tong hop co dac tinh dieu khien duoc va do lai dac tinh
    bai_toan     ham muc tieu, gradient, Hessian, bien doi chuan hoa, nghiem doi chung
    thuat_toan   bon thuat toan toi uu (GD, Nesterov, Adam, L-BFGS) dung chung bo dung
    do_dac       chay mot lan do: so vong, so lan tinh gradient, thoi gian, bo nho
    thong_ke     khoang tin cay, do doc log-log, kiem tra do phu
    ve_hinh      ve cac hinh trong results/
"""


class LoiDoDac(RuntimeError):
    """Phep do khong dang tin: vi du f(w_k) thap hon f* qua dung sai cho phep."""
