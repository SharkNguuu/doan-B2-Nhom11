# Tuyên bố phân công — Đề tài B2

> NHÁP: phần "mục báo cáo" là đề xuất, nhóm cần chốt lại.

| Thành viên | Phương án số học phụ trách | Phần chung | Mục báo cáo viết |
|---|---|---|---|
| Trần Ngọc Thông | Hạ gradient, bước 1/L (`thuat_toan.gd`) | Sinh dữ liệu (`sinh_du_lieu.py`), đo số điều kiện κ | 1, 3 |
| Đồng Thanh Tuấn | Gia tốc Nesterov (`thuat_toan.nesterov`) | Nghiệm đối chứng (`bai_toan.nghiem_doi_chung`), kiểm thử (`tests/`) | 2, 6 |
| Lương Trọng Thiên | Adam, dò bước học (`thuat_toan.adam`, `do_dac.do_buoc_hoc_adam`) | Khoảng tin cậy, kiểm tra độ phủ (`thong_ke.py`, `thi_nghiem.kiem_tra_do_phu`) | 5, 7 |
| Vũ Văn Thắng | L-BFGS (`thuat_toan.lbfgs`, SciPy L-BFGS-B) | Đo chi phí (`thi_nghiem.chay_chi_phi`), `scripts/run_all.py` | 4, 8 |

Mỗi thành viên trình bày phương án mình phụ trách trong buổi bảo vệ. Tên người phụ trách
được ghi trong cột `ghi_chu` của `results/ket_qua.csv` (lấy từ `config.yaml`).
