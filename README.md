# Đồ án B2 — Chuẩn hoá đặc trưng đổi điều gì

Phương pháp số cho Khoa học Dữ liệu · Đồ án cuối kỳ · Mã đề tài **B2**

## Thành viên và phương án phụ trách

| Thành viên | Phương án | Phần chung |
|---|---|---|
| Trần Ngọc Thông | Hạ gradient, bước 1/L | Sinh dữ liệu, đo số điều kiện κ |
| Đồng Thanh Tuấn | Gia tốc Nesterov | Nghiệm đối chứng, kiểm thử |
| Lương Trọng Thiên | Adam | Khoảng tin cậy |
| Vũ Văn Thắng | L-BFGS | Đo chi phí, `run_all.py` |

Chi tiết ở `report/phan_cong.md`.

## Cách cài

Cần Python 3.13 (đã thử với 3.13.0). Chạy từ thư mục gốc của kho:

```
git clone https://github.com/SharkNguuu/doan-B2-Nhom11.git
cd doan-B2-Nhom11
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q                       # kiểm tra môi trường: phải không có lỗi
```

Nếu PowerShell báo không cho chạy `activate`, chạy một lần lệnh
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, hoặc dùng trực tiếp
`.venv\Scripts\python.exe` thay cho `python`.

`requirements.txt` sinh bằng `pip freeze` trong `.venv` nên mọi gói đều ghim đúng phiên bản.
Ai thêm thư viện mới thì cài vào `.venv`, chạy lại `pip freeze > requirements.txt` và commit
cùng với mã dùng thư viện đó. Riêng `pywinpty` chỉ có trên Windows nên dòng của gói này phải giữ
điều kiện `; sys_platform == "win32"`.

## Cách chạy

```
python scripts/run_all.py --config config.yaml   # sinh lại toàn bộ results/
pytest -q                                        # kiểm thử
```

`config_thu_nhanh.yaml` là cấu hình nhỏ, ghi vào `results_thu_nhanh/`.
Cấu hình này chỉ dùng để thử mã, không dùng cho báo cáo.

### Sổ tay Jupyter

[Nhom11_DoAn.ipynb](Nhom11_DoAn.ipynb) trình bày đồ án theo từng bước và chạy lại phần chính với cùng hạt giống.
Sổ tay gọi các hàm trong `src/b2` và chỉ đọc `results/`, không ghi vào đó.

```
python -m notebook Nhom11_DoAn.ipynb                                   # mở rồi chọn Run > Run All Cells
python -m nbconvert --to notebook --execute --inplace Nhom11_DoAn.ipynb   # hoặc chạy trọn từ dòng lệnh
```

## Thời gian chạy đã đo

| Lệnh | Thời gian | Nguồn |
|---|---:|---|
| `python scripts/run_all.py --config config.yaml` | 605,9 giây | [Nhật ký lần chạy chốt ngày 19/12](results/nhat_ky.log), Python 3.13.0, một luồng BLAS |
| `pytest -q` | 18,62 giây | 69 kiểm thử thành công trên Windows, Python 3.13.17 |
| Sổ tay `Nhom11_DoAn.ipynb` | 3–4 phút | Chạy trọn trên Windows, Python 3.13.0 |

Thời gian chạy toàn bộ đã gồm thí nghiệm mở rộng trên dữ liệu thưa ở 20 000 và 80 000 mẫu.
Giới hạn của đề là 15 phút cho `run_all.py` và 3 phút cho `pytest -q`.

## Thư viện và phiên bản dùng cho phần thuật toán

Bản chạy chốt dùng **NumPy 2.5.3** và **SciPy 1.18.1** theo [nhật ký](results/nhat_ky.log)
và [requirements.txt](requirements.txt). Nhóm tự viết các vòng lặp GD, Nesterov và Adam
trong [thuat_toan.py](src/b2/thuat_toan.py). Cả bốn phương án dùng `BaiToan.f_va_grad`
để tính giá trị hàm và gradient. Với logistic, hàm này gọi `numpy.logaddexp` và `scipy.special.expit`.

| Phương án | Thư viện | Cách tính |
|---|---|---|
| GD | NumPy 2.5.3 | `gd` dùng bước cố định `1/L`. Nhóm lấy trị riêng lớn nhất từ `numpy.linalg.eigvalsh` để tính `L` cho tuyến tính và cận trên của `L` cho logistic. |
| Nesterov | NumPy 2.5.3 | `nesterov` dùng `numpy.sqrt` để tính hệ số động lượng từ `μ/L` và lấy gradient tại điểm ngoại suy. |
| Adam | NumPy 2.5.3 | `adam` dùng gradient toàn bộ mẫu, `numpy.zeros_like` để khởi tạo hai mômen và `numpy.sqrt` trong bước cập nhật có hiệu chỉnh độ lệch. |
| L-BFGS | SciPy 1.18.1 | `scipy.optimize.minimize(method="L-BFGS-B", jac=True)` không ràng buộc, `maxcor=10`, `ftol=gtol=0`. Hàm `callback` gọi `BoDung` và phát `StopIteration` khi cần dừng. |
| Đối chứng tuyến tính | NumPy 2.5.3 | `numpy.linalg.lstsq(A_aug, y_aug, rcond=None)` giải hệ bình phương tối thiểu mở rộng với phạt L2. |
| Đối chứng logistic | SciPy 1.18.1 | `scipy.optimize.minimize(method="trust-exact")` với gradient và Hessian giải tích, `gtol=1e-12`, `maxiter=200`. Nhóm kiểm tra thêm chuẩn vô cùng của gradient trong hệ chuẩn hoá với ngưỡng `1e-8`. |

Hàm [`nghiem_doi_chung`](src/b2/bai_toan.py) giải cả hai bài toán trong hệ `zscore` rồi
đổi nghiệm về hệ gốc. Phạt L2 luôn tính trên hệ số gốc và bỏ qua hệ số chặn, nên ba
trạng thái `tho`, `zscore` và `co_gian` cùng tối ưu một bài toán.

## Cấu trúc

```
Nhom11_DoAn.ipynb     sổ tay trình bày, chạy lại phần chính trong vài phút
config.yaml           mọi tham số và hạt giống
scripts/run_all.py    điểm vào duy nhất
src/b2/               sinh dữ liệu, bài toán, thuật toán, đo đạc, thống kê, vẽ hình
tests/                pytest
results/              sinh lại hoàn toàn bởi run_all.py; không sửa tay
report/               báo cáo, du_doan.md, phan_cong.md
```

### Các tệp trong `results/`

| Tệp | Nội dung |
|---|---|
| [ket_qua.csv](results/ket_qua.csv) | Bảy cột bắt buộc, mỗi dòng một lần đo. |
| [chi_tiet_luoi.csv](results/chi_tiet_luoi.csv) | Lưới chính kèm κ, L, μ, đặc tính dữ liệu và số lần tính hàm, gradient. |
| [khoang_tin_cay.csv](results/khoang_tin_cay.csv), [khoang_tin_cay_co_gian.csv](results/khoang_tin_cay_co_gian.csv) | Tỉ số `tho/zscore` và `co_gian/zscore` theo số vòng và thời gian, kèm khoảng tin cậy. |
| [do_phu.csv](results/do_phu.csv) | Kết quả từng lần kiểm tra độ phủ của khoảng tin cậy. |
| [chi_phi.csv](results/chi_phi.csv), [do_doc_log_log.csv](results/do_doc_log_log.csv) | Thời gian mỗi vòng, mỗi lần tính gradient và độ dốc log–log theo số mẫu. |
| [bo_nho.csv](results/bo_nho.csv) | Đỉnh bộ nhớ cấp phát thêm (`bo_nho_byte`) theo số mẫu và hồi quy log–log của từng nhóm. |
| [nesterov_quet_kappa.csv](results/nesterov_quet_kappa.csv), [nesterov_vong_vs_sqrt_kappa.png](results/nesterov_vong_vs_sqrt_kappa.png) | Số vòng của GD và Nesterov khi thay đổi κ, cùng đồ thị theo √κ. |
| [nesterov_duong_hoi_tu.csv](results/nesterov_duong_hoi_tu.csv), [nesterov_duong_hoi_tu.png](results/nesterov_duong_hoi_tu.png) | Độ hụt tương đối theo từng vòng lặp. |
| [nesterov_anh_huong_mu.csv](results/nesterov_anh_huong_mu.csv) | Ảnh hưởng của cách chọn μ đến hội tụ của Nesterov. |
| [nesterov_ba_nguon_sai_so.csv](results/nesterov_ba_nguon_sai_so.csv) | Các phép kiểm tra sai số nghiệm đối chứng, sai số tối ưu và sai số làm tròn. |
| Các hình `h1`…`h5` và [nhat_ky.log](results/nhat_ky.log) | Đồ thị của lưới chính, thí nghiệm chi phí và nhật ký chạy. |

Nhóm bổ sung `bo_nho.csv` sau lần chạy chốt ngày 19/12. Khi bật `do_bo_nho`, chương trình
chạy riêng từng thuật toán với `tracemalloc` sau các lượt đo thời gian. Với cấu hình chính,
mỗi lượt đo bộ nhớ dùng tối đa 50 vòng và loại trừ dữ liệu đầu vào đã tạo sẵn.

Với mỗi tổ hợp cấu hình dữ liệu, mô hình, trạng thái và thuật toán, nhóm hồi quy
logarit của `bo_nho_byte` theo logarit của số mẫu. Bốn dòng ứng với 1 000, 2 000, 4 000
và 8 000 mẫu dùng chung `do_doc`, `sai_so_chuan` và `r2`. Hai cỡ mở rộng 20 000 và
80 000 mẫu chỉ dùng để đo thời gian.

## Tính xác định

Mọi nguồn ngẫu nhiên đi qua `hat_giong_goc` trong `config.yaml`. `run_all.py` đặt BLAS về một
luồng để thứ tự cộng cố định. Hai lần chạy cho `ket_qua.csv` giống nhau ở mọi cột, trừ
`thoi_gian_s` và `bo_nho_byte`.

## Kết quả chính

**Ở tỉ lệ thang đo 100 trên dữ liệu dày, GD hưởng lợi nhiều nhất từ z-score.**
Ở cấu hình gốc, tỉ số vòng thô trên z-score giảm dần theo thứ tự
**GD > Nesterov > L-BFGS > Adam** trên cả hai mô hình. Thứ tự này phản ánh độ nhạy với
chuẩn hoá. Để chọn thuật toán chạy nhanh nhất, cần so thời gian tuyệt đối trên cùng dữ liệu.

![Kết quả chính. Tỉ số thô trên z-score theo số vòng và thời gian ở bốn họ dữ liệu](results/h3_ket_qua_chinh_ti_so.png)

Hình trên (Hình 2 của báo cáo) so sánh dữ liệu thô (`tho`) với dữ liệu đã trừ trung bình và chia cho độ lệch chuẩn
(`zscore`). **Tỉ số lớn hơn 1 nghĩa là z-score giúp giảm số vòng hoặc thời gian tối ưu.**
Hàng trên biểu diễn số vòng, hàng dưới biểu diễn thời gian. Tam giác rỗng đánh dấu cận dưới.

Bảng dưới trích [khoang_tin_cay.csv](results/khoang_tin_cay.csv) ở cấu hình gốc gồm
2 000 mẫu và 50 đặc trưng với tỉ lệ thang đo 100. Tương quan, độ thưa và lệch tâm đều
bằng 0. Nhóm ghép các lượt chạy cùng hạt giống, tính trung bình nhân của các tỉ số
`tho/zscore` và lập khoảng tin cậy 95% trên thang log rồi đổi về thang tỉ số (ngoặc vuông).

| Mô hình | Thuật toán | Số vòng (`tho/zscore`) | Thời gian (`tho/zscore`) |
|---|---|---:|---:|
| Tuyến tính | GD | ≥ 1 434,47× | ≥ 994,61× |
| Tuyến tính | Nesterov | 163,33× [136,68–195,17] | 120,60× [71,53–203,35] |
| Tuyến tính | L-BFGS | 78,12× [66,25–92,10] | 37,54× [33,73–41,78] |
| Tuyến tính | Adam | 1,90× [1,04–3,49] | 1,94× [1,14–3,29] |
| Logistic | GD | ≥ 616,42× | ≥ 601,07× |
| Logistic | Nesterov | 110,88× [87,65–140,26] | 105,34× [81,07–136,88] |
| Logistic | L-BFGS | 62,02× [58,04–66,26] | 40,41× [34,50–47,34] |
| Logistic | Adam | 1,83× [0,91–3,66] | 1,77× [0,83–3,77] |

- **GD** trên dữ liệu thô chạm trần 10 000 vòng ở cả 5 hạt của mỗi mô hình, trong khi
  `zscore` đạt ngưỡng độ hụt tương đối `1e-6`. Nhóm dùng số vòng và thời gian đến khi
  chạm trần để tính cận dưới (≥). Không có cặp nào cùng hội tụ để tính khoảng tin cậy.
- **Adam trên logistic** có cả hai khoảng tin cậy chứa 1. Với 5 hạt, chưa đủ bằng chứng
  kết luận z-score giúp giảm số vòng hay thời gian ở cấu hình này.
- **Dữ liệu thưa 99%.** Trên bài tuyến tính với Adam, tỉ số `zscore/tho` của thời gian
  mỗi lần tính gradient tăng từ 0,52× ở 2 000 mẫu lên 6,09× ở 80 000 mẫu. Trừ trung bình
  làm ma trận trở nên dày. Trạng thái `co_gian` chỉ chia cho độ lệch chuẩn nên giữ được
  cấu trúc thưa CSR. Xem [chi_phi.csv](results/chi_phi.csv) và [mục 4 của báo cáo](report/Nhom11_BaoCao.pdf).

## Hạn chế đã biết

- **Dữ liệu và số hạt giống.** Nhóm dùng dữ liệu tổng hợp với 5 hạt giống cho mỗi cấu hình.
  Khoảng tin cậy có thể rộng, nhất là khi ít cặp cùng hội tụ.
- **Trần số vòng.** Trong [lưới chính](results/chi_tiet_luoi.csv), 208/1 320 lượt chạm
  trần, riêng GD trên dữ liệu thô là 90/110 lượt. Ở tương quan 0,99, GD chạm trần
  trên cả `tho` và `zscore` ở mọi hạt của cả hai mô hình nên không xác định được cận dưới.
- **Tham số thuật toán.** Với logistic, Nesterov dùng `μ` ước lượng tại nghiệm đối chứng.
  Ước lượng này chỉ có ý nghĩa cục bộ. Adam dùng bước học dò riêng theo trạng thái trên
  một hạt khác với các hạt đánh giá.
- **Đo chi phí.** Nhóm đo thời gian tối ưu trên một máy, chưa tính chuẩn hoá và dò bước học.
  L-BFGS có thể dừng trước số vòng dự kiến khi đo chi phí. Bộ nhớ đỉnh đo riêng bằng
  `tracemalloc` ở hạt 0, tối đa 50 vòng, chưa bao gồm dữ liệu đầu vào.
