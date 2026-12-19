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
cùng với mã dùng thư viện đó.

## Cách chạy

```
python scripts/run_all.py --config config.yaml   # sinh lại toàn bộ results/
pytest -q                                        # kiểm thử
```

`config_thu_nhanh.yaml` là cấu hình nhỏ, ghi vào `results_thu_nhanh/`.
Cấu hình này chỉ dùng để thử mã, không dùng cho báo cáo.

## Thời gian chạy đã đo

Đo thực tế qua 2 lần chạy liên tiếp (1 luồng BLAS, Python 3.13.17, Windows; giới hạn đề: 15 phút cho `run_all.py`, 3 phút cho `pytest -q`):

| Lệnh | Thời gian | Máy |
|---|---|---|
| `python scripts/run_all.py --config config.yaml` | 509,2 s (~8,5 phút, bản đầy đủ gồm mở rộng thưa `n = 20k, 80k`) | AMD Ryzen 5 7535HS (CPU, 1 luồng BLAS) |
| `pytest -q` | 10,7 s (63 kiểm thử) | AMD Ryzen 5 7535HS (CPU) |

## Thư viện và phiên bản dùng cho phần thuật toán

<!-- TODO(Thắng, mỗi người bổ sung phần mình): ghi rõ hàm thư viện và phiên bản dùng cho từng
thuật toán và cho nghiệm đối chứng (đề mục 5.1). -->

- **L-BFGS** (Vũ Văn Thắng): dùng `scipy.optimize.minimize(..., method="L-BFGS-B")`, `scipy==1.18.1`, tắt `ftol`/`gtol` nội bộ (`ftol=0.0`, `gtol=0.0`), dừng bằng bộ dừng chung `BoDung` qua `callback` (`StopIteration`).

## Cấu trúc

```
config.yaml           mọi tham số và hạt giống
scripts/run_all.py    điểm vào duy nhất
src/b2/               sinh dữ liệu, bài toán, thuật toán, đo đạc, thống kê, vẽ hình
tests/                pytest
results/              sinh lại hoàn toàn bởi run_all.py; không sửa tay
report/               báo cáo, du_doan.md, phan_cong.md
```

Các tệp trong `results/`:
- `ket_qua.csv`: 7 cột bắt buộc, mỗi dòng một lần đo.
- `chi_tiet_luoi.csv`: thêm κ, L, μ, đặc tính đo lại, số lần tính f và gradient.
- `khoang_tin_cay.csv`, `chi_phi.csv`, `do_doc_log_log.csv`, `do_phu.csv`.
- Các hình `h1`…`h5`.
- `nhat_ky.log`.

## Tính xác định

Mọi nguồn ngẫu nhiên đi qua `hat_giong_goc` trong `config.yaml`. `run_all.py` đặt BLAS về một
luồng để thứ tự cộng cố định. Hai lần chạy cho `ket_qua.csv` giống nhau ở mọi cột, trừ
`thoi_gian_s` và `bo_nho_byte`.

## Kết quả chính

_Điền sau khi chạy: hình `results/h3_ket_qua_chinh_ti_so.png` và các con số trích từ
`results/khoang_tin_cay.csv`._

## Hạn chế đã biết

<!-- TODO(cả nhóm): điền sau khi có số liệu. -->
