# Phân việc — Nhóm 11, đề tài B2

Kho hiện chỉ có **khung**: cấu trúc thư mục, `config.yaml`, đọc cấu hình, bộ dừng chung
(`BoDung`), hàm chạy một lần đo (`chay_mot_lan`) và vòng lặp lưới chính (`chay_luoi_chinh`).
Mọi phần còn lại là hàm rỗng có chữ ký, docstring mô tả yêu cầu, và dòng `TODO(<tên>)`.
Tìm phần của mình: `git grep "TODO(Thong)"`, `TODO(Tuan)`, `TODO(Thien)`, `TODO(Thang)`.
Ai muốn sửa khung chung (chữ ký hàm, `BoDung`, `chay_luoi_chinh`) thì báo cả nhóm trước,
vì phần của người khác dựa vào đó.
Theo mục 1.5 của đề, mỗi người chịu trách nhiệm chính về phương án của mình: chạy nó, đo nó,
và trả lời về nó khi bảo vệ (câu hỏi 6.8.1). Vì vậy mỗi người phải đọc và hiểu **từng dòng**
trong các tệp mình phụ trách.

Quy trình Git: mỗi người làm trên nhánh của mình (`thong/...`, `tuan/...`, `thien/...`,
`thang/...`), mở Pull Request vào `main`, và cần ít nhất một người khác duyệt trước khi gộp.
Không ai sửa `report/du_doan.md` sau khi đã chốt.

## Việc chung — hạn tuần 8

- [ ] Cả nhóm đọc và sửa `report/du_doan.md`, chốt **trước khi xem bất kỳ số liệu nào** trong `results/`.
- [ ] Chốt `report/phan_cong.md`.

## Trần Ngọc Thông (`SharkNguuu`) — Hạ gradient · sinh dữ liệu · số điều kiện κ

Tệp: `src/b2/sinh_du_lieu.py`, `src/b2/thuat_toan.py::gd`, `src/b2/bai_toan.py` (Hessian, κ, L).

- [ ] Kiểm chứng sinh dữ liệu: bốn đặc tính đo lại (`*_do` trong `chi_tiet_luoi.csv`) khớp mức danh nghĩa. Lập bảng.
- [ ] Kiểm chứng GD: số vòng so với κ·ln(1e6) (lý thuyết), vẽ số vòng theo κ trên thang log.
- [ ] Giải thích κ_thô ∝ (tỉ lệ thang đo)² và vì sao z-score không khử được tương quan (D1.1–D1.3).
- [ ] Viết báo cáo mục 1 và mục 3.

## Đồng Thanh Tuấn (`thanhtuanst251006`) — Nesterov · nghiệm đối chứng · kiểm thử

Tệp: `src/b2/thuat_toan.py::nesterov`, `src/b2/bai_toan.py::nghiem_doi_chung`, `tests/`.

- [ ] Kiểm chứng Nesterov: số vòng ∝ √κ, và so tốc độ quan sát với (1 − 1/√κ)^k.
- [ ] Logistic: μ lấy từ Hessian tại w* chỉ là ước lượng cục bộ. Thử thêm một cách chọn μ khác và báo ảnh hưởng.
- [ ] **Tách nguồn sai số (T3):** đo sai số của chính w\* (gradient tại w\*, so lstsq với trust-exact), sai số tối ưu f − f*, và sàn epsilon máy. Lập bảng ba nguồn.
- [ ] Giữ `pytest -q` sạch. Thêm kiểm thử nếu sửa mã.
- [ ] Viết báo cáo mục 2 và mục 6 (bảng quyết định ≥ 4 dòng, thí nghiệm nghịch dữ liệu thưa).

## Lương Trọng Thiên (`leduythanhbdc-gif`) — Adam · khoảng tin cậy

Tệp: `src/b2/thuat_toan.py::adam`, `src/b2/do_dac.py::do_buoc_hoc_adam`, `src/b2/thong_ke.py`, `thi_nghiem.kiem_tra_do_phu`.

- [ ] Kiểm chứng Adam ít nhạy thang đo nhưng nhạy tương quan và lệch tâm (D2.3). Giải thích bằng tiền điều kiện đường chéo.
- [ ] Đo ảnh hưởng của ε trong mẫu số, và trường hợp Adam không chạm được 1e-6 với bước cố định.
- [ ] Khoảng tin cậy: nêu giả định, đọc `do_phu.csv`, nêu hoàn cảnh khoảng không còn đáng tin.
- [ ] Viết báo cáo mục 5 (bảng ưu nhược điểm, mỗi ô có số liệu) và mục 7.

## Vũ Văn Thắng (`vutinh488-lgtm`) — L-BFGS · chi phí · run_all

Tệp: `src/b2/thuat_toan.py::lbfgs`, `src/b2/thi_nghiem.py::chay_chi_phi`, `scripts/run_all.py`, `README.md`.

- [ ] Kiểm chứng L-BFGS: ảnh hưởng của số cặp lịch sử m. Vì sao chuẩn hoá vẫn giúp L-BFGS (γI vô hướng, m < d)?
- [ ] Chi phí: bậc O(nd) lý thuyết so với độ dốc log–log đo được; giải thích chênh lệch. Có thể cần n lớn hơn.
- [ ] Đảm bảo `run_all.py` < 15 phút. Chạy hai lần và so `ket_qua.csv` (trừ thời gian, bộ nhớ). Điền thời gian vào README.
- [ ] Viết báo cáo mục 4 và mục 8 (đối chiếu từng dự đoán trong `du_doan.md`).

## Mốc

| Tuần | Việc | Ai |
|---|---|---|
| 8 | Nộp `du_doan.md` | cả nhóm |
| 10 | Báo cáo tiến độ 15 phút, có số liệu bước 3–4 | mỗi người phần mình |
| 12 | Buổi thực hành cuối, mang mã chạy được | cả nhóm |
| 13 | Nộp `Nhom11_B2.zip` (mã, báo cáo .md + .pdf, results/) | Thắng gom |
| 14–15 | Bảo vệ: mỗi người trình bày phương án mình | cả nhóm |
