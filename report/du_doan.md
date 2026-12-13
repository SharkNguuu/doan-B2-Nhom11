# Dự đoán trước khi chạy — Đề tài B2: Chuẩn hoá đặc trưng đổi điều gì

> Ngày chốt: ____/12/2026 · Người chốt: ____________

## 0. Thiết lập (lấy từ `config.yaml`, không phải dự đoán)

- n = 2000 mẫu, d = 50 đặc trưng; phạt L2 λ = 1e-4 trên hệ số gốc; hệ số chặn không phạt.
- Cấu hình gốc: tỉ lệ thang đo 100, tương quan 0, độ thưa 0, lệch tâm 0. Mỗi họ dữ liệu đổi
  một đặc tính:
  - tỉ lệ thang đo ∈ {1, 10, 100, 1000}
  - tương quan ∈ {0; 0,5; 0,9; 0,99}
  - độ thưa ∈ {0; 0,9; 0,99}
  - lệch tâm ∈ {0, 1, 10}
- Hai trạng thái: dữ liệu thô và z-score. Hai mô hình: tuyến tính và logistic.
- Dừng khi độ hụt tương đối (f(w_k) − f*)/(f(w_0) − f*) ≤ 1e-6, hoặc chạm trần 10 000 vòng.
- 5 hạt giống mỗi cấu hình. Adam dò bước học trên lưới {1e-3, 1e-2, 1e-1, 1}. L-BFGS nhớ m = 10 cặp.
- Dữ liệu thưa được lưu dạng CSR ở trạng thái thô. Z-score trừ trung bình nên ma trận thành dày.

## 1. Công thức gợi ý (lý thuyết chuẩn)

- Hessian tuyến tính: H = AᵀA/n + λD, với A = [X, 1]. Đặc trưng có độ lệch chuẩn σ_j góp
  vào đường chéo khoảng σ_j². Số điều kiện κ = λ_max / λ_min.
- Ma trận tương quan đều ρ cỡ d×d có trị riêng 1 + (d − 1)ρ (một lần) và 1 − ρ (d − 1 lần).
- Hạ gradient bước 1/L trên hàm lồi mạnh: số vòng để giảm độ hụt đi ε lần ≈ κ · ln(1/ε).
- Nesterov với hệ số động lượng đúng: số vòng ≈ √κ · ln(1/ε).
- Adam: chia bước theo √v_j của từng toạ độ. Đây là một tiền điều kiện **đường chéo**.
- L-BFGS: xấp xỉ nghịch đảo Hessian từ m cặp (s, y) gần nhất, khởi tạo γI vô hướng.
- Chi phí mỗi vòng: một phép nhân ma trận–vector là O(nd) với ma trận dày, O(nnz) với CSR.
  L-BFGS thêm O(md) cho vòng lặp hai lượt, cộng các lần tính f/gradient khi tìm theo đường.

## 2. Số điều kiện κ — Thông

**D2.1.** κ ở dữ liệu thô theo tỉ lệ thang đo (tuyến tính). Điền cỡ (lũy thừa của 10):

| Tỉ lệ thang đo | 1 | 10 | 100 | 1000 |
|---|---|---|---|---|
| κ_thô | | | | |
| κ_zscore | | | | |

Lý do: ____________________________________________

**D2.2.** κ_zscore theo tương quan ρ (z-score có khử được tương quan không?):

| ρ | 0 | 0,5 | 0,9 | 0,99 |
|---|---|---|---|---|
| κ_zscore | | | | |

Lý do: ____________________________________________

**D2.3.** Lệch tâm làm κ_thô thay đổi thế nào, và z-score có sửa được không? ____________

**D2.4.** Hạ gradient: ở mức thang đo nào thì GD ở dữ liệu thô **chạm trần** 10 000 vòng? Sau
z-score, GD cần khoảng bao nhiêu vòng? ____________

## 3. Nesterov — Tuấn

**D3.1.** Số vòng của Nesterov ở dữ liệu thô, thang đo 100 và 1000: khoảng bao nhiêu? Có chạm
trần không? ____________

**D3.2.** Tỉ số vòng thô/zscore của Nesterov so với của GD: lớn hơn, nhỏ hơn, hay xấp xỉ? Theo
quan hệ nào (vd. căn bậc hai)? ____________

**D3.3.** Ở logistic, μ lấy từ Hessian tại w* chỉ là ước lượng cục bộ. Dự đoán ảnh hưởng tới
Nesterov: ____________

## 4. Adam — Thiên

**D4.1.** Họ **thang đo**: tỉ số vòng thô/zscore của Adam nằm trong khoảng nào? Adam nhạy hơn hay
kém nhạy hơn GD? Vì sao (gợi ý: tiền điều kiện đường chéo)? ____________

**D4.2.** Họ **tương quan**: số vòng của Adam thay đổi thế nào khi ρ tăng, ở cả hai trạng thái?
____________

**D4.3.** Họ **lệch tâm**: Adam ở dữ liệu thô có bị ảnh hưởng không? Vì sao? ____________

**D4.4.** Với bước học cố định, Adam có chạm được độ hụt 1e-6 không? Ở dữ liệu đã chuẩn hoá,
Adam xếp thứ mấy trong bốn thuật toán về số vòng? ____________

**D4.5.** Bước học được chọn trên lưới ở dữ liệu thô và z-score có giống nhau không? ____________

## 5. L-BFGS và chi phí — Thắng

**D5.1.** L-BFGS nhạy với chuẩn hoá ở mức nào so với GD và Adam? Tỉ số vòng thô/zscore khoảng
bao nhiêu ở thang đo 100? Gợi ý: m = 10 < d = 51. ____________

**D5.2.** Thời gian **mỗi vòng** của L-BFGS gấp bao nhiêu lần GD ở n = 2000? ____________

**D5.3.** Độ dốc log–log của thời gian mỗi vòng theo n (n = 1000 … 8000): lý thuyết là 1. Đo được
sẽ bằng bao nhiêu, và vì sao có thể lệch? ____________

**D5.4.** Bộ nhớ đỉnh giữa bốn thuật toán chênh nhau bao nhiêu lần? ____________

## 6. Thí nghiệm nghịch: dữ liệu thưa — Thắng (D6.1), Thông (D6.2, D6.3)

**D6.1 (Thắng — đo thời gian).** Ở độ thưa 0,99, thời gian mỗi vòng ở trạng thái z-score gấp bao nhiêu lần trạng thái thô
(CSR)? ____________

**D6.2 (Thông — sinh dữ liệu thưa, CSR).** Có thuật toán nào mà chuẩn hoá z-score làm **tổng thời gian thực tăng** (tỉ số thời gian
thô/zscore < 1) không? Thuật toán nào, và vì sao? ____________

**D6.3 (Thông).** Rủi ro: ở n = 2000, hiệu ứng này có đủ lớn để thấy không? ____________

## 7. So với logistic và bất định — Tuấn (D7.1), Thiên (D7.2, D7.3)

**D7.1 (Tuấn — hàm mục tiêu logistic).** Các kết luận ở mục 2–5 có giữ nguyên chiều với logistic không? Tỉ số thô/zscore lớn hơn
hay nhỏ hơn tuyến tính? ____________

**D7.2 (Thiên).** Với 5 hạt giống, nửa độ rộng khoảng tin cậy 95% của log tỉ số vòng khoảng bao nhiêu?
Thuật toán nào có khoảng rộng nhất? ____________

**D7.3 (Thiên).** Kiểm tra độ phủ của khoảng tin cậy (40 lần dựng lại, mức danh nghĩa 0,95): độ phủ thực
nghiệm khoảng bao nhiêu? ____________

## 8. Xếp hạng và bảng quyết định dự kiến — Tuấn (D8.1), mỗi người một dòng D8.2

**D8.1 (Tuấn — tổng hợp từ mục 2–5 sau khi mọi người điền xong).** Xếp hạng độ nhạy với chuẩn hoá (tỉ số vòng thô/zscore, họ thang đo, mức 100), từ nhạy
nhất tới ít nhạy nhất: ____ > ____ > ____ > ____

**D8.2.** Bảng quyết định dự kiến (ít nhất 4 dòng; đề yêu cầu có ít nhất một dòng mà "lựa chọn
mặc định phổ biến" là sai):

| Đặc tính đo được (ngưỡng) | Người điền | Dự đoán nên chọn | Lý do cơ chế |
|---|---|---|---|
| Tỉ lệ thang đo ≥ ____ | Thông | | |
| Tương quan trung bình ≥ ____ | Thiên | | |
| Độ thưa ≥ ____ | Thắng | | |
| Lệch tâm \|μ\|/σ ≥ ____ | Tuấn | | |

Ít nhất một dòng phải là trường hợp **"lựa chọn mặc định là sai"** (vd. chuẩn hoá z-score theo
thói quen nhưng lại thiệt). Cả nhóm chọn dòng đó khi họp chốt.

## Phân công điền (tóm tắt)

| Người | Câu |
|---|---|
| Thông | D2.1–D2.4, D6.2, D6.3, dòng "tỉ lệ thang đo" của D8.2 |
| Tuấn | D3.1–D3.3, D7.1, D8.1, dòng "lệch tâm" của D8.2 |
| Thiên | D4.1–D4.5, D7.2, D7.3, dòng "tương quan" của D8.2 |
| Thắng | D5.1–D5.4, D6.1, dòng "độ thưa" của D8.2 |

Họp chốt: cả nhóm đọc chéo toàn bộ, thống nhất D8.1 và chọn dòng "mặc định sai" ở D8.2.
