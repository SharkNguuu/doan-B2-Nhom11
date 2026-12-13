# Dự đoán trước khi chạy — Đề tài B2: Chuẩn hoá đặc trưng đổi điều gì

> **NHÁP — nhóm phải đọc, sửa và chốt trước khi xem bất kỳ số liệu nào.**
> Sau khi nộp (tuần 8) tệp này không được sửa. Mục 8 của báo cáo sẽ đối chiếu từng dự đoán
> dưới đây với số liệu và giải thích dự đoán nào sai, vì sao. Mỗi dự đoán viết sao cho có thể
> sai: có con số, có ngưỡng, có điều kiện.
>
> Ngày chốt: ____/12/2026 · Người chốt: ____________

## 0. Thiết lập dùng để dự đoán

- n = 2000, d = 50, phạt L2 λ = 1e-4 trên hệ số gốc, có hệ số chặn không phạt.
- Cấu hình gốc: tỉ lệ thang đo 100, tương quan 0, độ thưa 0, lệch tâm 0.
- Tiêu chuẩn dừng: độ hụt tương đối (f(w_k) − f*)/(f(w_0) − f*) ≤ 1e-6, trần 10 000 vòng.
- Để đi từ 1 xuống 1e-6 cần giảm ln(1e6) ≈ 14 lần theo thang e.

## 1. Số điều kiện κ

**D1.1 — Thang đo, dữ liệu thô.** Hessian tuyến tính là XᵀX/n + λD. Đặc trưng có độ lệch chuẩn
σ_j góp vào đường chéo một lượng σ_j². Vì vậy κ_thô xấp xỉ (tỉ lệ thang đo)² nhân một hằng số
cỡ 1–10:

| Tỉ lệ thang đo | 1 | 10 | 100 | 1000 |
|---|---|---|---|---|
| κ_thô dự đoán (cỡ) | 1–10 | 10²–10³ | 10⁴–10⁵ | 10⁶–10⁷ |

**D1.2 — Thang đo, sau z-score.** κ_zscore gần như không đổi theo tỉ lệ thang đo, ở mức 1–10.
Logistic tại w* cũng có dạng tương tự, chỉ khác hằng số do trọng số p(1 − p).

**D1.3 — Tương quan.** Với ma trận tương quan đều ρ, tỉ số trị riêng lớn nhất/nhỏ nhất là
(1 + (d − 1)ρ)/(1 − ρ). Z-score **không** khử được phần này. Dự đoán κ_zscore:
ρ = 0,5 → khoảng 50; ρ = 0,9 → khoảng 450; ρ = 0,99 → khoảng 5 000.
Với dữ liệu thô, κ là tích của hai hiệu ứng: thang đo và tương quan.

**D1.4 — Lệch tâm.** Khi có hệ số chặn, đặc trưng có trung bình khác 0 tương quan với cột hằng
số 1. κ_thô vì thế tăng theo cỡ (1 + lệch_tâm²). Z-score khử phần này vì có trừ trung bình.
Biến thể "co_gian" (chỉ chia σ, không trừ tâm) thì không khử được.

## 2. Số vòng lặp theo thuật toán

**D2.1 — Hạ gradient (Thông).** Số vòng xấp xỉ κ · ln(1e6). Ở dữ liệu thô với tỉ lệ thang đo
≥ 100, GD **chạm trần 10 000 vòng** ở mọi hạt giống. Sau z-score, GD cần dưới 100 vòng. Tỉ số
vòng thô/zscore ≥ 100× (chỉ là cận dưới vì có trần).

**D2.2 — Nesterov (Tuấn).** Trên bài toán bậc hai với μ, L chính xác, đặt κ = L/μ và
q = 1 − 1/√κ. Sau giai đoạn đầu, dự đoán độ dốc của log độ hụt theo số vòng xấp xỉ ln(q),
nên số vòng để đạt 1e-6 gần với ln(1e-6)/ln(q), và tăng theo √κ khi κ lớn.
- Với κ = 100, dự đoán khoảng 131 vòng; với κ = 1000, khoảng 436 vòng. Khi κ = 1, bước
  gradient đầu tiên tới nghiệm đúng.
- Thang đo 100 ở dữ liệu thô: κ cỡ 1e4–1e5, nên khoảng 1 400–4 400 vòng, trước trần.
- Thang đo 1000: κ cỡ 1e6–1e7, nên cần khoảng 13 800–43 700 vòng; các lần chạy sẽ chạm
  trần 10 000. Số vòng bị chặn trần phải được hiểu là cận dưới, không phải số vòng hội tụ.
- Trước khi chạm trần, tỉ số vòng thô/z-score xấp xỉ √(κ_thô/κ_zscore), nhỏ hơn GD khoảng
  căn bậc hai lần.

Nesterov hưởng lợi từ chuẩn hoá ít hơn GD (tính theo tỉ số), nhưng vẫn nhiều.

**D2.3 — Adam (Thiên).** Adam chia bước theo √v_j của từng toạ độ, tức là một tiền điều kiện
đường chéo. Thang đo của đặc trưng là một co giãn đường chéo, nên:
- Họ **thang đo**: tỉ số vòng thô/zscore của Adam nằm trong khoảng 0,5–3×. Đây là thuật toán
  **ít bị ảnh hưởng nhất** trong bốn thuật toán.
- Họ **tương quan**: Adam không xoay được trục, nên số vòng tăng theo ρ ở cả hai trạng thái. Ở
  ρ = 0,99, Adam chậm hơn L-BFGS ít nhất 10×.
- Họ **lệch tâm**: Adam chịu thiệt ở dữ liệu thô. Tương quan với cột chặn là ngoài đường chéo,
  nên tỉ số thô/zscore > 3 khi lệch tâm = 10.
- Với bước học cố định, Adam dao động quanh nghiệm. Dự đoán Adam cần ≥ 100 vòng ngay cả khi
  κ nhỏ, nên ở dữ liệu đã chuẩn hoá tốt Adam **chậm nhất** trong bốn thuật toán.

**D2.4 — L-BFGS (Thắng).** Ma trận khởi tạo là γI vô hướng, và chỉ nhớ m = 10 cặp (s, y) trong
khi chiều là 51. Vì vậy L-BFGS không tự tiền điều kiện hết 50 thang đo khác nhau. Dự đoán:
- L-BFGS nhạy với thang đo, nhưng ít hơn GD và Nesterov.
- Tỉ số vòng thô/zscore cỡ 10–100× ở thang đo 100–1000.
- Ở dữ liệu đã chuẩn hoá, L-BFGS cần ít vòng nhất (< 20).

**D2.5 — Xếp hạng độ nhạy với chuẩn hoá** (tỉ số vòng thô/zscore, họ thang đo, mức 100):
GD > Nesterov > L-BFGS > Adam.

## 3. Thời gian chạy và chi phí

**D3.1 — Chi phí mỗi vòng.** Mỗi vòng của GD và Adam tốn 1 lần gradient, Nesterov tốn 1
gradient và 1 lần tính f. L-BFGS tốn khoảng 1–2 lần tính f và gradient do tìm theo đường, cộng
O(md) cho vòng lặp hai lượt. Dự đoán thời gian mỗi vòng của L-BFGS gấp 2–5 lần GD ở n = 2000,
vì lớp gọi SciPy cũng tốn thời gian. Kết luận từ số vòng và kết luận từ thời gian thực trùng
nhau về thứ tự, trừ hai cặp: L-BFGS so với Nesterov ở dữ liệu chuẩn hoá, và dữ liệu thưa (D4).

**D3.2 — Độ dốc log–log theo n.** Lý thuyết là O(nd) mỗi vòng, tức độ dốc 1. Ở n = 1 000–8 000,
chi phí cố định của Python và của mỗi lần gọi hàm vẫn đáng kể. Dự đoán độ dốc đo được
**0,6–0,9**, và tăng dần về 1 khi n lớn.

**D3.3 — Bộ nhớ đỉnh.** GD, Nesterov và Adam là O(n + d). L-BFGS là O(n + md). Ở d = 50 và
m = 10, phần lịch sử chỉ cỡ vài KB, nên chênh lệch bộ nhớ giữa bốn thuật toán dưới 2×.

## 4. Thí nghiệm nghịch: dữ liệu thưa

**D4.1.** Ở độ thưa 0,99, dữ liệu thô được lưu dạng CSR. Z-score trừ trung bình nên ma trận
thành dày đặc, số phần tử khác 0 tăng khoảng 100×. Dự đoán:
- Thời gian mỗi vòng ở trạng thái zscore gấp **≥ 5×** trạng thái thô.
- Với Adam (vốn ít hưởng lợi về số vòng, D2.3), chuẩn hoá z-score làm **tổng thời gian thực
  tăng**, tức tỉ số thời gian thô/zscore < 1.

Đây là trường hợp lựa chọn mặc định "luôn chuẩn hoá z-score" là lựa chọn sai.

**D4.2.** Rủi ro của dự đoán: ở n = 2000, d = 50, phép nhân ma trận dày chỉ mất vài chục µs,
ngang với chi phí cố định. Hiệu ứng có thể không thấy ở cỡ gốc mà chỉ thấy rõ ở n lớn trong
thí nghiệm chi phí.

## 5. Hồi quy logistic so với tuyến tính

**D5.1.** Mọi kết luận ở mục 2 giữ nguyên về chiều với logistic. Tỉ số thô/zscore của logistic
nhỏ hơn tuyến tính một chút, vì κ tại w* bị nhân trọng số p(1 − p) ≤ 1/4, mà trọng số này không
phụ thuộc thang đo.

**D5.2 — Chọn μ cho Nesterov logistic (Tuấn).** Với khởi tạo gần 0 theo cấu hình (độ lệch
chuẩn 0,1), xác suất dự đoán ban đầu gần 0,5 nên trọng số Hessian p(1 − p) gần cực đại 0,25.
Tại nghiệm, các trọng số này thường nhỏ hơn. Dự đoán μ từ Hessian tại khởi tạo lớn hơn μ tại
nghiệm trong ít nhất 4/5 hạt giống. Vì β = (1 − √(μ/L))/(1 + √(μ/L)), cách chọn μ tại nghiệm
sẽ cho β lớn hơn và số vòng trung vị không nhiều hơn cách chọn tại khởi tạo; nếu tỉ số hai μ
trung vị đạt ít nhất 2, dự đoán cách chọn tại nghiệm cần ít hơn ít nhất 20% số vòng. Cả hai
cách chọn dự kiến đạt ngưỡng 1e-6 trước 10 000 vòng. Đây là giả thuyết thực nghiệm: μ tại
nghiệm là ước lượng cục bộ, không phải hằng số lồi mạnh toàn cục.

## 6. Bất định

**D6.1.** Với 5 hạt giống, khoảng tin cậy 95% của log tỉ số vòng có nửa độ rộng dưới 0,2
(tức tỉ số ±20%) cho GD và Nesterov. Riêng Adam, dự đoán khoảng rộng hơn vì bước học được
chọn rời rạc trên lưới.

**D6.2.** Kiểm tra độ phủ (GD, tuyến tính, thang đo 10): độ phủ thực nghiệm nằm trong
0,85–1,0, gần mức danh nghĩa 0,95. Nếu log tỉ số có đuôi nặng thì độ phủ sẽ thấp hơn.

**D6.3 — Ba nguồn sai số của Nesterov (Tuấn).** Với mọi lần chạy được ghi nhận là hội tụ,
độ hụt tại điểm dừng dự kiến không quá 1e-6 lần độ hụt ban đầu; lần chạm trần được báo riêng,
không tính là đã đạt ngưỡng. Chuẩn gradient của nghiệm logistic đối chứng dự kiến không quá
1e-10 (gtol cấu hình 1e-12 và kiểm tra hậu nghiệm tối đa 1e-10). Riêng tuyến tính, dự đoán
chuẩn gradient cũng dưới 1e-10 ở các cấu hình có κ ≤ 1e5; ở κ lớn hơn sai khác do điều kiện
số có thể tăng. Sàn ước lượng ε_float64·κ nằm khoảng 2,2e-12–2,2e-9 khi κ từ 1e4 đến 1e7;
ở đầu trên nó cùng cỡ hoặc lớn hơn ngưỡng âm 1e-9 của bộ dừng. Đây là thang tham chiếu
do làm tròn, không phải sai số thực đo được. Bảng T3 sẽ giữ riêng chuẩn gradient nghiệm đối
chứng, độ hụt tối ưu tại điểm dừng và sàn máy; không cộng ba đại lượng khác đơn vị thành một.

## 7. Bảng quyết định dự kiến (sẽ thay bằng số liệu thật)

| Đặc tính đo được | Dự đoán chọn | Lý do cơ chế |
|---|---|---|
| Tỉ lệ thang đo ≥ 100, dữ liệu dày | Chuẩn hoá z-score, rồi dùng L-BFGS | κ giảm theo (tỉ lệ)², L-BFGS ít vòng nhất khi κ nhỏ |
| Tương quan trung bình ≥ 0,9 | L-BFGS (chuẩn hoá chỉ giúp một phần) | Z-score không khử tương quan; Adam không xoay trục |
| Độ thưa ≥ 0,99 | Không trừ tâm; giữ CSR, chỉ co giãn hoặc dùng Adam trên dữ liệu thô | Trừ tâm làm dày ma trận, chi phí mỗi vòng tăng mạnh |
| Lệch tâm |μ|/σ ≥ 3 | Bắt buộc trừ tâm (z-score), co giãn thôi là không đủ | Lệch tâm tạo tương quan với cột chặn |
| Bước học không muốn dò, thang đo lệch nhiều | Adam | Tiền điều kiện đường chéo miễn phí, ít nhạy thang đo |
