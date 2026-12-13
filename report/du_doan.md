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

**D2.2 — Nesterov (Tuấn).** Số vòng xấp xỉ √κ · ln(1e6).
- Thang đo 100 ở dữ liệu thô: √κ cỡ 100–300, nên khoảng 1 500–4 000 vòng, hội tụ trước trần.
- Thang đo 1000: chạm trần.
- Tỉ số thô/zscore xấp xỉ √(κ_thô/κ_zscore), tức nhỏ hơn GD khoảng căn bậc hai lần.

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

**D2.4 — L-BFGS.** L-BFGS khởi tạo xấp xỉ Hessian ngược bằng ma trận vô hướng γI và chỉ
lưu m = 10 cặp lịch sử (s, y) trong không gian d + 1 = 51 chiều, nên mỗi bước chỉ hiệu chỉnh γI
bằng một ma trận hạng thấp (hạng tối đa 2m = 20 < 51), hạn chế khả năng điều chỉnh đồng thời
toàn bộ phổ độ cong.
- **Họ thang đo:** 50 độ lệch chuẩn trải liên tục theo thang log từ 1 tới S tạo phổ trị riêng rộng
  mà hiệu chỉnh hạng thấp với m = 10 không bao phủ hết. Dự đoán L-BFGS nhạy với thang đo nhưng ít
  hơn GD và Nesterov:
  - Trạng thái `zscore` (κ cỡ 1–3): L-BFGS cần ít vòng nhất trong bốn thuật toán, **< 20 vòng**
    cho hồi quy tuyến tính và **< 30 vòng** cho hồi quy logistic (do Hessian logistic đổi theo
    điểm lặp).
  - Trạng thái `tho`: tỉ số vòng thô/zscore dự đoán cỡ **5–30×** ở thang đo 100 và **20–150×**
    ở thang đo 1 000 (hội tụ trước trần 10 000 vòng ở mức 100).
- **Họ tương quan:** Ở trạng thái `zscore`, ma trận tương quan đều lý tưởng có 1 trị riêng trội cỡ
  1 + (d − 1)ρ và 49 trị riêng gom cụm quanh 1 − ρ (cộng cột hệ số chặn), nên hiệu chỉnh hạng thấp
  với m = 10 đủ nén phần lớn phổ. Dự đoán ở `zscore` với ρ = 0,99 (dù κ ≈ 5 000), L-BFGS trên
  **hồi quy tuyến tính** vẫn hội tụ **< 30 vòng**; trên **hồi quy logistic**, trọng số p_i(1 − p_i)
  khác nhau theo mẫu và đổi dọc đường đi làm cụm trị riêng giãn rộng hơn nên số vòng có thể cao
  hơn tuyến tính (dự đoán vẫn **< 60 vòng**), nhưng cả hai đều nhanh hơn hẳn GD, Nesterov và Adam.
  Ở trạng thái `tho` (cấu hình gốc vẫn có thang đo 100), cụm trị riêng bị phá vỡ nên số vòng L-BFGS
  vẫn tăng mạnh so với `zscore`.
- **Họ lệch tâm:** Ở trạng thái `tho` với lệch tâm = 10, ghép cặp với cột hệ số chặn vừa làm
  λ_max tăng mạnh vừa đẩy λ_min giảm sâu (với d = 50 và thang đo 100, κ_thô tăng **hơn 10⁴ lần**
  so với lệch tâm = 0, lên cỡ 10⁸–10¹⁰), khiến số vòng L-BFGS ở `tho` tăng mạnh (hoặc gặp khó
  khăn số học), trong khi `zscore` khử hoàn toàn độ lệch và giữ nguyên **< 20 vòng** (tuyến tính).
- **Rủi ro thực thi:** Với SciPy `L-BFGS-B` khi κ rất lớn (`tho`, thang đo 1 000 hoặc lệch tâm 10),
  tìm theo đường cần nhiều lần tính `f_va_grad` mỗi vòng hơn (**1,2–2,5 lần/vòng** so với
  **~1,0–1,2 lần/vòng** ở `zscore`), và tìm theo đường nội bộ vẫn có nguy cơ dừng sớm do giới hạn
  `maxls` hoặc độ chính xác `float64` ngay cả khi đã đặt `ftol = 0`, `gtol = 0` và nâng trần
  `maxiter`, `maxfun`.

**D2.5 — Xếp hạng độ nhạy với chuẩn hoá** (tỉ số vòng thô/zscore, họ thang đo):
GD > Nesterov > L-BFGS > Adam.
- Tại mức thang đo 100, nếu GD chạm trần 10 000 vòng ở cả 5 hạt giống (D2.1) thì các cặp chạm trần
  bị loại khỏi khoảng tin cậy 95%; khi đó thứ hạng của GD tại mức 100 chỉ được xác nhận bằng **cận
  dưới bị kiểm duyệt** (trần / số vòng zscore), còn thứ hạng đầy đủ kèm khoảng tin cậy của cả bốn
  thuật toán được kiểm chứng tại **mức thang đo 10** (nơi cả bốn đều hội tụ trước trần).
- Ghi chú: ở họ tương quan trạng thái `zscore` (ρ = 0,99), thứ tự số vòng đảo về lợi thế rõ rệt
  của L-BFGS: L-BFGS < Nesterov < GD và Adam.

## 3. Thời gian chạy và chi phí

**D3.1 — Chi phí mỗi vòng và đối chiếu hai thước (số vòng vs thời gian thực).**
Tính theo số phép nhân ma trận–vector trong `BaiToan`: `f_va_grad` tốn 2 phép nhân (`X w` và
`Xᵀ r`), còn `f` tốn 1 phép nhân (`X w`).
- GD và Adam: 1 lần `f_va_grad` (2 phép nhân); Adam thêm cập nhật vector m_t, v_t cỡ d nên giả
  thuyết thực nghiệm thời gian mỗi vòng gấp **1,05–1,5×** GD ở n = 2 000, d = 50.
- Nesterov: 1 lần `f_va_grad` tại điểm ngoại suy y_k cộng 1 lần `f` tại θ_{k+1} cho bộ dừng chung
  (3 phép nhân), giả thuyết thời gian mỗi vòng gấp **1,2–1,8×** GD.
- L-BFGS: trung bình 1–2 lần `f_va_grad` do tìm theo đường, cộng O(md) cho vòng lặp hai lượt và
  chi phí lớp bao SciPy + `callback`. Giả thuyết ở n = 2 000, d = 50 (tuyến tính, dữ liệu dày),
  thời gian mỗi vòng của L-BFGS gấp **2–5×** GD.
- Logistic tốn thêm `expit` và `logaddexp` trên vector dài n, nên mỗi vòng chậm hơn tuyến tính
  khoảng **1,3–2,5×**, làm tỉ số thời gian/vòng của L-BFGS so với GD ở logistic nhỏ hơn tuyến tính
  một chút.
- Thứ tự xếp hạng theo số vòng và theo thời gian thực trùng nhau ở đa số cấu hình, trừ hai vùng:
  (1) dữ liệu `zscore` có κ nhỏ — L-BFGS ít vòng nhất nhưng tổng thời gian thực có thể chậm hơn GD
  hoặc Nesterov do chi phí mỗi vòng và khởi tạo SciPy lớn hơn; và (2) dữ liệu thưa (D4).
- **Rủi ro đo lường:** Ở `chay_chi_phi` (200 vòng cố định, `f_sao = None`), trên dữ liệu `zscore`
  L-BFGS có thể chạm sàn gradient `float64` và dừng sớm trước 200 vòng dù đã đặt `ftol = gtol = 0`
  và nâng `maxiter`, `maxfun`; khi đó chi phí khởi tạo `scipy.optimize.minimize` phân bổ lên ít
  vòng hơn, làm thời gian/vòng đo được cao hơn mức tiệm cận.

**D3.2 — Độ dốc log–log thời gian mỗi vòng theo n.**
Lý thuyết chi phí mỗi vòng là O(nd) cho ma trận dày và **O(nnz + n + d)** cho ma trận thưa CSR
(vì vẫn phải xử lý các vector dài n như `z = X w + b`, phần dư, mảng chỉ số hàng CSR và đặc biệt
`expit`/`logaddexp` ở logistic). Với d cố định và mật độ thưa cố định 1%, cả nd và nnz + n đều tỉ
lệ tuyến tính với n nên độ dốc lý thuyết đều bằng 1. Do thời gian thực mỗi vòng có dạng
t(n) = c₀ + c₁n (c₀ là chi phí cố định của Python, SciPy và O(md)), độ dốc cục bộ là
c₁n / (c₀ + c₁n) < 1; độ dốc hồi quy log–log đo trên 4 kích cỡ n ∈ {1 000, 2 000, 4 000, 8 000}
(xấp xỉ trung bình của độ dốc cục bộ trên đoạn này) dự đoán như sau:
- Dữ liệu dày đặc — GD, Nesterov, Adam: độ dốc hồi quy **0,6–0,95** (logistic cao hơn tuyến tính
  vì c₁ lớn hơn).
- Dữ liệu dày đặc — L-BFGS: độ dốc hồi quy thấp hơn GD, dự đoán **0,3–0,8** (tuyến tính) do c₀
  của lớp gọi SciPy và O(md) chiếm tỉ trọng lớn ở cỡ n này.
- Dữ liệu thưa 0,99, trạng thái `tho` (CSR): tại n = 1 000–8 000, nnz ≈ 0,5n chỉ cỡ 500–4 000 nên
  chi phí gọi `scipy.sparse` (c₀) chiếm tỉ trọng lớn; dự đoán độ dốc hồi quy thấp hơn rõ rệt so
  với `zscore` (dày đặc) — khoảng **0,1–0,5** cho tuyến tính và **0,3–0,8** cho logistic (vì
  `expit`/`logaddexp` vẫn chạy trên toàn bộ n phần tử).

**D3.3 — Bộ nhớ và độ dốc log–log bộ nhớ theo n.**
- **Lưu trữ dữ liệu X:** Ma trận dày tốn O(nd) (~800 KB ở n = 2 000, d = 50, `float64`); ma trận
  thưa CSR ở độ thưa 0,99 tốn O(nnz + n) (~20 KB với chỉ số `int32`, nhỏ hơn khoảng **25–50×**).
  Chuẩn hoá z-score làm dày ma trận nên mất toàn bộ lợi thế lưu trữ này. Độ dốc log–log của dung
  lượng lưu trữ X theo n xấp xỉ **1,0** ở cả hai dạng (dày và CSR với mật độ cố định).
- **Bộ nhớ làm việc cấp phát thêm (`do_bo_nho_dinh`, đo bằng `tracemalloc` trong 50 vòng đầu,
  không tính X và y đã tạo sẵn):**
  - Bậc lý thuyết: GD, Nesterov, Adam là O(n + d); L-BFGS là O(n + md). Ở d = 50, m = 10, 10 cặp
    lịch sử tốn ~8,2 KB và toàn bộ mảng làm việc `wa` của SciPy `L-BFGS-B` tốn ~19,6 KB.
  - Tại n = 2 000: tổng bộ nhớ cấp phát thêm của cả bốn thuật toán cỡ **vài chục đến ~200 KB**,
    và chênh lệch đỉnh giữa thuật toán cao nhất (L-BFGS) với thấp nhất (GD) dự đoán **dưới 2–3×**.
  - Độ dốc hồi quy log–log theo n ∈ {1 000, 2 000, 4 000, 8 000}: lý thuyết tiệm cận là 1 (do các
    vector tạm cỡ n), nhưng vì thành phần cố định (đối tượng Python, vector cỡ d và mảng `wa` ~20 KB
    của SciPy) đáng kể ở cỡ nhỏ, dự đoán độ dốc đo bằng `tracemalloc` nhỏ hơn 1 — khoảng **0,4–0,9**
    với GD, Nesterov, Adam và thấp hơn (**0,2–0,7**) với L-BFGS.
- **Rủi ro đo lường:** `tracemalloc` chỉ ghi nhận cấp phát qua bộ cấp phát Python (không bắt được
  mọi `malloc` nội bộ tầng C/Fortran của SciPy), nên số liệu đo phản ánh chủ yếu các mảng tạm
  NumPy và lớp bao SciPy.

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

## 6. Bất định

**D6.1.** Với 5 hạt giống, khoảng tin cậy 95% của log tỉ số vòng có nửa độ rộng dưới 0,2
(tức tỉ số ±20%) cho GD và Nesterov. Riêng Adam, dự đoán khoảng rộng hơn vì bước học được
chọn rời rạc trên lưới.

**D6.2.** Kiểm tra độ phủ (GD, tuyến tính, thang đo 10): độ phủ thực nghiệm nằm trong
0,85–1,0, gần mức danh nghĩa 0,95. Nếu log tỉ số có đuôi nặng thì độ phủ sẽ thấp hơn.

## 7. Bảng quyết định dự kiến (sẽ thay bằng số liệu thật)

| Đặc tính đo được | Dự đoán chọn | Lý do cơ chế |
|---|---|---|
| Tỉ lệ thang đo ≥ 100, dữ liệu dày | Chuẩn hoá z-score, rồi dùng L-BFGS | κ giảm theo (tỉ lệ)², L-BFGS ít vòng nhất khi κ nhỏ |
| Tương quan trung bình ≥ 0,9 | L-BFGS (chuẩn hoá chỉ giúp một phần) | Z-score không khử tương quan; Adam không xoay trục |
| Độ thưa ≥ 0,99 | Không trừ tâm; giữ CSR, chỉ co giãn hoặc dùng Adam trên dữ liệu thô | Trừ tâm làm dày ma trận, chi phí mỗi vòng tăng mạnh |
| Lệch tâm |μ|/σ ≥ 3 | Bắt buộc trừ tâm (z-score), co giãn thôi là không đủ | Lệch tâm tạo tương quan với cột chặn |
| Bước học không muốn dò, thang đo lệch nhiều | Adam | Tiền điều kiện đường chéo miễn phí, ít nhạy thang đo |
