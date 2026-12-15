# Dự đoán trước khi chạy — Đề tài B2: Chuẩn hoá đặc trưng đổi điều gì

> Ngày chốt: 14/12/2026 · Người chốt: Trần Ngọc Thông (thay mặt Nhóm 11)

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
| --- | --- | --- | --- | --- |
| κ_thô | ~10⁰ | ~10² | ~10⁴ | ~10⁶ |
| κ_zscore | ~10⁰ | ~10⁰ | ~10⁰ | ~10⁰ |

Lý do: σ_j trải đều trên thang log từ 1 tới r, nên σ_min = 1 và σ_max = r. Phần tử chéo thứ j
của AᵀA/n là trung bình mẫu của x_j², tiến về E[x_j²] = σ_j² khi cột có trung bình 0. Các cột
sinh độc lập (ρ = 0) nên phần ngoài đường chéo xấp xỉ 0, AᵀA/n ≈ diag(σ_1², …, σ_d²), trị
riêng ≈ σ_j². Do đó κ_thô ≈ σ_max²/σ_min² = r².
Cột hệ số chặn (toàn số 1) không đổi kết luận: các cột có trung bình 0 nên E[x_j · 1] = 0, cột
này gần như tách riêng và chỉ thêm một trị riêng ≈ 1, nằm trong [σ_min², σ_max²] = [1, r²].
Sau z-score mọi σ_j = 1 và các cột vẫn độc lập, nên AᵀA/n ≈ I và κ_zscore ≈ 1, không phụ thuộc r.

**D2.2.** κ_zscore theo tương quan ρ (z-score có khử được tương quan không?):

| ρ | 0 | 0,5 | 0,9 | 0,99 |
|---|---|---|---|---|
| κ_zscore | ~1 | ~50 | ~450 | ~5·10³ |

Lý do: hệ số tương quan ρ = Cov(x_i, x_j)/(σ_i σ_j) không đổi khi trừ một hằng số khỏi cột hay
nhân cột với một số dương, và z-score chỉ làm đúng hai việc đó. Sau z-score, phần đặc trưng của
AᵀA/n chính là ma trận tương quan R. Với tương quan đều ρ ≥ 0 và d = 50, R có trị riêng
1 + 49ρ (một lần) và 1 − ρ (49 lần), nên κ_zscore ≈ (1 + 49ρ)/(1 − ρ): ρ = 0,5 cho 25,5/0,5 ≈ 51;
ρ = 0,9 cho 45,1/0,1 ≈ 451; ρ = 0,99 cho 49,51/0,01 ≈ 4951. Khi ρ → 1, trị riêng 1 − ρ tiến về
0 nên κ tăng vọt. Vậy z-score **không** khử được tương quan: nó chỉ đưa đường chéo của ma trận
hiệp phương sai về 1, còn phần ngoài chéo vẫn là ρ. Nó chữa được chênh lệch thang đo (D2.1)
nhưng không chữa được các cột gần cùng hướng. Muốn khử tương quan phải làm trắng (whitening),
z = Σ^(−1/2)(x − μ), dùng toàn bộ ma trận hiệp phương sai.

**D2.3.** Lệch tâm làm κ_thô thay đổi thế nào, và z-score có sửa được không?

| m = \|μ\|/σ (r = 100, ρ = 0) | 0 | 1 | 10 |
| --- | --- | --- | --- |
| λ_min | 1 | ~0,02 | ~2·10⁻⁴ |
| λ_max | 10⁴ | ~6·10⁴ | ~6·10⁶ |
| κ_thô | ~10⁴ | ~3·10⁶ | ~3·10¹⁰ |
| κ_zscore | ~1 | ~1 | ~1 |

Lý do: với x_j = σ_j(g_j + m), các phần tử của AᵀA/n thành E[x_i x_j] = σ_i σ_j m² (i ≠ j),
E[x_j · 1] = σ_j m và E[x_j²] = σ_j²(1 + m²). Cột hệ số chặn không còn tách riêng được như ở
D2.1. Viết AᵀA/n ≈ D + uuᵀ với D = diag(σ_1², …, σ_d², 0) và u = (σ_1 m, …, σ_d m, 1). Phần
hạng 1 uuᵀ gây hai hiệu ứng:

- **Trị riêng nhỏ xuất hiện** (hiệu ứng chính): khi m lớn, x_j ≈ σ_j m · 1, mỗi cột đặc trưng
  gần cùng hướng với cột hệ số chặn nên A gần suy biến; λ_min ≈ 1/(1 + d m²), giảm như 1/m².
- **Trị riêng lớn nhất tăng**: λ_max ≈ r² + m² Σσ_j², tăng như m².

Do đó κ_thô ≈ (1 + d m²)(r² + m² Σσ_j²), tăng theo m⁴ khi m lớn. Các con số trong bảng là trị
riêng của ma trận lý thuyết D + uuᵀ (r = 100, d = 50), tính tay bằng máy, không phải số liệu
thí nghiệm. Z-score sửa được hoàn toàn: trừ trung bình làm phần đặc trưng của u bằng 0, nên
E[x_j · 1] = 0 trở lại. Ta quay về đúng tình huống của D2.1: cột hệ số chặn tách riêng với trị
riêng 1, các cột đặc trưng có trị riêng ≈ 1 sau khi chia σ, nên κ_zscore ≈ 1 với mọi m.

**D2.4.** Hạ gradient: ở mức thang đo nào thì GD ở dữ liệu thô **chạm trần** 10 000 vòng? Sau
z-score, GD cần khoảng bao nhiêu vòng?

| r | 1 | 10 | 100 | 1000 |
| --- | --- | --- | --- | --- |
| κ_thô | ~10⁰ | ~10² | ~10⁴ | ~10⁶ |
| Cận số vòng κ·ln(1e6) ≈ κ·13,8 | ~14 | ~1,4·10³ | ~1,4·10⁵ | ~1,4·10⁷ |
| Chạm trần 10 000? | không | không | **có** | **có** |

Sau z-score: khoảng **20–30 vòng**, ở mọi mức r.

Lý do:

- Sau z-score, κ không đúng bằng 1 vì n hữu hạn. Theo luật Marchenko–Pastur, phổ ma trận tương
  quan mẫu nằm trong (1 ± √(d/n))²; với d = 50, n = 2000 thì √(d/n) ≈ 0,16, nên λ ∈ [≈0,71;
  ≈1,34] và κ_zscore ≈ 1,9. Mô phỏng 50 ma trận ngẫu nhiên (n = 2000, d = 50, có cột hệ số
  chặn; không phải lưới thí nghiệm) cho κ_zscore trong khoảng 1,7–1,9, nên số vòng cỡ 20–30.
  Con số cụ thể không chính xác, nhưng bậc đáng tin: vài chục vòng, so với hàng trăm nghìn vòng ở
  dữ liệu thô. Cận κ·ln(1/ε) rất lỏng khi κ nhỏ (κ = 1 đúng thì GD bước 1/L hội tụ sau 1 bước).
- κ·ln(1/ε) là cận cho trường hợp xấu nhất. Sai số ban đầu phân bố trên mọi hướng riêng; thành
  phần trên hướng i co theo hệ số (1 − λ_i/L) mỗi vòng, nên hướng có λ lớn hội tụ sau vài vòng,
  chỉ hướng có λ nhỏ mới cần khoảng L/λ_i vòng.
- Tiêu chí dừng của nhóm đo theo f (độ hụt tương đối), mà f phạt các hướng nhỏ theo trọng số
  λ_i, nên số vòng thực tế **ít hơn** cận: với κ = 10⁴ khoảng κ(ln(1/ε) − ln κ) ≈ 4,6·10⁴ vòng
  (khoảng 1/3 cận); với κ = 10⁶ ít hơn cận vài chục lần. Dù vậy, ở r = 100 và r = 1000 số vòng
  vẫn vượt xa 10 000, nên GD ở dữ liệu thô chạm trần.
- Phụ: ở lệch tâm m = 10 (κ_thô ~3·10¹⁰, D2.3), cận là 13,8 × 3·10¹⁰ ≈ 4·10¹¹ vòng; kể cả
  nhanh hơn cận vài bậc, GD vẫn chạm trần.

## 3. Nesterov — Tuấn

**D3.1.** Ở dữ liệu thô, thang đo 100 có κ cỡ 1e4 nên Nesterov cần khoảng
ln(1e-6)/ln(1 − 1/√κ) ≈ **1 400 vòng**, dưới trần. Ở thang đo 1000, κ cỡ 1e6 nên cần
khoảng **13 800 vòng**; lần chạy dự kiến chạm trần 10 000 và phải được ghi là chưa hội tụ,
không coi 10 000 là số vòng thật để đạt ngưỡng.

**D3.2.** Trước khi chạm trần, dự đoán tỉ số vòng thô/z-score của Nesterov tăng xấp xỉ theo
√(κ_thô/κ_zscore), trong khi GD tăng gần theo κ_thô/κ_zscore. Vì vậy tỉ số của Nesterov nhỏ
hơn GD khoảng một căn bậc hai. Với κ_zscore nhỏ và số vòng nguyên, các tỉ số đo được có thể
lệch khỏi căn bậc hai; mọi trường hợp bị trần được so sánh như cận dưới.

**D3.3.** Với khởi tạo gần 0 (độ lệch chuẩn 0,1), p(1 − p) ban đầu gần 0,25; tại nghiệm các
trọng số thường nhỏ hơn. Dự đoán μ từ Hessian tại khởi tạo lớn hơn μ tại nghiệm trong ít nhất
4/5 hạt giống. Khi đó β tại nghiệm lớn hơn; dự đoán cách chọn tại nghiệm cần ít vòng hơn, và
nếu tỉ số trung vị μ_khởi_tạo/μ_nghiệm ≥ 2 thì giảm ít nhất 20% số vòng trung vị. Trên cấu hình
gốc, dự đoán cả hai cách đạt 1e-6 trước trần. μ tại nghiệm chỉ là ước lượng cục bộ, không phải
cận lồi mạnh toàn cục; nếu số vòng không giảm hoặc có lần chạm trần, giả thuyết này bị bác bỏ.

**D3.4.** Ba nguồn sai số được ghi tách riêng. Với lần chạy hội tụ, độ hụt tối ưu tương đối
dự kiến ≤ 1e-6; lần chạm trần không được tính là đạt ngưỡng. Với logistic, dự đoán
‖∇f(θ*)‖∞ ≤ 1e-10 (gtol = 1e-12, có kiểm tra hậu nghiệm); với tuyến tính, ở κ ≤ 1e5 dự đoán
sai khác tương đối giữa nghiệm `lstsq` và nghiệm đối chiếu độc lập ≤ 1e-8. Sàn tham chiếu
ε_float64·κ khoảng 2,2e-12–2,2e-10 khi κ từ 1e4 đến 1e6; ở lệch tâm 10, nếu κ cỡ 3e10,
giá trị tham chiếu lên tới khoảng 6,7e-6. Đây là ước lượng ảnh hưởng làm tròn, không phải sai
số quan sát. Nếu chuẩn gradient hoặc sai khác nghiệm đối chiếu vượt ngưỡng trên, phải xem lại
nghiệm tham chiếu trước khi diễn giải độ hụt tối ưu.

Ghi chú minh bạch: Tuấn từng chạy kiểm tra Nesterov trên các bài toán quadratic tổng hợp; chưa
chạy lưới dữ liệu cấu hình của nhóm trước khi viết mục 3. Các dự đoán D3.1–D3.4 dựa trên công
thức và κ tại mục 2.

## 4. Adam — Thiên

**D4.1.** Họ **thang đo**: tỉ số vòng thô/zscore của Adam cỡ **vài lần đến vài chục lần**, nhỏ hơn GD hàng trăm đến hàng nghìn lần (GD ở thô chạm trần, tỉ số ≥ 10²–10³). Adam **kém nhạy hơn GD**.
Lý do: Adam chia bước mỗi toạ độ cho √v_j, một tiền điều kiện **đường chéo**, nên tự cân bằng thang đo gradient giữa các cột, gần giống chia mỗi cột cho σ_j. Adam không bất biến hoàn toàn vì độ lớn bước của nó cỡ bước học trong không gian w, trong khi w*_j ∝ 1/σ_j: cột σ lớn có w* rất nhỏ nên dễ vượt nghiệm. Vì vậy ở dữ liệu thô vẫn chậm hơn z-score một chút.

**D4.2.** Họ **tương quan**: số vòng của Adam **tăng đơn điệu theo ρ ở cả hai trạng thái**, tăng mạnh từ ρ = 0,9, và ở ρ = 0,99 có thể chạm trần. Khoảng cách thô/zscore nhỏ (cỡ 1–vài lần).
Lý do: tiền điều kiện đường chéo chỉ xử lý được chênh lệch thang đo, không xử lý được phần ngoài đường chéo. Sau khi chia đường chéo, ma trận còn lại vẫn là ma trận tương quan với κ ≈ (1 + 49ρ)/(1 − ρ): ~1 → ~51 → ~451 → ~4951 (D2.2). Thô và z-score chỉ khác nhau ở thang đo, mà Adam đã tự xử lý, nên hai đường gần nhau.

**D4.3.** Họ **lệch tâm**: Adam ở dữ liệu thô **có bị ảnh hưởng**, tăng theo m = |μ|/σ; z-score sửa được.
Lý do: ở dữ liệu thô E[x_i x_j] = σ_iσ_j m² và E[x_j²] = σ_j²(1 + m²). Sau khi chia đường chéo, tương quan hiệu dụng giữa hai cột là ρ_eff = m²/(1 + m²): m = 1 cho ρ_eff = 0,5 (κ ≈ 51); m = 10 cho ρ_eff ≈ 0,99 (κ ≈ 5·10³). Lệch tâm làm các cột đặc trưng gần cùng hướng với cột hệ số chặn, tức thành tương quan, mà Adam không khử được. Z-score trừ trung bình nên ρ_eff về 0.

**D4.4.** Với bước học cố định, Adam **không có đảm bảo** đạt 1e-6. Ở z-score với ρ thấp, Adam đạt trong vài chục đến vài trăm vòng; ở cấu hình khó (ρ = 0,99, thô với r = 1000, lệch tâm m = 10) có thể chạm trần 10 000 mà chưa đạt. Ở dữ liệu đã chuẩn hoá, Adam xếp **thứ 4 (nhiều vòng nhất)** trong bốn thuật toán, vì κ_zscore ≈ 2 thì GD, Nesterov, L-BFGS chỉ cần vài chục vòng, còn Adam với bước cố định co chậm hơn.

**D4.5.** **Không giống nhau.** Ở z-score, w* cỡ 1 nên bước lớn được chọn (dự đoán 1e-1, có thể 1e-2 hoặc 1). Ở thô với r ≥ 100, cột σ lớn có w* rất nhỏ nên bước lớn gây dao động, bước chọn nhỏ hơn 1–2 bậc (1e-2 hoặc 1e-3). Ở r = 1000 có thể chạm biên 1e-3, tức lưới có thể chưa đủ nhỏ. Ở r = 1 hai trạng thái gần giống nhau nên bước chọn cũng giống.

## 5. L-BFGS và chi phí — Thắng

**D5.1.** L-BFGS nhạy với chuẩn hoá ở mức nào so với GD và Adam? Tỉ số vòng thô/zscore khoảng
bao nhiêu ở thang đo 100? Gợi ý: m = 10 < d = 51.

**Nhạy ở mức trung bình:** ít nhạy hơn GD (và Nesterov) rất nhiều, nhưng **nhạy hơn Adam** ở họ
thang đo; tỉ số vòng `thô/zscore` dự đoán cỡ **5–30×** ở thang đo r = 100 (hội tụ trước trần
10 000 vòng) và **20–150×** ở r = 1 000.

Lý do: L-BFGS khởi tạo xấp xỉ Hessian ngược bằng ma trận vô hướng γI và chỉ lưu m = 10 cặp lịch sử
(s, y) trong không gian d + 1 = 51 chiều, nên mỗi bước chỉ hiệu chỉnh γI bằng một ma trận hạng thấp
(hạng tối đa 2m = 20 < 51), hạn chế khả năng điều chỉnh đồng thời toàn bộ phổ độ cong.

- **Họ thang đo:** 50 độ lệch chuẩn trải liên tục theo thang log từ 1 tới r tạo phổ trị riêng rộng
  mà hiệu chỉnh hạng thấp với m = 10 không bao phủ hết:
  - Trạng thái `zscore` (κ cỡ 1–3): L-BFGS cần ít vòng nhất trong bốn thuật toán, **< 20 vòng**
    cho hồi quy tuyến tính và **< 30 vòng** cho hồi quy logistic (do Hessian logistic đổi theo
    điểm lặp).
  - Trạng thái `tho`: tỉ số vòng `thô/zscore` dự đoán cỡ **5–30×** ở thang đo 100 và **20–150×**
    ở thang đo 1 000 (hội tụ trước trần 10 000 vòng ở mức 100).
- **Họ tương quan:** Ở trạng thái `zscore`, ma trận tương quan đều lý tưởng có 1 trị riêng trội cỡ
  1 + (d − 1)ρ và 49 trị riêng gom cụm quanh 1 − ρ (cộng cột hệ số chặn), nên hiệu chỉnh hạng thấp
  với m = 10 đủ nén phần lớn phổ. Dự đoán ở `zscore` với ρ = 0,99 (dù κ ≈ 5 000, D2.2), L-BFGS trên
  **hồi quy tuyến tính** vẫn hội tụ **< 30 vòng**; trên **hồi quy logistic**, trọng số p_i(1 − p_i)
  khác nhau theo mẫu và đổi dọc đường đi làm cụm trị riêng giãn rộng hơn nên số vòng có thể cao
  hơn tuyến tính (dự đoán vẫn **< 60 vòng**), nhưng cả hai đều nhanh hơn hẳn GD, Nesterov và Adam.
  Ở trạng thái `tho` (cấu hình gốc vẫn có thang đo 100), cụm trị riêng bị phá vỡ nên số vòng L-BFGS
  vẫn tăng mạnh so với `zscore`.
- **Họ lệch tâm:** Ở trạng thái `tho` với lệch tâm |μ|/σ = 10, ghép cặp với cột hệ số chặn vừa làm
  λ_max tăng mạnh vừa đẩy λ_min giảm sâu (với d = 50 và thang đo 100, κ_thô tăng **hơn 10⁴ lần**
  so với lệch tâm = 0, lên cỡ 10⁸–10¹⁰, khớp D2.3), khiến số vòng L-BFGS ở `tho` tăng mạnh (hoặc
  gặp khó khăn số học), trong khi `zscore` khử hoàn toàn độ lệch và giữ nguyên **< 20 vòng** (tuyến
  tính).
- **Rủi ro thực thi:** Với SciPy `L-BFGS-B` khi κ rất lớn (`tho`, thang đo 1 000 hoặc lệch tâm 10),
  tìm theo đường cần nhiều lần tính `f_va_grad` mỗi vòng hơn (**1,2–2,5 lần/vòng** so với
  **~1,0–1,2 lần/vòng** ở `zscore`), và tìm theo đường nội bộ vẫn có nguy cơ dừng sớm do giới hạn
  `maxls` hoặc độ chính xác `float64` ngay cả khi đã đặt `ftol = 0`, `gtol = 0` và nâng trần
  `maxiter`, `maxfun`.

**D5.2.** Thời gian **mỗi vòng** của L-BFGS gấp bao nhiêu lần GD ở n = 2000?

**Khoảng 2–5× GD** ở n = 2 000, d = 50 (hồi quy tuyến tính, dữ liệu dày); ở hồi quy logistic tỉ số
này nhỏ hơn một chút.

Lý do (chi phí mỗi vòng và đối chiếu hai thước — số vòng vs thời gian thực): tính theo số phép nhân
ma trận–vector trong `BaiToan`, `f_va_grad` tốn 2 phép nhân (`X w` và `Xᵀ r`), còn `f` tốn 1 phép
nhân (`X w`).

- **GD và Adam:** 1 lần `f_va_grad` (2 phép nhân); Adam thêm cập nhật vector m_t, v_t cỡ d nên dự
  đoán thời gian mỗi vòng gấp **1,05–1,5×** GD ở n = 2 000, d = 50.
- **Nesterov:** 1 lần `f_va_grad` tại điểm ngoại suy y_k cộng 1 lần `f` tại θ_{k+1} cho bộ dừng
  chung (3 phép nhân), dự đoán thời gian mỗi vòng gấp **1,2–1,8×** GD.
- **L-BFGS:** trung bình 1–2 lần `f_va_grad` do tìm theo đường, cộng O(md) cho vòng lặp hai lượt và
  chi phí lớp bao SciPy + `callback`, nên thời gian mỗi vòng gấp **2–5×** GD (tuyến tính, dày).
- **Logistic vs tuyến tính:** logistic tốn thêm `expit` và `logaddexp` trên vector dài n, nên mỗi
  vòng chậm hơn tuyến tính khoảng **1,3–2,5×**, làm tỉ số thời gian/vòng của L-BFGS so với GD ở
  logistic nhỏ hơn tuyến tính một chút.
- **Đối chiếu hai thước:** thứ tự xếp hạng theo số vòng và theo thời gian thực trùng nhau ở đa số
  cấu hình, trừ hai vùng: (1) dữ liệu `zscore` có κ nhỏ — L-BFGS ít vòng nhất nhưng tổng thời gian
  thực có thể chậm hơn GD hoặc Nesterov do chi phí mỗi vòng và khởi tạo SciPy lớn hơn; và (2) dữ
  liệu thưa (mục 6).
- **Rủi ro đo lường:** ở `chay_chi_phi` (200 vòng cố định, `f_sao = None`), trên dữ liệu `zscore`
  L-BFGS có thể chạm sàn gradient `float64` và dừng sớm trước 200 vòng dù đã đặt `ftol = gtol = 0`
  và nâng `maxiter`, `maxfun`; khi đó chi phí khởi tạo `scipy.optimize.minimize` phân bổ lên ít
  vòng hơn, làm thời gian/vòng đo được cao hơn mức tiệm cận.

**D5.3.** Độ dốc log–log của thời gian mỗi vòng theo n (n = 1000 … 8000): lý thuyết là 1. Đo được
sẽ bằng bao nhiêu, và vì sao có thể lệch?

**Đo được nhỏ hơn 1:** trên n ∈ {1 000, 2 000, 4 000, 8 000} (d = 50), dự đoán độ dốc hồi quy
log–log là **0,6–0,95** với GD, Nesterov, Adam (dữ liệu dày); **0,3–0,8** với L-BFGS (dày, tuyến
tính); và **0,1–0,5** (tuyến tính) / **0,3–0,8** (logistic) với dữ liệu thưa 0,99 dạng CSR.

Lý do: lý thuyết chi phí mỗi vòng là O(nd) cho ma trận dày và **O(nnz + n + d)** cho ma trận thưa
CSR (vì vẫn phải xử lý các vector dài n như `z = X w + b`, phần dư, mảng chỉ số hàng CSR và đặc
biệt `expit`/`logaddexp` ở logistic). Với d cố định và mật độ thưa cố định 1%, cả nd và nnz + n đều
tỉ lệ tuyến tính với n nên độ dốc lý thuyết đều bằng 1. Tuy nhiên, thời gian thực mỗi vòng có dạng
t(n) = c₀ + c₁n (c₀ là chi phí cố định của Python, SciPy và O(md)), nên độ dốc cục bộ là
c₁n / (c₀ + c₁n) < 1; độ dốc hồi quy log–log trên 4 kích cỡ (xấp xỉ trung bình độ dốc cục bộ) vì
thế lệch xuống dưới 1:

- **Dữ liệu dày đặc — GD, Nesterov, Adam:** độ dốc hồi quy **0,6–0,95** (logistic cao hơn tuyến
  tính vì c₁ lớn hơn).
- **Dữ liệu dày đặc — L-BFGS:** độ dốc hồi quy thấp hơn GD, dự đoán **0,3–0,8** (tuyến tính) do c₀
  của lớp gọi SciPy và O(md) chiếm tỉ trọng lớn ở cỡ n này.
- **Dữ liệu thưa 0,99, trạng thái `tho` (CSR):** tại n = 1 000–8 000, nnz ≈ 0,5n chỉ cỡ 500–4 000
  nên chi phí gọi `scipy.sparse` (c₀) chiếm tỉ trọng lớn; dự đoán độ dốc hồi quy thấp hơn rõ rệt so
  với `zscore` (dày đặc) — khoảng **0,1–0,5** cho tuyến tính và **0,3–0,8** cho logistic (vì
  `expit`/`logaddexp` vẫn chạy trên toàn bộ n phần tử).

**D5.4.** Bộ nhớ đỉnh giữa bốn thuật toán chênh nhau bao nhiêu lần?

**Chênh lệch bộ nhớ làm việc cấp phát thêm (`do_bo_nho_dinh`) dưới 2–3×** giữa thuật toán cao nhất
(L-BFGS) và thấp nhất (GD) tại n = 2 000 (cả bốn đều ở mức vài chục đến ~200 KB). Ngược lại, bộ nhớ
**lưu trữ ma trận X** giữa hai trạng thái ở dữ liệu thưa 0,99 chênh tới **25–50×** (CSR ~20 KB vs
`zscore` dày ~800 KB).

Lý do:

- **Lưu trữ dữ liệu X:** ma trận dày tốn O(nd) (~800 KB ở n = 2 000, d = 50, `float64`); ma trận
  thưa CSR ở độ thưa 0,99 tốn O(nnz + n) (~20 KB với chỉ số `int32`, nhỏ hơn khoảng **25–50×**).
  Chuẩn hoá z-score làm dày ma trận nên mất toàn bộ lợi thế lưu trữ này. Độ dốc log–log của dung
  lượng lưu trữ X theo n xấp xỉ **1,0** ở cả hai dạng (dày và CSR với mật độ cố định).
- **Bộ nhớ làm việc cấp phát thêm (`do_bo_nho_dinh`, đo bằng `tracemalloc` trong 50 vòng đầu, không
  tính X và y đã tạo sẵn):**
  - Bậc lý thuyết: GD, Nesterov, Adam là O(n + d); L-BFGS là O(n + md). Ở d = 50, m = 10, 10 cặp
    lịch sử tốn ~8,2 KB và toàn bộ mảng làm việc `wa` của SciPy `L-BFGS-B` tốn ~19,6 KB.
  - Tại n = 2 000: tổng bộ nhớ cấp phát thêm của cả bốn thuật toán cỡ **vài chục đến ~200 KB**,
    và chênh lệch đỉnh giữa L-BFGS với GD dự đoán **dưới 2–3×**.
  - Độ dốc hồi quy log–log theo n ∈ {1 000, 2 000, 4 000, 8 000}: lý thuyết tiệm cận là 1 (do các
    vector tạm cỡ n), nhưng vì thành phần cố định (đối tượng Python, vector cỡ d và mảng `wa`
    ~20 KB của SciPy) đáng kể ở cỡ nhỏ, dự đoán độ dốc đo bằng `tracemalloc` nhỏ hơn 1 — khoảng
    **0,4–0,9** với GD, Nesterov, Adam và thấp hơn (**0,2–0,7**) với L-BFGS.
- **Rủi ro đo lường:** `tracemalloc` chỉ ghi nhận cấp phát qua bộ cấp phát Python (không bắt được
  mọi `malloc` nội bộ tầng C/Fortran của SciPy), nên số liệu đo phản ánh chủ yếu các mảng tạm
  NumPy và lớp bao SciPy.

## 6. Thí nghiệm nghịch: dữ liệu thưa — Thắng (D6.1), Thông (D6.2, D6.3)

**D6.1 (Thắng — đo thời gian).** Ở độ thưa 0,99, thời gian mỗi vòng ở trạng thái z-score gấp bao nhiêu lần trạng thái thô
(CSR)?

**Ở cỡ gốc n = 2 000, d = 50: chỉ khoảng 1,0–2,5×** (thấp hơn rất nhiều so với tỉ số `nd/nnz ≈ 100×`
theo lý thuyết FLOPs), và **tăng dần lên khoảng 1,5–5× ở n = 8 000** (tuyến tính, GD/Nesterov/Adam);
với **logistic** và **L-BFGS** tỉ số còn nhỏ hơn (dự đoán **1,0–1,8×** ở n = 2 000 và **1,1–2,5×**
ở n = 8 000).

Lý do:

- Sau z-score, số phần tử khác 0 tăng ~100× (từ `nnz ≈ 0,5n` lên `nd = 50n`), nhưng tỉ số thời gian
  mỗi vòng không đạt tới 100× vì bốn lực kéo về 1:
  1. **Chi phí cố định c₀:** ở n = 2 000, `nnz ≈ 1 000` rất nhỏ nên chi phí gọi Python, lớp bao
     `scipy.sparse`, chuyển vị `X.T` và cấp phát mảng tạm áp đảo thời gian tính toán (nhất quán với
     độ dốc log–log rất thấp 0,1–0,5 của CSR ở D5.3 và ước lượng D6.3).
  2. **Phần thao tác dày O(n):** cả hai trạng thái đều phải tính các vector dài n (`z = Xw + b`,
     phần dư `r = z − y`, duyệt mảng `indptr` của CSR), và đặc biệt ở logistic có `expit`,
     `logaddexp` trên toàn bộ n phần tử, nên phần chi phí chung này chặn trên tỉ số ngay cả khi n
     lớn (vì d = 50 cố định).
  3. **Hiệu năng mỗi phần tử:** nhân ma trận dày dùng BLAS tối ưu SIMD/cache, còn CSR truy cập gián
     tiếp qua `indices` nên mỗi phép nhân khác 0 đắt hơn nhiều lần so với BLAS dày.
  4. **Chi phí riêng thuật toán:** với L-BFGS, lớp bao SciPy + tìm theo đường + O(md) chiếm tỉ
     trọng lớn ở cả hai trạng thái nên làm nén tỉ số `zscore/tho` lại gần 1 hơn so với GD.
- Khi n tăng từ 1 000 tới 8 000 trong `chay_chi_phi`, phần O(nd) của `zscore` tăng nhanh hơn CSR
  (độ dốc 0,6–0,95 so với 0,1–0,5 ở tuyến tính, D5.3) nên tỉ số `zscore/tho` nới rộng theo n. Để
  thấy chênh lệch lớn (≳ 10×), không chỉ n mà cả **d cũng phải lớn** (d cỡ hàng trăm–nghìn, nd ≳
  10⁶–10⁷) để O(nd) áp đảo cả c₀ lẫn O(n).

Ghi chú minh bạch: D6.1 được viết sau khi đã đọc D6.3, gồm phép đo vi mô ~1,3× của Thông, nên
không độc lập với phép đo đó.

**D6.2 (Thông — sinh dữ liệu thưa, CSR).** Có thuật toán nào mà chuẩn hoá z-score làm **tổng thời gian thực tăng** (tỉ số thời gian
thô/zscore < 1) không? Thuật toán nào, và vì sao?

**Có: Adam** (r = 100, ρ = 0, độ thưa 0,99). Ứng viên thứ hai là L-BFGS.

Lý do:

- Ở độ thưa 0,99, nnz ≈ 0,01·nd. Một vòng tốn O(nnz) với CSR và O(nd) với ma trận dày, nên mỗi
  vòng ở trạng thái z-score đắt gấp khoảng nd/(0,01·nd) ≈ **100 lần** trạng thái thô.
- T_zscore / T_thô = 100 · vòng_zscore / vòng_thô. Z-score chỉ có lợi khi vòng_thô/vòng_zscore
  vượt ngưỡng hoà **~100**. Với GD, tỉ số này cỡ 10³–10⁴ (κ_thô ~10⁴ so với κ_zscore ~2), vượt
  ngưỡng, nên z-score vẫn có lợi.
- Adam chia mỗi toạ độ cho căn của trung bình động bình phương gradient toạ độ đó, tức là một
  tiền điều kiện đường chéo, có tác dụng gần giống chia mỗi cột cho thang đo của nó. Với ρ = 0,
  vấn đề duy nhất của dữ liệu thô là chênh lệch thang đo, mà Adam đã tự xử lý gần hết. Vì vậy
  z-score gần như không giảm được số vòng của Adam (tỉ số vài lần) nhưng vẫn chịu giá ~100 lần mỗi
  vòng, nên tổng thời gian tăng, có thể tới gần 100 lần.
- L-BFGS xấp xỉ độ cong từ các cặp (s, y) nên cũng ít nhạy với thang đo; nếu tỉ số số vòng của nó
  dưới 100 thì nó cũng thuộc trường hợp này. (Newton bất biến hoàn toàn với phép biến đổi affine.)
- Có cách chuẩn hoá giữ độ thưa: trạng thái `co_gian` chỉ chia cho σ_j mà không trừ trung bình;
  vì 0/σ_j = 0 nên CSR vẫn thưa (như `StandardScaler(with_mean=False)` hay `MaxAbsScaler`).

**D6.3 (Thông).** Rủi ro: ở n = 2000, hiệu ứng này có đủ lớn để thấy không?

**Không đủ lớn: kết luận của D6.2 yếu đi ở kích thước này.** Ở n = 2000, d = 50, chi phí cố
định của Python/SciPy (gọi hàm, kiểm tra, cấp phát mảng kết quả, tạo đối tượng cho Xᵀ) lớn ngang
hoặc hơn phần tính toán: phía CSR chỉ có nnz ≈ 1000 (tính toán ~1 µs), phía ma trận dày 10⁵ phép
nhân với BLAS cũng chỉ mất vài chục µs. Vì vậy tỉ số thời gian mỗi vòng sẽ gần 1–2 lần chứ không
phải ~100, ngưỡng hoà ở D6.2 tụt về ~1–2, và z-score gần như luôn có lợi, kể cả với Adam. Kết luận
"z-score làm chậm vì phá độ thưa" chỉ đúng khi n·d đủ lớn (≳ 10⁶–10⁷) để phần tính toán lấn át chi
phí cố định; khi báo cáo phải ghi rõ đó là kết luận theo tiệm cận.

Ghi chú minh bạch: trước khi chốt, một phép đo vi mô riêng lẻ (một lần tính gradient Xᵀ(Xw − y)/n,
n = 2000, d = 50, không phải lưới thí nghiệm) cho ~18 µs với CSR thưa 99% và ~24 µs với ma trận
dày, tức tỉ số ~1,3. D6.3 dựa một phần vào phép đo này.

## 7. So với logistic và bất định — Tuấn (D7.1), Thiên (D7.2, D7.3)

**D7.1 (Tuấn — hàm mục tiêu logistic).** Dự đoán các kết luận giữ nguyên chiều: ở thang đo
≥ 100, Nesterov trên dữ liệu thô cần nhiều vòng hơn z-score. Tỉ số vòng thô/z-score của
logistic dự kiến nhỏ hơn tuyến tính một chút, nhưng cùng bậc và lệch không quá 2 lần ở trung vị
5 hạt giống. Hessian logistic là Aᵀdiag(p(1 − p))A/n; các trọng số không vượt 1/4 nhưng thay
đổi theo mẫu, nên không thể suy ra κ logistic chỉ bằng cách nhân Hessian tuyến tính với 1/4.
Nếu chiều tỉ số đảo ở đa số hạt giống hoặc trung vị lệch hơn 2 lần, dự đoán này bị bác bỏ.

**D7.2 (Thiên).** Với 5 hạt giống, nửa độ rộng khoảng tin cậy 95% của log tỉ số vòng khoảng **0,02–0,1** (thường quanh 0,05), tức vài % đến ~10% của tỉ số. Thuật toán có khoảng **rộng nhất: Adam**.
Lý do: với n = 5, hệ số t là 2,776 (4 bậc tự do) nên nửa độ rộng = 2,776·s/√5 ≈ 1,24·s. GD, Nesterov, L-BFGS gần tất định nên số vòng ít dao động giữa các hạt giống (s nhỏ). Adam có đường hội tụ không đơn điệu và bước học chọn có thể khác giữa các hạt giống nên s lớn hơn. Ứng viên thứ hai là L-BFGS, vì số vòng chỉ cỡ chục nên chênh một vòng đã là ~10% (tính theo nguyên). Nếu cả hai trạng thái cùng chạm trần 10 000 thì tỉ số gần như không đổi và khoảng rất hẹp, nhưng đó là do bị cắt cụt chứ không phản ánh số vòng thật.

**D7.3 (Thiên).** Độ phủ thực nghiệm khoảng **0,90** (trong khoảng 0,85–0,95), thấp hơn hoặc bằng 0,95 danh nghĩa.
Lý do: 40 lần dựng lại có sai số lấy mẫu √(0,95·0,05/40) ≈ 0,034, nên ngay cả khi khoảng tin cậy đúng, kết quả thực nghiệm vẫn dao động trong 0,9–1,0. Với n = 5 và số vòng không chuẩn, khoảng tin cậy dạng t thường phủ thiếu một chút; nếu nhóm dùng bootstrap thì độ phủ còn thấp hơn (~0,8–0,88).

## 8. Xếp hạng và bảng quyết định dự kiến — Tuấn (D8.1), mỗi người một dòng D8.2

**D8.1 (Tuấn — dự đoán ban đầu, chờ nhóm chốt).** Xếp hạng độ nhạy với chuẩn hoá (tỉ số vòng
thô/z-score, họ thang đo, mức 100), từ nhạy nhất tới ít nhạy nhất:
**GD > Nesterov > L-BFGS > Adam**.
Lý do: tỉ số vòng thô/zscore dự đoán ở mức 100 là GD ≥ 10³ (chạm trần, D2.4), Nesterov
≈ √(κ_thô/κ_zscore) ≈ √(10⁴/2) ≈ 70 (D3.2), L-BFGS 5–30× (D5.1), Adam vài đến vài chục lần (D4.1).
Khoảng của L-BFGS và Adam chồng nhau, nên thứ tự hai vị trí cuối là chỗ kém chắc nhất. Nếu số
liệu cho thứ tự khác, mục 8 của báo cáo phân tích vì sao; dự đoán này giữ nguyên.

**D8.2.** Bảng quyết định dự kiến (ít nhất 4 dòng; đề yêu cầu có ít nhất một dòng mà "lựa chọn
mặc định phổ biến" là sai):

| Đặc tính đo được (ngưỡng) | Người điền | Dự đoán nên chọn | Lý do cơ chế |
| --- | --- | --- | --- |
| Tỉ lệ thang đo ≥ ~30 | Thông | GD, Nesterov: cần chuẩn hoá (z-score khi dữ liệu dày; `co_gian` khi thưa). Adam, L-BFGS: chuẩn hoá vẫn có lợi nhưng ít hơn nhiều (tỉ số vòng thô/zscore: Adam vài đến vài chục lần theo D4.1, L-BFGS 5–30× ở r = 100 theo D5.1, so với ≥ 10³ của GD), không bắt buộc. | Chênh thang đo làm đường chéo AᵀA/n trải từ 1 tới r², nên κ ≈ r²; GD chọn bước theo trị riêng lớn nhất nên hướng có trị riêng nhỏ nhất hội tụ chậm gấp κ lần. Chia mỗi cột cho σ_j (hoặc tiền điều kiện đường chéo như Adam) đưa đường chéo về 1, κ ≈ 1. Ngưỡng: theo D2.4, 13,8·r² > 10⁴ khi r > ~27. |
| Tương quan trung bình ≥ 0,9 | Thiên | Nesterov hoặc L-BFGS. Z-score chỉ dùng để cân thang đo, không dựa vào nó để chữa tương quan; muốn khử thì làm trắng (whitening) hoặc tăng λ. | Z-score giữ nguyên ma trận tương quan R nên κ_zscore ≈ (1 + 49ρ)/(1 − ρ): ~451 ở ρ = 0,9, ~4951 ở ρ = 0,99. GD và Adam (tiền điều kiện đường chéo) không khử được phần ngoài đường chéo, còn GD cần κ·ln(1/ε) vòng, chạm trần 10 000 khi κ ≳ 1550 (ρ ≳ 0,97). Nesterov chỉ cần √κ vòng, L-BFGS dùng thông tin độ cong. |
| Độ thưa ≥ 0,99 | Thắng | **Không trừ trung bình** (tránh z-score mặc định): giữ CSR và dùng `co_gian` (chỉ chia σ_j) khi thang đo lệch, hoặc chạy **Adam trên dữ liệu thô** (nếu không lệch tâm, tương quan thấp). | Z-score trừ trung bình biến toàn bộ số 0 thành khác 0 (mật độ tăng ~100×), phá cấu trúc CSR: bộ nhớ lưu `X` phình ngay **25–50×** (D5.4), còn chi phí mỗi vòng tăng từ O(nnz + n) lên O(nd). Ở cỡ bài toán đủ lớn (nd lớn, d lớn), mức tăng thời gian mỗi vòng vượt mức giảm số vòng của Adam (vốn tự tiền điều kiện đường chéo) và có thể cả L-BFGS, làm **tổng thời gian thực tăng** (ứng viên "lựa chọn mặc định sai", D6.1–D6.3). Trạng thái `co_gian` (`x/σ_j`) cân lại thang đo mà vẫn giữ nguyên `0/σ_j = 0`. |
| Lệch tâm \|μ\|/σ ≥ 3 **(mặc định sai)** | Tuấn | Với dữ liệu dày, dùng z-score để trừ tâm; `co_gian` không đủ. Nếu dữ liệu rất thưa, phải cân nhắc chi phí làm dày thay vì mặc định co giãn là đã xử lý lệch tâm. | Lệch tâm tạo tương quan giữa các đặc trưng và cột hệ số chặn; κ_thô tăng mạnh (D2.3), trong khi trừ trung bình đưa các đặc trưng về tâm. Ở m = 10, dự đoán κ_thô cỡ 3·10¹⁰. Lựa chọn mặc định phổ biến cho dữ liệu thưa là chỉ co giãn (`StandardScaler(with_mean=False)`, `MaxAbsScaler`, tức `co_gian`); vì không trừ trung bình nên κ vẫn rất lớn và lựa chọn đó sai khi dữ liệu lệch tâm. |

Dòng **"mặc định sai"** nhóm chọn: **lệch tâm**. Theo D2.3 và dòng trên, `co_gian` không trừ trung bình
nên κ vẫn rất lớn ở lệch tâm cao, trong khi z-score đưa κ về ~1; hiệu ứng dự kiến lớn để thấy ở
n = 2000 và không cần thêm lần chạy nào (họ lệch tâm và trạng thái `co_gian` đã có trong lưới).

Quyết định về thí nghiệm nghịch (dữ liệu thưa): giữ ở cỡ n = 2000, d = 50 như mục 6. Theo D6.1 và
D6.3, hiệu ứng "z-score làm chậm vì phá độ thưa" dự kiến quá nhỏ để thấy ở cỡ này; kết quả "không
thấy hiệu ứng" vẫn là kết quả kiểm chứng dự đoán. Không chạy lưới đầy đủ ở cỡ lớn vì vượt giới hạn
15 phút. Bổ sung: đo thời gian mỗi vòng (số vòng cố định, không cần hội tụ) ở 1–2 cỡ n·d lớn hơn
để thấy xu hướng tiệm cận.

## Phân công điền (tóm tắt)

| Người | Câu |
| --- | --- |
| Thông | D2.1–D2.4, D6.2, D6.3, dòng "tỉ lệ thang đo" của D8.2 |
| Tuấn | D3.1–D3.3, D7.1, D8.1, dòng "lệch tâm" của D8.2 |
| Thiên | D4.1–D4.5, D7.2, D7.3, dòng "tương quan" của D8.2 |
| Thắng | D5.1–D5.4, D6.1, dòng "độ thưa" của D8.2 |

Họp chốt: cả nhóm đọc chéo toàn bộ, thống nhất D8.1 và chọn dòng "mặc định sai" ở D8.2.
