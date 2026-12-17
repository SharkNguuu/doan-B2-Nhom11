# NHÁP — Mục 3.2 Sai số dừng tối ưu (Thông)

<!-- Tệp nháp tạm: khi PR #12 gộp và mục 3 có khung 3.1/3.2/3.3 trên main, chuyển nội dung
     này vào report/bao_cao.md mục 3.2 rồi XOÁ tệp này. Số liệu hiện lấy từ results_kham_pha/
     (1 hạt giống); thay bằng số trong results/ khi run_all chạy được. -->

### 3.2. Sai số dừng tối ưu

**Vì sao số vòng GD thực tế ít hơn nhiều so với cận κ·ln(1/ε).** Ví dụ ở r = 10 (κ ≈ 110), cận
là khoảng 1500 vòng nhưng GD chỉ cần 535; sau z-score (κ ≈ 1,8), cận là khoảng 25 vòng nhưng GD
chỉ cần 7. Cận κ·ln(1/ε) bi quan theo ba cách cộng dồn: nó đo tham số thay vì f, giả định
trường hợp xấu nhất, và dùng một xấp xỉ chỉ đúng khi κ lớn.

*Đo theo f thay vì tham số.* Gần nghiệm, f(θ) − f* ≈ ½Σᵢλᵢeᵢ², với eᵢ là sai số theo hướng riêng
i. Hướng chậm đóng góp rất ít vào f vì eᵢ bị nhân với trọng số λᵢ nhỏ, nên tiêu chí dừng theo f
chấp nhận được sai số còn khá lớn ở hướng chậm. Riêng việc chuyển từ tham số sang f đã làm cận
giảm một nửa: mỗi vòng, thành phần của f ở hướng xấu nhất co theo (1 − 1/κ)², nên chỉ cần khoảng
(κ/2)·ln(1/ε) ≈ 750 vòng thay vì 1500.

*Không cần mọi hướng cùng co 10⁶ lần*, chỉ cần tổng có trọng số Σλᵢeᵢ² giảm 10⁶ lần:

- các hướng có λ lớn chiếm phần lớn độ hụt ban đầu và gần như bị triệt tiêu sau vài vòng;
- các hướng chậm vốn chỉ chiếm phần nhỏ trong f(θ₀) − f*, nên chúng co ít hơn 10⁶ lần vẫn đủ;
- cận còn giả định toàn bộ sai số ban đầu nằm đúng trên hướng λ_min. Khi khởi tạo ngẫu nhiên,
  sai số trải đều trên nhiều hướng, và chỉ rất ít trị riêng nằm sát mép λ_min.

Vì vậy số vòng thực tế do khối trị riêng ở giữa phổ quyết định, không phải do trị riêng nhỏ nhất.

*Trường hợp sau z-score.* Với bước 1/L, mỗi hướng co theo hệ số |1 − λᵢ/L|. Phổ sau z-score nằm
trong khoảng [0,71; 1,34] (Marchenko–Pastur, d/n = 50/2000):

| Trường hợp | Hệ số co của eᵢ | Hệ số co của f | Số vòng để f giảm 10⁶ lần |
| --- | --- | --- | --- |
| Hướng xấu nhất (λ = 0,71) | 1 − 0,71/1,34 ≈ 0,47 | 0,47² ≈ 0,22 | 6/log₁₀(1/0,22) ≈ 9 |
| Khối giữa phổ (λ ≈ 1) | 1 − 1/1,34 ≈ 0,25 | ≈ 0,06 | khoảng 5 |

Thực tế (7 vòng) nằm giữa hai mức này.

**Dự đoán D2.4 sai ở đâu.** D2.4 đoán 20–30 vòng vì lấy κ·ln(1/ε) ≈ 1,8 × 13,8 ≈ 25. Lần lượt bỏ
từng chỗ bi quan:

1. Xấp xỉ −ln(1 − 1/κ) ≈ 1/κ chỉ đúng khi κ lớn. Ở κ ≈ 1,8, giá trị đúng là −ln(0,47) ≈ 0,76,
   so với 1/κ ≈ 0,55. Dùng tốc độ đúng thì cận còn khoảng 13,8/0,76 ≈ 18 vòng.
2. Đo theo f thay vì tham số (bình phương hệ số co) giảm tiếp xuống khoảng 9 vòng.
3. Sai số trải trên khối giữa phổ, không dồn hết vào hướng λ_min, đưa con số về khoảng 7 vòng.
