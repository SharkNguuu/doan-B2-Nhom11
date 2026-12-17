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

**Vì sao logistic cần nhiều vòng hơn tuyến tính dù κ gần bằng nhau.** Sau z-score, tuyến tính cần
7 vòng còn logistic cần 11–17 vòng, dù κ chỉ 1,8–2,5 ở cả hai. κ chỉ so độ cong giữa các hướng,
còn thứ quyết định tốc độ là λᵢ/L, tức độ cong thật so với L dùng để chọn bước. Ở logistic, L bị
chọn quá lớn so với độ cong thật.

Nhóm lấy L từ cận p(1 − p) ≤ 1/4. Với |η| ≈ 1 thì p ≈ 0,73 và p(1 − p) ≈ 0,20; lấy trung bình
trên các mẫu có |η| phân tán quanh 1 thì thường được khoảng 0,17–0,21. So với cận 1/4, L lớn hơn
độ cong thật khoảng 1,2–1,5 lần, nên bước 1/L ngắn hơn cần thiết khoảng 20–35 %. Đo trực tiếp
trên dữ liệu khám phá, L/λ_max(H(θ*)) bằng 1,23–1,45 ở hầu hết cấu hình (cao nhất 2,08 ở
ρ = 0,99). Tuyến tính không gặp vấn đề này: Hessian là XᵀX/n cố định và L là chính xác.

Mọi tỉ số λᵢ/L vì vậy bị nhân với khoảng 0,8, kể cả ở hướng nhanh, và hướng nhanh không còn bị
triệt tiêu gần hết sau một vòng:

| | Hệ số co của eᵢ (tuyến tính → logistic) | Số vòng để f giảm 10⁶ lần (tuyến tính → logistic) |
| --- | --- | --- |
| Khối giữa phổ | 0,25 → khoảng 0,4 | khoảng 5 → khoảng 7–8 |
| Hướng xấu nhất | 0,47 → khoảng 0,58 | khoảng 9 → khoảng 13 |

Khối giữa phổ co chậm hơn, và 11–17 vòng của logistic khớp với cách tính này.

Hessian logistic còn đổi theo θ. Gần θ₀ (θ₀ nhỏ nên η ≈ 0, p ≈ 0,5) ta có p(1 − p) ≈ 1/4, đúng
bằng cận: độ cong lớn nhất và bước 1/L vừa khít. Càng tới gần θ*, |η| càng lớn, p(1 − p) càng
nhỏ, nên độ cong giảm. Số liệu khớp với điều này: L/λ_max(H(θ₀)) chỉ 1,06–1,15 ở 8/11 cấu hình (cao hơn ở ρ = 0,9,
ρ = 0,99 và độ thưa 0,99), và μ tại θ₀ lớn hơn μ tại θ* ở cả 11 cấu hình (cũng như ở cả 5 hạt giống trong thí nghiệm của Tuấn). Hệ quả là GD
chạy nhanh ở đầu rồi chậm dần khi tới gần nghiệm. κ tại θ* chỉ mô tả giai đoạn cuối, và vì là tỉ
số L(θ*)/μ(θ*) nên nó không thấy được độ lệch giữa L dùng để chọn bước và độ cong thật. Để so
sánh logistic với tuyến tính, nên báo μ(θ*)/L_dùng hoặc λᵢ(θ*)/L_dùng thay cho κ.

**Lượt chạm trần: nhãn che mất khoảng cách tới đích.** Hai lượt cùng bị ghi "chạm trần" có thể ở
hai tình huống hoàn toàn khác nhau:

- `co_gian`, lệch tâm 1 (tuyến tính): độ hụt cuối 1,2·10⁻⁶, gần như xong. Với κ ≈ 2,9·10³, ngoại
  suy cho thấy chỉ cần thêm khoảng (κ/2)·ln(1,2) ≈ 260 vòng.
- GD ở dữ liệu thô, r = 1000: độ hụt cuối 0,31, mới đi được một quãng ngắn và còn cần hàng triệu
  vòng (xem dưới).

So "sai số GD với L-BFGS" bằng `hut_cuoi` là đặt một nghiệm đã hội tụ cạnh một nghiệm bị cắt ngang
vì hết vòng. Con số của GD khi đó phản ánh mức trần nhóm tự chọn, không phải độ chính xác GD đạt
được; đổi trần thì chênh lệch cũng đổi theo. Muốn so công bằng có hai cách: cùng ngưỡng (số vòng
để đạt 10⁻⁶) hoặc cùng ngân sách (độ hụt sau cùng số vòng hay cùng thời gian), và phải nói rõ
đang dùng cách nào.

**Ngoại suy số vòng còn cần.** Ở giai đoạn tiệm cận, số vòng còn cần xấp xỉ
ln(hụt hiện tại/10⁻⁶) / (−2·ln(1 − μ/L)) ≈ (κ/2)·ln(hụt/10⁻⁶). Cách này dựa trên ba giả định:
hàm gần bậc hai (Hessian gần như không đổi); đã vào giai đoạn tiệm cận (đường log(hụt) đã thẳng
và hướng chậm nhất chi phối); bước cố định, μ/L không đổi. Không nên tin ngoại suy khi đường
log(hụt) còn cong (các hướng nhanh vẫn đang co); với logistic, vì μ giảm dần khi tới gần θ* nên độ
dốc ngày càng thoải và ngoại suy cho kết quả quá lạc quan; khi dùng line search hoặc bước thích
nghi; hoặc khi đã chạm sàn sai số số học.

Áp vào GD ở r = 1000 (κ ≈ 10⁶): (10⁶/2)·ln(0,31/10⁻⁶) ≈ 5·10⁵ × 12,6 ≈ 6·10⁶ vòng. Lượt này cũng
chưa vào giai đoạn tiệm cận: theo tốc độ tiệm cận, 10⁴ vòng chỉ giảm độ hụt khoảng e^(−0,02),
tức khoảng 2 %. Vậy mức giảm 3 lần quan sát được là của các hướng nhanh. Lấy độ dốc hiện tại của
đường cong để ngoại suy sẽ đánh giá thấp số vòng còn cần, nên ở đây phải dùng κ. Lượt `co_gian`
lệch tâm 1 thì ngược lại: đường log(hụt) ở cuối đã thẳng và chỉ còn một đoạn ngắn, nên ngoại suy
đáng tin.

**Cách trình bày.** Nhóm báo cả hai đại lượng, vì mỗi đại lượng trả lời một câu hỏi riêng: cận
dưới "≥ 10 000" cho biết lượt đó bị cắt bởi trần, còn `hut_cuoi` cho biết nó trượt sát ngưỡng hay
còn rất xa. Trong bảng ghi dạng "≥ 10 000 (hụt 0,31)"; nếu có số vòng ngoại suy thì ghi rõ là ước
lượng kèm các giả định trên. Không lấy trung bình lẫn giá trị bị kiểm duyệt với giá trị thật. Tỉ
số thô/zscore có dính lượt chạm trần được ghi là cận dưới "≥ X lần" (cột `ti_so_vong_can_duoi`
trong bảng khoảng tin cậy).

**Độ dốc log–log của số vòng theo κ.** Hồi quy log(số vòng) theo log κ trên các lượt hội tụ cho độ
dốc 1,05 (tuyến tính) và 1,02 (logistic). Con số "≈ 1" này nhiều khả năng là sự bù trừ tình cờ
giữa hai hiệu ứng ngược chiều, không phải xác nhận trực tiếp luật số vòng ∝ κ.

*Cụm κ nhỏ đẩy độ dốc lên.* Với κ nhỏ, số vòng ≈ ln(1/ε)/(−2·ln(1 − 1/κ)). Đặt
g(κ) = −ln(1 − 1/κ); độ dốc cục bộ là 1/((κ − 1)·g(κ)):

| κ | Độ dốc cục bộ |
| --- | --- |
| tiến về 1 | tăng không giới hạn |
| 2 | 1/(1·0,693) ≈ 1,44 |
| 3 | 1/(2·0,405) ≈ 1,23 |
| rất lớn | tiến về 1 từ phía trên |

Trong 20 điểm dùng để hồi quy của mỗi mô hình, 12–15 điểm nằm ở κ < 3, nên độ dốc chung bị kéo
lên trên 1.

*Vùng κ vừa kéo độ dốc xuống.* Chỉ lấy các điểm có κ ≥ 3, độ dốc còn 0,89 (tuyến tính, 5 điểm)
và 1,03 (logistic, 8 điểm). Độ dốc dưới 1 ở vùng này khớp với các lý do ở trên: dừng theo f và
sai số trải trên khối giữa phổ khiến số vòng tăng chậm hơn κ. Thí nghiệm hàm bậc hai của Tuấn, nơi
κ được đặt trực tiếp từ 1 đến 1000 và không bị tương quan, độ thưa hay trần xen vào, cho độ dốc
0,846 với GD, cùng chiều với nhận xét này.

*Việc loại lượt chạm trần.* 13 lượt chạm trần bị loại đều có κ ≥ 2,9·10³, còn mọi lượt có κ ≤ 600
đều hội tụ. Với một hạt giống mỗi cấu hình, việc loại bỏ vì thế gần như tương đương với cắt theo
κ, nên nó ít làm chệch độ dốc. Cái giá là mất vùng κ lớn, nơi độ dốc lý thuyết tiến về 1. Nếu có
nhiều hạt giống ở cùng một κ sát trần, việc chỉ giữ các lượt lọt dưới trần mới gây chệch xuống
rõ rệt (cắt theo biến phụ thuộc).

*Các điểm không độc lập.* Các cặp `zscore`/`co_gian` gần như trùng nhau (ví dụ ρ = 0,9: κ 601 và
603, số vòng 2608 và 2606), và ở họ thang đo mọi điểm `zscore` chồng lên nhau tại κ ≈ 1,8. Chúng
làm n tăng nhưng không giúp xác định độ dốc, nên số quan sát hiệu dụng ít hơn 20 nhiều và khoảng
tin cậy OLS sẽ hẹp giả tạo.

*Cách báo.* Nhóm gộp các điểm trùng thành một điểm cho mỗi cấu hình riêng biệt, nói rõ khoảng κ
dùng để ước lượng, coi lượt chạm trần là dữ liệu kiểm duyệt (ghi "≥") thay vì âm thầm bỏ đi, và
tính khoảng tin cậy bằng bootstrap theo cụm (theo cấu hình). Ngoài luật lũy thừa, có thể khớp
thẳng mô hình số vòng ≈ c/g(κ), hoặc báo độ dốc cục bộ theo từng vùng κ. Kiểm tra sạch nhất cho
quan hệ số vòng–κ là thí nghiệm hàm bậc hai với κ đặt trực tiếp.
