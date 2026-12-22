# Chuẩn hoá đặc trưng đổi điều gì — Báo cáo đồ án B2

**Nhóm 11** · Môn Phương pháp số cho Khoa học Dữ liệu

Trần Ngọc Thông · Đồng Thanh Tuấn · Lương Trọng Thiên · Vũ Văn Thắng

<!-- Tối đa 12 trang. Mục 3 + 4 + 5 >= một nửa số trang. Mọi con số phải tìm được trong results/. -->

## 1. Bài toán, dữ liệu và sự thật đối chứng

<!-- Phụ trách: Thông. Số đo: results/chi_tiet_luoi.csv (5 hạt giống), đã khớp bản chốt
     19/12. -->

### 1.1. Bài toán

Cho $X\in\mathbb{R}^{n\times d}$ ($n=2\,000$, $d=50$) và nhãn $y$, ta cực tiểu

$$
f(w,b)=\frac1n\sum_{i=1}^{n}\ell(x_i^\top w+b,\,y_i)+\frac{\lambda}{2}\Vert w\Vert_2^2,\qquad \lambda=10^{-4},
$$

với $\ell(z,y)=\frac12(z-y)^2$ (hồi quy tuyến tính) hoặc $\ell(z,y)=\log(1+e^z)-yz$, $y\in\{0,1\}$ (hồi
quy logistic). Hệ số chặn b không bị phạt.

**Phạt luôn tính trên hệ số gốc w.** Nếu ở z-score ta phạt thẳng hệ số mới vⱼ = σⱼwⱼ thì mỗi wⱼ
thực chất chịu mức phạt λσⱼ². Với r = 1000, cột có σⱼ = 1000 bị phạt nặng gấp 10⁶ lần cột có
σⱼ = 1, nên θ* và f* đổi theo. Chênh lệch số vòng khi đó trộn hiệu ứng điều kiện hoá (thứ cần đo)
với việc chuyển sang một bài toán khác. Vì vậy ở z-score nhóm phạt (λ/2)Σⱼ(vⱼ/σⱼ)², để mọi trạng
thái có cùng θ* và f*. Cách thông dụng "`StandardScaler` rồi `Ridge`" phạt v, tức là chọn một mô
hình khác, nên không dùng được cho phép so sánh này.

### 1.2. Ba trạng thái chuẩn hoá

| Trạng thái | Biến đổi | Đổi hệ số | Giữ độ thưa? |
| --- | --- | --- | --- |
| `tho` | x' = x | v = w, c = b | có |
| `zscore` | x' = (x − μ)/σ | v = σ ⊙ w, c = b + μᵀw | không |
| `co_gian` | x' = x/σ | v = σ ⊙ w, c = b | có |

Đây chỉ là đổi biến: tại mỗi θ gốc, f ở ba trạng thái bằng nhau (test
`test_f_bat_bien_qua_chuan_hoa`). Chỉ Hessian và κ thay đổi.

### 1.3. Dữ liệu tổng hợp

Mỗi cột sinh theo xⱼ = σⱼ(Zⱼ + m), với Zⱼ = √ρ·g + √(1 − ρ)·eⱼ (g chung cho mọi cột; g, eⱼ ~ N(0, 1)
độc lập) và σⱼ trải đều trên thang log từ 1 tới r. Sau đó mỗi phần tử bị đặt bằng 0 với xác suất s
và lưu dạng CSR khi s > 0. Cấu hình gốc là r = 100, ρ = 0, s = 0, m = 0. Mỗi họ đổi đúng một đặc
tính:

| Họ | Mức danh nghĩa | Đo lại trên mẫu (trung vị 5 hạt giống) |
| --- | --- | --- |
| thang đo r | 1; 10; 100; 1000 | 1,07; 9,92; 97,4; 1015 |
| tương quan ρ | 0; 0,5; 0,9; 0,99 | 0,018; 0,497; 0,900; 0,990 |
| độ thưa s | 0; 0,9; 0,99 | 0; 0,899; 0,990 |
| lệch tâm m (theo σ) | 0; 1; 10 | 0,062; 1,05; 10,3 |

Tổng cộng 11 cấu hình × 2 mô hình × 3 trạng thái × 4 thuật toán × 5 hạt giống = 1320 lượt chạy.

**Nhãn sinh từ X đã z-score**: $\eta=X_{\rm zscore}v+b$ với $v\sim N(0,I/d)$. Nhãn tuyến tính là
$\eta+0{,}5\,\varepsilon$, nhãn logistic lấy từ $\mathrm{Bernoulli}(\mathrm{sigmoid}(\eta))$. Nếu sinh từ X thô, Var(η) = Σⱼσⱼ²vⱼ² tăng tới cỡ 10⁶ khi
r = 1000. Nhãn logistic lúc đó gần như tách được, sigmoid bão hoà, và bài toán hội tụ chậm vì lý do
khác chứ không phải vì thang đo. Sinh nhãn từ X đã chuẩn hoá giữ phân phối của η giống nhau ở mọi
r, nên chênh lệch số vòng quy được cho thang đo.

**Cấu hình gốc là r = 100, không phải r = 1.** Ở r = 1 chuẩn hoá không cải thiện κ, nên câu hỏi
"lợi về điều kiện hoá có đáng để mất độ thưa không" có đáp án hiển nhiên. Ở r = 100, gần với dữ
liệu có các cột khác đơn vị, chuẩn hoá vừa có lợi vừa có giá. Mặt trái là GD trên dữ liệu thô chạm
trần 10 000 vòng ở cả 9 cấu hình có r ≥ 100. Tỉ số thô/z-score ở đó chỉ là cận dưới; mục 3.2 và
7.3 nêu cách xử lý.

**Hai chỗ số đo lệch danh nghĩa** đều do mẫu hữu hạn:

- ρ đo ≈ 0,018 khi ρ = 0, vì đây là trung bình của |hệ số tương quan mẫu|, có kỳ vọng
  √(2/π)/√n ≈ 0,018 ngay cả khi các cột độc lập.
- Ở s = 0,99, r đo có trung vị 122 (từ 102 đến 162). Mỗi cột chỉ còn khoảng 20 số khác 0 nên σ
  ước lượng kém, và tỉ số max σ/min σ khuếch đại sai số này theo chiều tăng. κ của dữ liệu thô vì
  vậy cao hơn cấu hình gốc 1,55 lần (1,60·10⁴ so với 1,03·10⁴, tuyến tính). So các trạng thái trong
  cùng cấu hình không bị ảnh hưởng, còn so họ thưa với họ đặc thì phải dùng r và κ đo được.

### 1.4. Sự thật đối chứng

Nghiệm θ* được giải trong hệ z-score, nơi bài toán có điều kiện tốt hơn, rồi đổi về hệ gốc: tuyến
tính dùng `numpy.linalg.lstsq` trên ma trận ghép phạt; logistic dùng
`scipy.optimize.minimize(method="trust-exact")` với Hessian giải tích. Mọi thuật toán dùng chung
một tiêu chuẩn dừng: độ hụt tương đối (f(θₖ) − f*)/(f(θ₀) − f*) ≤ 10⁻⁶, hoặc đủ 10 000 vòng. Độ hụt
này không phụ thuộc hệ toạ độ nên công bằng giữa ba trạng thái, khác với chuẩn gradient. Nếu
f(θₖ) < f* quá 10⁻⁹ thì chương trình báo lỗi (test `test_bo_dung_bat_loi_f_sao_sai`). Sai số của
chính θ* được đánh giá ở mục 3.1.

## 2. Các phương án số học được so sánh

Bốn thuật toán trong `src/b2/thuat_toan.py` dùng cùng điểm đầu sau khi quy về
hệ gốc và cùng bộ dừng `BoDung` (mục 1.4). Nhóm tự cài GD, Nesterov và Adam
bằng NumPy 2.5.3. L-BFGS dùng SciPy 1.18.1. Gọi $g_k=\nabla f(\theta_k)$.

### 2.1. Hạ gradient (GD) — Trần Ngọc Thông

GD cập nhật $\theta_{k+1}=\theta_k-g_k/L$. Với hồi quy tuyến tính, $L$ và $\mu$
là trị riêng lớn nhất và nhỏ nhất của Hessian, kể cả phần phạt. Theo hướng có
trị riêng $\lambda_i$, mỗi bước nhân sai số tham số với $1-\lambda_i/L$.
Khi $\kappa=L/\mu$ lớn, hướng ít cong nhất chỉ giảm một phần $1/\kappa$ mỗi
vòng. Với logistic, nhóm dùng $p_i(1-p_i)\leq 1/4$ để tính cận trên toàn cục $L$.

### 2.2. Gia tốc Nesterov — Đồng Thanh Tuấn

Đặt $\theta_{-1}=\theta_0$. Nesterov ngoại suy theo bước vừa đi rồi tính
gradient tại điểm nhìn trước $y_k$.

$$
\beta=\frac{1-\sqrt{\mu/L}}{1+\sqrt{\mu/L}},\qquad
y_k=\theta_k+\beta(\theta_k-\theta_{k-1}),\qquad
\theta_{k+1}=y_k-\frac{\nabla f(y_k)}{L}.
$$

Trên hàm bậc hai, động lượng tích luỹ dịch chuyển theo hướng chậm. Theo hướng
$\mu$, phương trình đặc trưng có nghiệm kép $1-1/\sqrt{\kappa}$. Cận số vòng
để đạt độ hụt tương đối $\varepsilon$ giảm từ $O(\kappa\log(1/\varepsilon))$
của GD xuống $O(\sqrt{\kappa}\log(1/\varepsilon))$.

Trên hàm bậc hai ($d=50$, hạt 20262) với $\kappa=10,30,100,1000$,
Nesterov lần lượt cần 18, 29, 56, 135 vòng, GD cần 48,
119, 401, 2295 vòng. Độ dốc log–log tương ứng theo $\sqrt{\kappa}$ và
$\kappa$ là 0,882 và 0,846 (`nesterov_quet_kappa.csv`). Tại $\kappa=100$,
độ dốc log độ hụt là −0,207, gần $2\log(1-1/\sqrt{\kappa})$ vì độ hụt
phụ thuộc bậc hai vào sai số tham số.

Với logistic, $\mu=\lambda_{\min}(H(\theta^*))$ chỉ phản ánh độ cong gần
nghiệm. Trọng số $p_i(1-p_i)$ có thể tiến về 0 và hệ số chặn không chịu
phạt. Vì thế $L/\mu$ có thể lớn hơn $\kappa(H(\theta^*))$ và cận số vòng
chưa được bảo đảm trên toàn quỹ đạo. Ở cấu hình gốc, $\mu$ tại nghiệm nhỏ
hơn tại điểm đầu trên cả 5 hạt trong từng hệ. Dùng giá trị tại nghiệm giảm
trung vị số vòng từ 1301 xuống 939 trên dữ liệu thô và từ 12 xuống 8 ở cả
hai cách chuẩn hoá. Cả 30 lần đều đạt ngưỡng, phù hợp với dự đoán D3.3
(`nesterov_anh_huong_mu.csv`).

### 2.3. Adam — Lương Trọng Thiên

Adam lấy trung bình trượt của gradient toàn bộ mẫu và bình phương từng thành
phần với hệ số 0,9 và 0,999. Sau hiệu chỉnh độ chệch do khởi tạo bằng 0,
bước cập nhật là $-\alpha\hat m_k/(\sqrt{\hat v_k}+10^{-8})$ theo từng
toạ độ. Cách này bù chênh lệch thang đo nhưng không khử tương quan giữa các cột.
Với từng cấu hình, mô hình và trạng thái, nhóm thử $\alpha$ bằng 0,001, 0,01,
0,1 và 1 trên hạt riêng 999. Chọn bước hội tụ ít vòng nhất. Nếu tất cả đều
chạm trần, chọn bước có độ hụt cuối nhỏ nhất.

### 2.4. L-BFGS — Vũ Văn Thắng

Nhóm gọi `scipy.optimize.minimize(method="L-BFGS-B", jac=True)` với biến
không ràng buộc. Thuật toán lưu tối đa 10 cặp thay đổi tham số và gradient
để xấp xỉ tác dụng của nghịch đảo Hessian lên gradient. Tìm kiếm dọc hướng
có thể tốn nhiều lần tính gradient cho một bước. Nhóm đặt `ftol=gtol=0` và
gọi bộ dừng chung qua `callback` sau mỗi bước được chấp nhận.

## 3. Độ chính xác: sai số đo được và nguồn gốc

| Nguồn | Cách đọc `nesterov_ba_nguon_sai_so.csv` trên cấu hình gốc |
|---|---|
| Nghiệm đối chứng | Chuẩn vô cùng của gradient trong từng hệ. Với tuyến tính, so thêm $\Vert\theta_{\rm lstsq}-\theta_{\rm trust}\Vert_2/\Vert\theta_{\rm lstsq}\Vert_2$ trên hệ gốc. |
| Dừng tối ưu | $f(x_k)-f^*$ bằng `hut_cuoi` nhân với $f(x_0)-f^*$. Phân biệt lần đạt ngưỡng với lần chạm trần qua `hoi_tu`. |
| Làm tròn | $\epsilon_{64}\kappa$ ước lượng độ nhạy tương đối. Khi đại lượng này gần ngưỡng dừng, cần kiểm tra độ chính xác của nghiệm trước khi quy sai lệch cho thuật toán. |

Mọi số liệu trong báo cáo lấy từ `results/`, sinh bằng
`python scripts/run_all.py --config config.yaml`.

### 3.1. Sai số nghiệm đối chứng

Nhóm giải trên hệ z-score, điều chỉnh trọng số phạt theo từng cột, rồi đổi nghiệm
về hệ gốc. Tuyến tính dùng `numpy.linalg.lstsq` trên hệ tăng cường. Logistic dùng
`scipy.optimize.minimize` với `trust-exact`, gradient và Hessian giải tích.
Phiên bản NumPy và SciPy được ghi trong `nhat_ky.log`.

Với logistic, bộ giải vẫn nhắm tới `gtol = 1e-12`. Khi độ giảm dự đoán quá nhỏ
để phân biệt bằng số thực máy, bộ giải có thể dừng sớm. Nhóm nới ngưỡng **hậu kiểm**
trên hệ z-score từ $10^{-10}$ lên $10^{-8}$ để giữ các nghiệm có gradient đủ nhỏ
trong trường hợp này. Trên hệ gốc, `grad_inf_theta_sao` trong `chi_tiet_luoi.csv`
đo lại $\|\nabla f(\theta^*)\|_\infty$. Phép đổi biến làm thay đổi chuẩn gradient,
nên cần báo riêng số đo này khi đối chiếu dự đoán D3.4.

**Đối chiếu D3.4.** Đếm mỗi cặp cấu hình và hạt một lần trong
`chi_tiet_luoi.csv`, mỗi mô hình có 55 nghiệm. Trên hệ gốc, chuẩn gradient
nằm trong khoảng $6{,}59\times10^{-16}$ đến $2{,}67\times10^{-12}$ với
tuyến tính và $5{,}33\times10^{-17}$ đến $1{,}97\times10^{-6}$ với logistic.
Có **23/55** nghiệm logistic vượt dự đoán $10^{-10}$. Giá trị lớn nhất
ứng với lệch tâm 10, hạt 0. Khi đổi về hệ gốc, gradient theo trọng số có
thêm thành phần bằng trung bình cột nhân với gradient theo hệ số chặn.
Vì vậy lệch tâm lớn có thể khuếch đại sai số đo được.

Riêng trên cấu hình gốc, sai khác tương đối lớn nhất giữa hai nghiệm tuyến
tính là $1{,}69\times10^{-15}$.

**Sai số này đủ nhỏ để tin ngưỡng dừng.** Gần cực tiểu, f(θ) − f* ≲ ‖g‖₂²/(2μ). Trong hệ z-score
‖g‖∞ ≤ 10⁻⁸ nên ‖g‖₂ ≤ √51·10⁻⁸ ≈ 7·10⁻⁸. Trường hợp xấu nhất là logistic ở độ thưa 0,99 (hạt 2),
có μ = 3,7·10⁻⁵ (cột `mu`): f* lệch khoảng 7·10⁻¹¹. Với logistic, đây là **ước lượng** chứ không
phải cận chặt, vì μ lấy từ Hessian tại θ* và chỉ phản ánh độ cong gần nghiệm. Ngưỡng dừng tuyệt đối
là 10⁻⁶·(f(θ₀) − f*). Ngay cả khi f(θ₀) − f* chỉ bằng 0,01, nhỏ hơn ở mọi lượt thật, ngưỡng này vẫn
lớn hơn sai lệch ước lượng của f* trên hai bậc, nên sai số của θ* ít khả năng làm đổi vòng dừng.
Gradient trên hệ gốc lớn hơn 10⁻⁸ ở một số cấu hình không mâu thuẫn với điều này: theo quy tắc
chuỗi ∂f/∂wⱼ = σⱼ·∂f/∂vⱼ (khi không lệch tâm), nên cùng một điểm θ có chuẩn gradient khác nhau ở
hai hệ.

### 3.2. Sai số dừng tối ưu

<!-- Phụ trách: Thông. Số đo: results/chi_tiet_luoi.csv, trung vị 5 hạt giống; 0,846 từ
     results/nesterov_quet_kappa.csv. Đã khớp bản chốt 19/12. -->

**Số vòng GD ít hơn nhiều so với cận κ·ln(1/ε).** Ở r = 10, dữ liệu thô, tuyến tính (κ ≈ 107), cận
là khoảng 1500 vòng nhưng GD cần 644. Sau z-score ở cấu hình gốc (κ ≈ 1,84), cận là khoảng 25 vòng
nhưng GD cần 7. Dự đoán D2.4 ("20–30 vòng") sai vì dùng thẳng cận này. Cận bi quan ở ba chỗ:

1. *Xấp xỉ −ln(1 − 1/κ) ≈ 1/κ* chỉ đúng khi κ lớn. Với κ ≈ 1,84, dùng tốc độ đúng thì 25 vòng còn
   khoảng 18.
2. *Đo tham số thay vì f.* Gần nghiệm f(θ) − f* ≈ ½Σᵢλᵢeᵢ², nên f co theo bình phương hệ số co của
   eᵢ: số vòng giảm một nửa, còn khoảng 9.
3. *Giả định sai số dồn hết vào hướng $\lambda_{\min}$.* Thực tế sai số ban đầu trải trên nhiều hướng, và các
   hướng chậm có trọng số λᵢ nhỏ trong f. Số vòng do khối giữa phổ quyết định.

Kiểm tra bằng số: sau z-score, với ρ = 0 và dữ liệu đặc, phổ Hessian tuyến tính nằm trong
[0,70; 1,35]. Với bước 1/L, hướng xấu nhất co 1 − 0,70/1,35 ≈ 0,48 mỗi vòng, cần khoảng 9 vòng để f
giảm 10⁶ lần; khối giữa phổ (λ ≈ 1) co khoảng 0,26, cần khoảng 5 vòng. Số đo 6–8 vòng nằm giữa hai
mức này.

**Logistic cần nhiều vòng hơn tuyến tính dù κ gần bằng nhau.** Sau z-score ở cấu hình gốc, logistic
cần 16 vòng (κ ≈ 2,38) so với 7 của tuyến tính (κ ≈ 1,84). κ chỉ so độ cong giữa các hướng, còn tốc
độ do λᵢ/L quyết định. Với logistic, L lấy từ cận p(1 − p) ≤ 1/4, lớn hơn độ cong thật tại nghiệm:
$L/\lambda_{\max}(H(\theta^*))=L/(\mu\kappa)$ có trung vị 1,24–1,40 ở các cấu hình có ρ ≤ 0,9 và 1,68 ở ρ = 0,99. Bước 1/L
vì vậy ngắn hơn cần thiết, mọi hướng đều co chậm hơn, và ước lượng ở trên tăng từ 5–9 lên khoảng
8–13 vòng. Độ cong còn giảm dần dọc đường đi: gần θ₀ có p ≈ 0,5 nên cận gần khít, còn tới θ* thì
|η| lớn hơn và p(1 − p) nhỏ đi. Vì thế κ tại θ* chỉ mô tả giai đoạn cuối; khi so logistic với tuyến
tính nên xem μ/L.

**Nhãn "chạm trần" che mất khoảng cách tới đích.** Hai lượt tuyến tính sau cùng dừng ở 10 000 vòng:

| Lượt GD | κ | Độ hụt cuối | Ước lượng số vòng còn cần |
| --- | --- | --- | --- |
| `co_gian`, lệch tâm 1, hạt 2 | 2,7·10³ | 1,7·10⁻⁶ | khoảng 700 |
| `tho`, r = 1000, hạt 2 | 1,1·10⁶ | 0,35 | khoảng 7·10⁶ |

Cột cuối dùng công thức tiệm cận (κ/2)·ln(hụt/10⁻⁶), với giả định Hessian gần như không đổi, bước
cố định và hướng chậm nhất đã chi phối. Lượt r = 1000 chưa tới giai đoạn đó: theo tốc độ tiệm cận,
10⁴ vòng chỉ giảm độ hụt khoảng 2 %, nên phần giảm quan sát được là của các hướng nhanh. Con số
7·10⁶ vì vậy chỉ là bậc độ lớn. Với logistic, công thức còn lạc quan hơn thực tế vì độ cong giảm
dần.

Hệ quả cho cách báo cáo: `hut_cuoi` của lượt chạm trần phản ánh mức trần nhóm chọn, không phải độ
chính xác thuật toán đạt được, nên không so trực tiếp với lượt đã hội tụ. Nhóm ghi cả hai thông tin,
dạng "≥ 10 000 (hụt 0,35)", không lấy trung bình lẫn với lượt hội tụ, và báo tỉ số thô/z-score dưới
dạng cận dưới (`ti_so_vong_can_duoi`, mục 7.3).

**Số vòng tăng theo κ chậm hơn lý thuyết một chút.** Nhóm kiểm chứng trên hàm bậc hai có κ đặt trực
tiếp từ 10 đến 1000: độ dốc log–log của số vòng GD theo κ là 0,846, so với 1 theo lý thuyết, cùng
chiều với lý do 3 ở trên. Lưới chính không dùng để kiểm chứng luật này, vì ba lý do: đa số điểm hội
tụ dồn ở κ ≈ 2, nơi độ dốc cục bộ của −1/ln(1 − 1/κ) là 1,44 chứ không phải 1; các điểm `zscore` và
`co_gian` gần trùng nhau nên không độc lập; và gần như mọi lượt có κ từ 2,7·10³ trở lên đều chạm
trần.

### 3.3. Sai số làm tròn

Nhóm dùng tích $\epsilon_{64}\kappa$ để ước lượng độ nhạy với sai số làm tròn,
trong đó $\epsilon_{64}$ là epsilon máy của `float64` và $\kappa$ là số điều
kiện của Hessian tại nghiệm đối chứng. Trên **cấu hình gốc**, giá trị lớn nhất
qua hai mô hình, ba trạng thái và năm hạt là $3{,}23\times10^{-12}$, nhỏ hơn
nhiều so với ngưỡng dừng $10^{-6}$. Chỉ báo này không cho cận chặt của độ hụt
tối ưu.

## 4. Độ phức tạp và chi phí

<!-- Phụ trách: Vũ Văn Thắng (ghép phần chi phí Nesterov của Đồng Thanh Tuấn ở mục 4.1).
     Nguồn: results/chi_tiet_luoi.csv, results/chi_phi.csv, results/do_doc_log_log.csv
     và results/khoang_tin_cay.csv (bản chốt 19/12). -->

### 4.1. Chi phí mỗi vòng và bộ nhớ

Gọi $T$ là thời gian tối ưu, $K$ là số vòng cập nhật và $G$ là số lần tính gradient.
`f_va_grad` nhân với $X$ và $X^\top$, còn `f` chỉ nhân với $X$. Với $d=50$ cố định,
mỗi lần gọi tốn $O(nd)$ trên ma trận dày và $O(\mathrm{nnz}+n)$ trên CSR.

**GD và Adam** tính một gradient ban đầu và một sau mỗi lần cập nhật ($G=K+1$).
Adam thêm $O(d)$ cho hai mômen. **Nesterov** tính một gradient tại điểm ngoại suy
($G=K$) và gọi thêm `f` tại điểm mới để xét dừng. **L-BFGS** tốn $O(\ell d)$ để tính
hướng với tối đa $\ell=10$ cặp lịch sử. Mỗi lần tìm bước có thể cần nhiều gradient.

**Thời gian đến khi hội tụ** (trung vị 5 hạt, `chi_tiet_luoi.csv`). Trên bài tuyến tính
sau `zscore` với $\rho=0{,}5$, Nesterov cần 55 vòng (3,39 ms), GD cần 371 vòng (15,44 ms).
Ở cấu hình gốc sau `zscore`, 4 vòng L-BFGS mất 0,644 ms, lâu hơn 5 vòng Nesterov (0,361 ms).

**D5.1 đánh giá thấp tác động của thang đo.** Trung bình nhân tỉ số vòng `tho/zscore`
của L-BFGS (tuyến tính / logistic) đạt 78,12× / 62,02× ở $r=100$ và 714,16× / 611,22×
ở $r=1\,000$, vượt dự đoán 5–30× và 20–150×. L-BFGS khởi tạo từ $\gamma I$ và chỉ
hiệu chỉnh hạng thấp với 10 cặp lịch sử nên khó cân bằng các hướng có độ cong chênh lệch lớn.

**Chi phí mỗi vòng (D5.2).** Để lập `chi_phi.csv`, nhóm chạy lặp trên cùng dữ liệu, tắt
điều kiện dừng theo độ hụt rồi chia trung vị $T$ cho $K$ hoặc $G$ thực tế.
Ở cấu hình gốc `tho`, $T/K$ của L-BFGS gấp 2,285 lần GD trên tuyến tính (dự đoán 2–5 lần)
và 1,37 lần trên logistic. Trên tuyến tính, Adam và Nesterov vượt dự đoán
(2,23× và 2,26× so với 1,05–1,5× và 1,2–1,8×).

**Bộ nhớ (D5.4).** Với 2 000 mẫu thưa 99%, lưu $X$ cần khoảng 20 KB ở dạng CSR
($O(\mathrm{nnz}+n)$, 970 giá trị khác 0) và 800 KB ở dạng dày ($O(nd)$).
Bộ nhớ làm việc là $O(n+d)$, riêng L-BFGS cần $O(n+\ell d)$ do lưu lịch sử.
Trên lưới chính ở $n=2\,000$ (cấu hình gốc, `zscore`), đỉnh cấp phát thêm của L-BFGS
gấp 1,60 lần GD trên tuyến tính và 1,37 lần trên logistic, phù hợp với D5.4.

Nhóm dùng `tracemalloc` đo riêng đỉnh cấp phát thêm trong tối đa 50 vòng, không tính $X,y$
đã tạo sẵn (`bo_nho.csv`). Với 1 000, 2 000, 4 000 và 8 000 mẫu, cả 36 độ dốc log–log
của GD, Nesterov và Adam (0,931–0,979) đều vượt dự đoán 0,4–0,9. Với L-BFGS, cả 6 nhóm
tuyến tính (0,662–0,666) nằm trong khoảng dự đoán 0,2–0,7, còn 6 nhóm logistic (0,759–0,763)
đều vượt khoảng này. Khi $d$ cố định, bộ nhớ đỉnh xấp xỉ $a+bn$ do các vector tạm dài $n$
nên độ dốc tiến tới 1. Lịch sử và vùng làm việc của SciPy làm tăng phần cố định $a$,
khiến độ dốc của L-BFGS thấp hơn ở các cỡ mẫu khảo sát.

### 4.2. Độ dốc log–log của thời gian theo số mẫu

Với $d$, mật độ và $G/K$ cố định, chi phí tăng tuyến tính theo $n$ nên độ dốc lý thuyết là **1**.
Bảng ghi độ dốc của $T/K$ ở $r=100$ (**tuyến tính / logistic**) trên 1 000, 2 000, 4 000 và 8 000 mẫu.
GD, Adam và Nesterov đều chạy đủ 200 vòng nên $G/K$ không đổi theo $n$. Chỉ với L-BFGS
độ dốc của $T/G$ mới khác độ dốc của $T/K$.

| Độ thưa, trạng thái | GD | Nesterov | Adam | L-BFGS $T/K$ | L-BFGS $T/G$ |
|---|---:|---:|---:|---:|---:|
| 0%, `tho` | 0,917 / 0,712 | 0,641 / 0,835 | 0,767 / 0,756 | 0,728 / 0,753 | 0,720 / 0,758 |
| 0%, `zscore` | 0,700 / 0,981 | 0,735 / 0,983 | 0,829 / 0,763 | 1,000 / 0,903 | 0,704 / 0,954 |
| 0%, `co_gian` | 0,705 / 1,329 | 0,949 / 0,858 | 0,961 / 0,652 | 1,098 / 0,901 | 0,889 / 0,950 |
| 99%, `tho` | −0,093 / 0,647 | −0,085 / 0,658 | 0,199 / 0,346 | 0,108 / 0,346 | 0,116 / 0,329 |
| 99%, `zscore` | 0,468 / 0,203 | 0,430 / 0,600 | 0,439 / 0,659 | 0,310 / 0,403 | 0,346 / 0,410 |
| 99%, `co_gian` | −0,101 / 0,204 | 0,174 / 0,548 | 0,010 / 0,545 | 0,221 / 0,427 | 0,276 / 0,412 |

**Chi phí cố định và nhiễu.** Với $t(n)\approx c_0+c_1n$, độ dốc cục bộ $c_1n/(c_0+c_1n)$ thấp
khi chi phí gọi hàm $c_0$ chiếm tỉ trọng lớn. Nhiễu đo trên 4 điểm và hiệu ứng bộ nhớ đệm
có thể làm độ dốc vượt 1 hoặc âm nhẹ. Trên CSR `tho`, GD tuyến tính đạt −0,093 (sai số
chuẩn 0,177), còn logistic đạt 0,647 do tính thêm `expit` và `logaddexp` trên đủ $n$ mẫu.

**L-BFGS dừng sớm** sau 9–17 vòng trên tuyến tính `zscore` và `co_gian` ở bốn cỡ mẫu trên.
Với `zscore` dày, $G/K$ thay đổi theo $n$ (34/11 ở 4 000 mẫu, 17/10 ở 8 000 mẫu).
Vì $T/K=(T/G)(G/K)$, hai độ dốc khác nhau (1,000 và 0,704). Cả hai đều tính chi phí khởi tạo SciPy.

**D5.3 đúng một phần.** Trên dữ liệu dày, 14/18 độ dốc của GD, Nesterov và Adam nằm
trong khoảng 0,6–0,95. Với L-BFGS tuyến tính dày, chỉ `tho` đạt 0,3–0,8. Trên CSR `tho`,
2/4 độ dốc tuyến tính đạt 0,1–0,5 và cả 4 độ dốc logistic đạt 0,3–0,8.

### 4.3. Chi phí khi z-score làm mất độ thưa

Ở độ thưa 99%, bảng so sánh `zscore/tho` theo **thời gian mỗi vòng** $T/K$ (D6.1, Hình 1).
Chia tổng thời gian cho số lần tính gradient ($T/G$) chỉ làm thay đổi tỉ số của L-BFGS.

| Mô hình | Số mẫu | GD | Nesterov | Adam | L-BFGS $T/K$ | L-BFGS $T/G$ |
|---|---:|---:|---:|---:|---:|---:|
| Tuyến tính | 2 000 | 0,64× | 0,99× | 0,52× | 0,74× | 0,50× |
| Tuyến tính | 8 000 | 2,16× | 1,79× | 0,98× | 1,28× | 1,24× |
| Tuyến tính | 80 000 | 4,16× | 4,69× | 6,09× | 3,72× | 3,51× |
| Logistic | 2 000 | 0,95× | 0,75× | 1,91× | 1,29× | 0,98× |
| Logistic | 8 000 | 1,00× | 0,82× | 1,49× | 1,13× | 1,10× |

Trên tuyến tính ở 2 000 mẫu, cả bốn tỉ số theo vòng đều dưới 1, thấp hơn dự đoán.
Chi phí truy cập chỉ số CSR có thể lấn át lợi thế lưu thưa ở cỡ nhỏ (D6.3).
Ở 8 000 mẫu tuyến tính, GD và Nesterov nằm trong khoảng dự đoán 1,5–5×, Adam thấp hơn
và L-BFGS đạt dự đoán 1,1–2,5×. Trên logistic ở cùng cỡ mẫu, chỉ Adam và L-BFGS
nằm trong khoảng dự đoán 1,1–2,5×.

Ở 80 000 mẫu, `zscore` xử lý 4 000 000 phần tử, còn CSR lưu 39 969 giá trị khác 0.
Trên tuyến tính, $T/G$ khi dùng `zscore` tăng **3,51–6,09 lần** so với `tho`.

![Hình 1. Thời gian mỗi vòng trên thang log–log. Hai cỡ 20 000 và 80 000 nằm ngoài hồi quy.](../results/h4_chi_phi_log_log.png)

## 5. Ưu điểm và nhược điểm

<!-- Phụ trách: Thiên. -->

### 5.1. Adam: cơ chế và điều cần kiểm chứng

Với $g_t=\nabla f(\theta_{t-1})$, mọi phép toán theo từng toạ độ:

$$
\begin{gathered}
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\\
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad \hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
\theta_t=\theta_{t-1}-\alpha\,\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}.
\end{gathered}
$$

Nhóm dùng β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸ (`config.yaml`). ε = 10⁻⁸ giữ cố định, nhóm không khảo sát ảnh hưởng của nó (xem mục 8). Hiệu chỉnh bias (chia $1-\beta^t$) bù cho việc m, v khởi tạo bằng 0 nên bị kéo về 0 ở các vòng đầu. Cài đặt dùng gradient đầy đủ (tất định), nên mọi dao động quanh nghiệm đến từ bước học cố định chứ không phải từ nhiễu lấy mẫu.

**Chọn bước học.** α được dò trên lưới {10⁻³, 10⁻², 10⁻¹, 1}, riêng cho từng trạng thái, cùng lưới và cùng trần vòng, trên hạt giống riêng (999) không dùng lại để đánh giá. Tiêu chí: trong các bước hội tụ lấy bước có ít vòng nhất; nếu không bước nào hội tụ thì lấy bước có độ hụt cuối nhỏ nhất. Ở z-score, 21/22 trường hợp chọn 0,1 (riêng tuyến tính ở ρ = 0,99 chọn 0,01), đúng dự đoán D4.5. Vì mỗi trạng thái được dò bước riêng, tỉ số thô/z-score của Adam so sánh hai trạng thái đã được tinh chỉnh tốt nhất trên lưới. Tiêu chí có điểm yếu: 7/66 trường hợp chọn rơi vào biên lưới (5 lần 10⁻³, 2 lần 1), nên lưới có thể chưa đủ rộng ở hai phía. Quan trọng hơn, α chỉ được dò trên một hạt giống rồi dùng cho cả 5 hạt đánh giá. Nếu hạt dò cho ra 0,1 thay vì 0,01, các lượt logistic trên dữ liệu thô có thể chuyển từ hội tụ sang chạm trần. Vì vậy độ lớn tỉ số thô/z-score của Adam chỉ ứng với một lần chọn bước; nhóm chưa khảo sát độ nhạy này một cách hệ thống.

**Vì sao Adam ít nhạy thang đo hơn GD.** Nhân gradient của toạ độ j với hằng số $c_j$ làm tử $\hat m_j$ và mẫu $\sqrt{\hat v_j}$ cùng nhân $c_j$, nên bước không đổi (khi ε đủ nhỏ). Ở vòng đầu (k = 1) có $\hat m=g$ và $\hat v=g^2$, nên bước là $\alpha g/(|g|+\varepsilon)\approx\alpha\,\mathrm{sign}(g)$: mọi toạ độ dịch cỡ α bất kể gradient lớn hay nhỏ. Chia cho $\sqrt{\hat v_j}$ là một tiền điều kiện **đường chéo**, có tác dụng gần như chia mỗi cột cho $\sigma_j$. Nhưng Adam không bất biến theo cách tham số hoá: bước mỗi toạ độ cỡ α trong không gian w, còn $w^*_j\propto1/\sigma_j$. Ở dữ liệu thô, cột có σ lớn có w* rất nhỏ nên bước α dễ vượt nghiệm; vì vậy thô vẫn chậm hơn z-score một chút (dự đoán D4.1).

**Vì sao không sửa được tương quan và lệch tâm.** Tiền điều kiện đường chéo chỉ xử lý được chênh lệch thang đo. Phần ngoài đường chéo của ma trận tương quan R vẫn còn, nên $\kappa\approx(1+49\rho)/(1-\rho)$ không đổi (D2.2). Sau z-score, số vòng trung vị của Adam (tuyến tính) vẫn tăng 126 → 131 → 278 → 2354 khi ρ = 0; 0,5; 0,9; 0,99, đúng phần chính của D4.2. Lệch tâm m làm các cột gần cùng hướng với cột hệ số chặn, tương đương tương quan hiệu dụng $\rho_{\rm eff}=m^2/(1+m^2)$ (D4.3), nên Adam ở dữ liệu thô vẫn bị ảnh hưởng; trừ trung bình (z-score) mới sửa được.

**Một hành vi chỉ có ở Adam.** *Bước cố định không đảm bảo đạt 10⁻⁶.* Khi g → 0, tỉ số $\hat m/\sqrt{\hat v}$ không nhất thiết → 0 nên bước vẫn cỡ α, và Adam dao động quanh nghiệm thay vì hội tụ chính xác. Nhóm báo các lượt Adam chạm trần kèm `hut_cuoi` để phân biệt "trượt sát ngưỡng" với "còn rất xa" (mục 3.2).

**Kiểm chứng** (Adam, tuyến tính; khoảng tin cậy 95%):

| Họ | Quan sát (thô → z-score) | So với dự đoán |
| --- | --- | --- |
| Thang đo r = 100 | 218 → 126 vòng, tỉ số 1,90 [1,04; 3,49] | Đúng chiều: Adam kém nhạy hơn GD rất nhiều (GD ≥ 1434). Nhỏ hơn D4.1: cả họ thang đo chỉ 1,0–8,0, dự đoán vài đến vài chục lần |
| Tương quan ρ = 0,9 | 1914 → 278 vòng, tỉ số 6,32 [5,21; 7,67] | Ở mép trên của D4.2 (dự đoán hai trạng thái gần nhau, cỡ 1–vài lần) |
| Lệch tâm m = 10 | thô chạm trần cả 5 hạt → 123 vòng, tỉ số ≥ 81 | Đúng D4.3: bị ảnh hưởng mạnh, z-score sửa được |

Ở r = 100, tuyến tính, khoảng tin cậy chỉ vừa vượt 1, nên z-score giúp Adam rất ít ở cấu hình này; ở r = 1000, logistic, tỉ số là 8,0 [2,9; 22,3], không còn là rất ít. Kết quả ρ = 0,9 nằm ở mép trên của dự đoán D4.2: tiền điều kiện đường chéo đã xử lý thang đo nên hai trạng thái được dự đoán gần nhau, nhưng tỉ số tăng từ 1,90 (ρ = 0) lên 6,32. Nhóm chưa kết luận được nguyên nhân. Một khả năng, chưa kiểm chứng, là ở dữ liệu thô Adam bị buộc chọn bước α nhỏ hơn (do tham số hoá, $w^*_j\propto1/\sigma_j$), nên chậm hơn z-score nhiều hơn khi bài toán đã khó vì tương quan.

### 5.2. Bảng ưu và nhược điểm của bốn thuật toán

Số vòng là trung vị 5 hạt giống ở cấu hình gốc (r = 100), hồi quy tuyến tính, lấy từ `ket_qua.csv`; các số tổng hợp theo cả lưới được ghi rõ.

| Thuật toán | Ưu điểm | Nhược điểm |
| --- | --- | --- |
| GD | Đơn giản, 1 lần `f_va_grad` mỗi vòng; ở z-score cần 7 vòng. | Nhạy thang đo nhất: ở dữ liệu thô chạm trần ở 9/11 cấu hình, tỉ số thô/z-score ≥ 1434. |
| Nesterov | Số vòng ∝ √κ: z-score 5 vòng, thô 850 vòng (GD thô chạm trần). | Cần L, μ; với logistic ở dữ liệu thô, dùng μ tại nghiệm giảm 28% số vòng (1301 → 939), nên cách chọn μ ảnh hưởng đáng kể. |
| Adam | Ít nhạy thang đo: tỉ số thô/z-score 1,90 so với ≥ 1434 của GD. | Bước cố định: chạm trần 31/330 lượt (cả lưới), độ hụt cuối trung vị của các lượt đó 0,012, tức còn rất xa ngưỡng 10⁻⁶; chậm nhất ở z-score: 126 vòng so với 4 của L-BFGS. |
| L-BFGS | Ít vòng nhất ở z-score: 4 vòng (thô: 329). | Mỗi vòng ở z-score tốn thời gian gấp 2,6 lần GD, thêm khoảng 30 KB bộ nhớ làm việc. |

**Kết quả chính của đồ án là Hình 2.** Ở r = 100 trên bài tuyến tính, z-score giảm số vòng của GD ít nhất 1434 lần, Nesterov 163 lần, L-BFGS 78 lần và Adam 1,9 lần. Lợi ích của chuẩn hoá vì vậy phụ thuộc vào thuật toán, và lớn nhất với GD.

![**KẾT QUẢ CHÍNH — Hình 2.** Tỉ số thô/z-score theo số vòng (hàng trên) và thời gian (hàng dưới) ở bốn họ dữ liệu, kèm khoảng tin cậy 95%. Lớn hơn 1 là z-score có lợi. Tam giác rỗng là cận dưới do có lượt thô chạm trần.](../results/h3_ket_qua_chinh_ti_so.png)

## 6. Bảng quyết định và thí nghiệm nghịch

### 6.1. Chọn thuật toán theo đặc tính đo được

Bảng xét hồi quy tuyến tính ($n=2\,000$, $d=50$). Mỗi dòng thay một đặc tính
của cấu hình gốc. Đặc tính đo trên dữ liệu thô, số vòng và thời gian tối ưu
đều lấy trung vị 5 hạt trong `chi_tiet_luoi.csv`. Thời gian tính bằng ms,
chưa gồm tiền xử lý. Khi cả 5 hạt chạm trần, thời gian ghi trong ngoặc là
thời gian chạy hết 10 000 vòng mà vẫn chưa đạt ngưỡng.

| Đặc tính và yêu cầu | Nên chọn | Số vòng (thời gian tính bằng ms) |
|---|---|---|
| Tỉ lệ thang đo 1,07, ưu tiên cách đơn giản | GD trên dữ liệu thô | GD thô 7 (0,362), sau z-score 7 (0,354). |
| Tương quan tuyệt đối trung bình 0,497, muốn tránh lưu lịch sử của L-BFGS | Nesterov sau z-score | Sau z-score, Nesterov 55 (3,39), GD 371 (15,44), Adam 131 (6,00). Nếu lưu được lịch sử, L-BFGS nhanh nhất với 6 (0,92). |
| Tương quan tuyệt đối trung bình 0,990 | L-BFGS sau z-score | L-BFGS 7 (1,58) với 12 lần tính gradient, Nesterov 426 (42,5), Adam 2 354 (202). GD chạm trần (745). |
| 99,01% phần tử bằng 0, phải giữ nguyên dữ liệu thô | Adam với $\alpha=0{,}1$ | Adam 136 (13,2), L-BFGS 326 (57,0), Nesterov 761 (102). GD chạm trần (1 090). |
| Dữ liệu dày, độ lệch tâm đo được 10,30 | Z-score trước khi tối ưu | **Mặc định chỉ co giãn là sai.** Nesterov chạm trần khi chỉ co giãn (1 242), còn sau z-score chỉ cần 5 vòng (0,55). |

**Ngưỡng chuyển.** Sau z-score, Nesterov nhanh hơn L-BFGS ở mức tương quan
đo được 0,018 (0,36 so với 0,64 ms) nhưng chậm hơn ở 0,497 (3,39 so với
0,92 ms), nên lưới chỉ xác định được điểm chuyển nằm giữa hai mức này.

Ở độ thưa 99,01%, nếu chỉ cần giữ các số 0 (dạng CSR), Nesterov sau co giãn
cần 6 vòng, bằng khi dùng z-score.

Với Adam ở $n=2\,000$, thời gian trung vị để đạt ngưỡng là 16,20 ms với
z-score và 13,17 ms với dữ liệu thô, chưa tính tiền xử lý. Z-score chỉ
nhanh hơn ở 2/5 hạt. Trung bình nhân của 5 tỉ số thời gian thô/z-score
là 0,758. Khoảng tin cậy 95% $[0{,}445; 1{,}293]$ chứa 1,
nên không thấy chênh lệch rõ về thời gian. Kết quả chưa ủng hộ dự đoán D6.2.

### 6.2. Thí nghiệm nghịch — Khi nào chỉ co giãn không đủ?

Giữ tỉ lệ thang đo 100, tương quan và độ thưa bằng 0. So sánh từng cặp trên
cùng mẫu và điểm đầu trong hệ gốc. Với tuyến tính, khi tăng lệch tâm $m$ từ
0 lên 1, số hạt GD đạt ngưỡng nếu chỉ co giãn giảm từ 5 xuống 1.
Ở $m=10$, trừ tâm giúp cả bốn thuật toán đạt ngưỡng trên cả hai mô hình.

| Mô hình và phép biến đổi | $\kappa$ | GD | Nesterov | Adam | L-BFGS |
|---|---:|---:|---:|---:|---:|
| Tuyến tính, chỉ co giãn | $2{,}44\times10^7$ | Trần | Trần | Trần | 18 |
| Tuyến tính, z-score | 1,84 | 7 | 5 | 123 | 4 |
| Logistic, chỉ co giãn | $2{,}49\times10^7$ | Trần | Trần | Trần | 86 |
| Logistic, z-score | 2,42 | 16 | 7 | 122 | 5 |

“Trần” nghĩa là cả 5 hạt chưa đạt độ hụt tương đối $10^{-6}$ sau 10 000
vòng. Các ô số vòng ghi trung vị khi cả 5 hạt đạt ngưỡng. Ở $m=10$, các cột
vẫn gần song song với cột hệ số chặn sau khi co giãn. Trừ tâm đưa tích vô
hướng của từng cột với cột chặn về 0. Ba mức $m\in\{0,1,10\}$ ủng hộ việc
trừ tâm khi lệch nhiều, nhưng chưa đủ để xác nhận mốc $m=3$ ở D8.2.

Để tái lập, chạy `python scripts/run_all.py --config config.yaml`. Trong
`results/chi_tiet_luoi.csv`, ghép theo `hat_giong` (0–4) và kiểm tra `hoi_tu`
trước khi lấy trung vị `so_vong` theo cấu hình, mô hình, trạng thái và thuật toán.

## 7. Định lượng bất định

### 7.1. Phương pháp và giả định

Mỗi cấu hình chạy k = 5 hạt giống. Với hạt giống i, $T_i$ và $M_i$ là số vòng ở trạng thái thô và z-score trên **cùng một bộ dữ liệu**, nên hai số ghép cặp. Đặt $d_i=\ln(T_i/M_i)$; khoảng tin cậy 95% cho log tỉ số là $\bar d\pm t_{0{,}975;\,k-1}\,s/\sqrt k$, rồi lấy mũ hai đầu (`khoang_tin_cay_log_ti_so`; kiểm tra tay trong `tests/test_khoang_tin_cay.py`: d = [1, 2, 3] cho nửa độ rộng 2,484138). Dùng log vì tỉ số có tính nhân; ghép cặp vì cùng hạt giống thì dao động chung bị khử; dùng t vì k nhỏ: $t_{0{,}975;\,4}=2{,}776$ so với z = 1,96, nên khoảng z hẹp hơn khoảng 29% và phủ thiếu. Cùng cách tính được áp cho thời gian. Giả định: các $d_i$ độc lập và xấp xỉ chuẩn; s ước lượng từ chỉ 5 số (4 bậc tự do); số vòng nguyên và nhỏ (5–7 vòng ở z-score) làm $d_i$ rời rạc; hạt giống chỉ bao phủ dao động của dữ liệu và khởi tạo, không bao phủ nhiễu đo thời gian.

### 7.2. Kiểm tra độ phủ

Nhóm dựng lại khoảng 40 lần, mỗi lần 5 hạt giống mới, và đếm số khoảng chứa giá trị đối chứng (trung bình log tỉ số trên 60 hạt giống riêng, tách khỏi các hạt giống dựng lại). Kiểm tra chạy trên GD, hồi quy tuyến tính, họ thang đo ở r = 10, nơi GD ở dữ liệu thô không chạm trần (ở r ≥ 100 thì chạm trần, mục 1.3). Độ phủ thực nghiệm: 39/40 = 97,5% (dự đoán D7.3: khoảng 0,90). Sai số lấy mẫu của chính độ phủ là √(0,95·0,05/40) ≈ 0,034, nên 97,5% cách mức danh nghĩa 0,95 chưa đến một sai số chuẩn: không có bằng chứng khoảng phủ thiếu hay phủ thừa. D7.3 dự đoán sai chiều (phủ thiếu). Kiểm tra này không bao phủ Adam (cần bước học đã chọn riêng cho từng trạng thái) và không bao phủ các cấu hình có chạm trần.

### 7.3. Chạm trần và các giới hạn của khoảng

Số vòng ghi nhận khi chạm trần là mức trần, không phải số vòng thật (mục 1.3). Nhóm chỉ tính khoảng trên các cặp mà **cả hai** trạng thái hội tụ (`so_cap_dung`); số cặp bị loại ghi ở `so_cap_cham_tran`. Nếu trạng thái thô chạm trần còn z-score hội tụ, tỉ số chỉ là cận dưới và được báo "≥ X lần" ở `ti_so_vong_can_duoi` (`la_can_duoi = True`); nếu chính z-score chạm trần thì cặp bị bỏ hẳn. Nhóm không dùng Kaplan–Meier hay Tobit.

Cách này có hai hệ quả. Thứ nhất, khi chỉ một phần hạt giống chạm trần, khoảng chỉ gồm các hạt giống hội tụ nhanh, nên **lệch xuống** chứ không chỉ hẹp; vì vậy ở các tổ hợp có `so_cap_cham_tran > 0` khoảng chỉ mang tính tham khảo. Thứ hai, khi `so_cap_dung` còn ít, hệ số t tăng rất mạnh (4,30 với 3 cặp, 12,71 với 2 cặp) và khoảng rộng đến mức ít cho biết gì; với dưới 2 cặp khoảng là NaN (ở 28/88 tổ hợp cấu hình × mô hình × thuật toán). Ngoài ra, bảng có 60 khoảng tính được nên ở mức 95% kỳ vọng khoảng 3 khoảng không phủ giá trị thật dù mọi giả định đúng.

### 7.4. Kết quả

Thuật toán có khoảng rộng nhất ở trung vị là Adam, với nửa độ rộng log trung vị 0,19 (tức khoảng ±21% quanh tỉ số). D7.2 đúng về thứ hạng nhưng sai về độ lớn: dự đoán nửa độ rộng 0,02–0,1. Khoảng rộng nhất toàn bảng lại là của Nesterov, logistic, độ thưa 0,99: tỉ số 22,8, khoảng [4,1; 127,6]. Ở dòng này `so_cap_dung` = 5 nên hệ số t là 2,776 (không phải do k nhỏ); độ rộng phản ánh dao động thật giữa các hạt giống (s ≈ 1,4 trên thang log, tức một độ lệch chuẩn tương ứng hệ số khoảng 4).

| Cấu hình | Thuật toán | Tỉ số thô/z-score | Khoảng 95% |
| --- | --- | --- | --- |
| r = 100, tuyến tính | Adam | 1,90 | [1,04; 3,49] |
| ρ = 0,9, tuyến tính | Adam | 6,32 | [5,21; 7,67] |
| Lệch tâm 10, tuyến tính | Adam | ≥ 81 | không tính được (thô chạm trần cả 5 hạt) |
| Độ thưa 0,99, logistic | Nesterov | 22,8 | [4,1; 127,6] (k = 5) |
| r = 100, tuyến tính | GD | ≥ 1434 | không tính được (thô chạm trần) |

Kết luận "z-score giúp ít hay nhiều" chỉ nêu khi khoảng không chứa 1.

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

<!-- Vũ Văn Thắng. Đối chiếu du_doan.md với chi_tiet_luoi.csv, khoang_tin_cay.csv, nesterov_anh_huong_mu.csv và do_phu.csv. -->

### 8.1. Dự đoán nào sai và vì sao?

Ở cấu hình gốc, tỉ số vòng `tho/zscore` giảm theo thứ tự **GD > Nesterov > L-BFGS > Adam**
trên cả hai mô hình (D8.1). Xu hướng của $\kappa$ phù hợp với D2.1–D2.3.
Các cặp số ghi theo thứ tự **tuyến tính / logistic**.

| Dự đoán | Kết quả và giải thích |
|---|---|
| **D2.4** GD cần 20–30 vòng sau `zscore`. | Trung vị chỉ 7 / 13–17 vòng trong họ thang đo. Với tuyến tính, độ hụt hàm trên từng hướng giảm theo bình phương hệ số co (mục 3.2). |
| **D3.1–D3.2** Nesterov thô chạm trần ở $r=1\,000$. Tỉ số vòng xấp xỉ căn bậc hai của tỉ số $\kappa$. | Cả 5 hạt hội tụ, trung vị 7 478 / 8 136 vòng. Trên tuyến tính, tỉ số vòng đạt 1 399,48× so với 772,22× dự đoán (trung bình nhân 5 cặp hạt). Cận theo $\sqrt{\kappa}$ mô tả trường hợp xấu nhất của từng lượt. |
| **D3.3–D3.4** Nesterov và độ chính xác của nghiệm logistic. | Dùng $\mu$ tại nghiệm giảm trung vị từ 12 xuống 8 vòng sau `zscore` (mục 2.2). Trên hệ gốc, 23/55 nghiệm có chuẩn vô cùng của gradient vượt $10^{-10}$. Lệch tâm có thể khuếch đại gradient (mục 3.1). |
| **D4.1–D4.2** Adam ít nhạy với chuẩn hoá hơn GD. | Trong họ thang đo, tỉ số vòng `tho/zscore` chỉ đạt 1,00–1,90× trên tuyến tính nhưng lên tới **8,0×** trên logistic ở $r=1\,000$ (khoảng tin cậy 95% [2,9–22,3]). Ở $\rho=0{,}9$, tỉ số tuyến tính đạt 6,32× (mục 5.1). |
| **D5.1** L-BFGS cần nhiều lần tính gradient mỗi vòng hơn ở `tho`. | Với $r=1\,000$, trung vị $G/K$ trên tuyến tính lại thấp hơn ở `tho` (1,065 so với 1,25). Sau `zscore`, tính thêm gradient ban đầu khiến 4 vòng cần ít nhất 5 gradient. |
| **D6.2** Z-score làm tăng tổng thời gian Adam ở độ thưa 99%. | Ở 2 000 mẫu, tỉ số thời gian `tho/zscore` là 0,758 / 1,071. Cả hai khoảng tin cậy 95% đều chứa 1 nên chưa thể kết luận tổng thời gian tăng. |
| **D7.1** Trung vị tỉ số vòng Nesterov giữa hai mô hình chênh tối đa 2 lần. | Ở độ thưa 99%, hai trung vị 126,83× và 26,48× chênh 4,79 lần. Sau `zscore`, trung vị số vòng tăng từ 6 lên 43 khi chuyển sang logistic. |

Mục 4 phân tích chi phí (D5.1–D5.4, D6.1, D6.3). Mục 5.1 giải thích kết quả của Adam (D4.3–D4.5).
D7.2 đánh giá thấp độ rộng khoảng tin cậy (mục 7.4). Độ phủ 39/40 vượt dự đoán D7.3
nhưng vẫn phù hợp với mức 95% khi xét sai số lấy mẫu (mục 7.2).

### 8.2. Hạn chế và điều sẽ làm khác

| Hạn chế | Nếu thực hiện lại |
|---|---|
| **Trần 10 000 vòng.** Có 208 trong 1 320 lượt chạm trần, riêng GD thô là 90/110. 28/88 tổ hợp thiếu cặp cùng hội tụ để lập khoảng tin cậy hai phía (mục 7.3). | So sánh độ hụt khi các thuật toán dùng cùng số phép nhân ma trận–vector. |
| **Phạm vi.** Dữ liệu tổng hợp, 5 hạt mỗi cấu hình. Chưa kiểm chứng các mốc $r=30$ và $m=3$ (D8.2). | Thử dữ liệu thưa thực tế, thêm mức quanh hai mốc và tăng số hạt. |
| **Tham số.** Với Adam, nhóm giữ cố định $\varepsilon=10^{-8}$ và chưa khảo sát ảnh hưởng của $\varepsilon$. Có 7/66 lần chọn bước học ở biên lưới (mục 5.1). | Khảo sát $\varepsilon$, mở rộng lưới bước học và thử nhiều độ dài lịch sử L-BFGS. |
| **Chi phí.** Đo trên một máy, chưa tính chuẩn hoá và dò bước học. `tracemalloc` có thể bỏ sót cấp phát ngoài Python. | Đo riêng tiền xử lý, theo dõi bộ nhớ tiến trình và ghi lý do L-BFGS dừng sớm. |
