# Chuẩn hoá đặc trưng đổi điều gì — Báo cáo đồ án B2

<!-- Tối đa 12 trang. Mục 3 + 4 + 5 >= một nửa số trang. Mọi con số phải tìm được trong results/. -->

## 1. Bài toán, dữ liệu và sự thật đối chứng

<!-- Phụ trách: Thông. Số đo: results/chi_tiet_luoi.csv (5 hạt giống), chạy thử run_all với PR #15.
     Sau lần chạy chốt cuối cùng phải đối chiếu lại. -->

### 1.1. Bài toán

Cho X ∈ ℝ^(n×d) (n = 2000, d = 50) và nhãn y, ta cực tiểu

f(w, b) = (1/n) Σᵢ ℓ(xᵢᵀw + b, yᵢ) + (λ/2)‖w‖²,  λ = 10⁻⁴,

với ℓ(z, y) = ½(z − y)² (hồi quy tuyến tính) hoặc ℓ(z, y) = log(1 + eᶻ) − y·z, y ∈ {0, 1} (hồi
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

**Nhãn sinh từ X đã z-score**: η = X_zscore·v + b với v ~ N(0, I/d), y_tuyến tính = η + 0,5·ε,
y_logistic ~ Bernoulli(sigmoid(η)). Nếu sinh từ X thô, Var(η) = Σⱼσⱼ²vⱼ² tăng tới cỡ 10⁶ khi
r = 1000. Nhãn logistic lúc đó gần như tách được, sigmoid bão hoà, và bài toán hội tụ chậm vì lý do
khác chứ không phải vì thang đo. Sinh nhãn từ X đã chuẩn hoá giữ phân phối của η giống nhau ở mọi
r, nên chênh lệch số vòng quy được cho thang đo.

**Cấu hình gốc là r = 100, không phải r = 1.** Ở r = 1 chuẩn hoá không cải thiện κ, nên câu hỏi
"lợi về điều kiện hoá có đáng để mất độ thưa không" có đáp án hiển nhiên. Ở r = 100, gần với dữ
liệu có các cột khác đơn vị, chuẩn hoá vừa có lợi vừa có giá. Mặt trái là GD trên dữ liệu thô chạm
trần 10 000 vòng ở cả 9 cấu hình có r ≥ 100. Tỉ số thô/z-score ở đó chỉ là cận dưới; mục 3.2 và
7.4 nêu cách xử lý.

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

Các số liệu GD và Nesterov ở mục 2, 3 và 6 lấy từ `results/kiem_tra_nesterov/`
khi chạy `python scripts/run_all.py --config config.yaml --chi-nesterov`.
Luồng đầy đủ ghi các bảng và hình cùng tên trực tiếp trong `results/`.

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
     results/nesterov_quet_kappa.csv. Sau lần chạy chốt cuối cùng phải đối chiếu lại. -->

**Số vòng GD ít hơn nhiều so với cận κ·ln(1/ε).** Ở r = 10, dữ liệu thô, tuyến tính (κ ≈ 107), cận
là khoảng 1500 vòng nhưng GD cần 644. Sau z-score ở cấu hình gốc (κ ≈ 1,84), cận là khoảng 25 vòng
nhưng GD cần 7. Dự đoán D2.4 ("20–30 vòng") sai vì dùng thẳng cận này. Cận bi quan ở ba chỗ:

1. *Xấp xỉ −ln(1 − 1/κ) ≈ 1/κ* chỉ đúng khi κ lớn. Với κ ≈ 1,84, dùng tốc độ đúng thì 25 vòng còn
   khoảng 18.
2. *Đo tham số thay vì f.* Gần nghiệm f(θ) − f* ≈ ½Σᵢλᵢeᵢ², nên f co theo bình phương hệ số co của
   eᵢ: số vòng giảm một nửa, còn khoảng 9.
3. *Giả định sai số dồn hết vào hướng λ_min.* Thực tế sai số ban đầu trải trên nhiều hướng, và các
   hướng chậm có trọng số λᵢ nhỏ trong f. Số vòng do khối giữa phổ quyết định.

Kiểm tra bằng số: sau z-score, với ρ = 0 và dữ liệu đặc, phổ Hessian tuyến tính nằm trong
[0,70; 1,35]. Với bước 1/L, hướng xấu nhất co 1 − 0,70/1,35 ≈ 0,48 mỗi vòng, cần khoảng 9 vòng để f
giảm 10⁶ lần; khối giữa phổ (λ ≈ 1) co khoảng 0,26, cần khoảng 5 vòng. Số đo 6–8 vòng nằm giữa hai
mức này.

**Logistic cần nhiều vòng hơn tuyến tính dù κ gần bằng nhau.** Sau z-score ở cấu hình gốc, logistic
cần 16 vòng (κ ≈ 2,38) so với 7 của tuyến tính (κ ≈ 1,84). κ chỉ so độ cong giữa các hướng, còn tốc
độ do λᵢ/L quyết định. Với logistic, L lấy từ cận p(1 − p) ≤ 1/4, lớn hơn độ cong thật tại nghiệm:
L/λ_max(H(θ*)) = L/(μκ) có trung vị 1,24–1,40 ở các cấu hình có ρ ≤ 0,9 và 1,68 ở ρ = 0,99. Bước 1/L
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
dạng cận dưới (`ti_so_vong_can_duoi`, mục 7.4).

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
     Mọi con số trích từ results/chi_phi.csv, results/do_doc_log_log.csv, results/chi_tiet_luoi.csv
     và results/khoang_tin_cay.csv (bản chốt 19/12). -->

### 4.1. Bậc lý thuyết và chi phí mỗi vòng lặp

**Thời gian và số lần tính gradient mỗi vòng.** Trong `BaiToan`, một lần gọi `f_va_grad` thực hiện hai phép nhân với ma trận đặc trưng (`X @ w` và `X.T @ r`), còn `f` thực hiện một phép nhân (`X @ w`), kèm các phép toán vector độ dài $n$ (riêng logistic thêm `expit` và `logaddexp`) và $d$. Do đó, chi phí thời gian mỗi lần đánh giá là $O(nd)$ với ma trận dày (`zscore`, hoặc mọi trạng thái khi $s = 0$) và $O(\text{nnz} + n)$ (đầy đủ là $O(\text{nnz} + n + d)$) với ma trận thưa CSR (`tho`, `co_gian` khi $s > 0$):

- **GD và Adam:** gọi đúng $1$ lần `f_va_grad` mỗi vòng ($2$ phép nhân với $X$; tính cả điểm đầu $\theta_0$ là `so_vong + 1` lần). Adam cộng thêm cập nhật hai vector động lượng $O(d)$.
- **Nesterov:** gọi $1$ lần `f_va_grad` tại điểm ngoại suy $y_k$, nhưng phải gọi thêm $1$ lần `f` tại điểm cập nhật $\theta_{k+1}$ cho bộ dừng chung ($3$ phép nhân với $X$ mỗi vòng). Vì vậy, khi chọn giữa GD và Nesterov trên các lượt cùng đạt ngưỡng ở cùng hạt giống, Nesterov phải tiết kiệm đủ số vòng để bù lần tính hàm bổ sung mỗi vòng; với dữ liệu thưa, `zscore` còn làm ma trận trở nên dày trong cả hai lần đánh giá, trong khi `co_gian` giữ được cấu trúc CSR. Trên tuyến tính `zscore` ($r = 100$, trung vị 5 hạt trong `results/chi_tiet_luoi.csv`), ở $\rho = 0$ cả hai chỉ cần ít vòng (`5` vòng, `0,361 ms` với Nesterov so với `7` vòng, `0,447 ms` với GD — chênh lệch rất nhỏ, phụ thuộc máy); nhưng ở $\rho = 0{,}5$, Nesterov giảm số vòng từ `371` xuống `55` và rút thời gian từ `15,44 ms` xuống `3,39 ms`; tới $\rho = 0{,}99$, Nesterov hội tụ sau `426` vòng (`42,54 ms`) còn GD chạm trần cả 5 hạt (`745,36 ms`).
- **L-BFGS:** cộng thêm $O(md)$ cho vòng lặp hai lượt ($m = 10$) và có thể gọi $> 1$ lần `f_va_grad` mỗi vòng do tìm kiếm theo hướng. Trên lưới chính, tỉ số `so_lan_grad / so_vong` trung vị khoảng `1,06`–`1,08` ở cấu hình gốc `tho` (`349/329` tuyến tính, `348/321` logistic) và tăng lên `1,19`–`1,20` ở $\rho = 0{,}99$ `tho` (`1745/1472` và `2166/1800`). Khi bài toán điều kiện tốt, ít vòng nhất chưa chắc nhanh nhất: ở cấu hình gốc tuyến tính `zscore`, L-BFGS chỉ mất trung vị `4` vòng (`5` lần gradient) nhưng tốn `0,644 ms`, chậm hơn Nesterov (`0,361 ms`) và GD (`0,447 ms`) do chi phí khởi tạo và lớp bao SciPy.

**Bộ nhớ lưu trữ và làm việc.** Lưu trữ ma trận $X$ tốn $O(nd)$ ở dạng dày (`nnz = 100 000` số `float64` $\approx 800$ KB tại $n = 2\,000, d = 50$) và $O(\text{nnz} + n)$ ở CSR (với $s = 0{,}99$, hạt 0 có `nnz = 984`, tốn $\approx 20$ KB — nhỏ hơn khoảng `40` lần). Bộ nhớ làm việc cấp phát thêm (`bo_nho_byte` trong `chi_tiet_luoi.csv`, đo riêng bằng `tracemalloc` trong `50` vòng đầu ở hạt 0) có bậc $O(n + d)$ cho GD, Nesterov, Adam (`50 048`, `51 000`, `52 008` byte trên tuyến tính `zscore`; `82 080`, `82 528`, `84 040` byte trên logistic `zscore`) và $O(n + md)$ cho L-BFGS (`80 306` và `112 381` byte — tăng khoảng `30` KB cho $10$ cặp lịch sử $(s_k, y_k)$ cùng mảng làm việc của `L-BFGS-B`).

### 4.2. Độ dốc thực nghiệm theo kích cỡ mẫu $n$ và nguyên nhân lệch

Khi cố định $d = 50$ và mật độ thưa, chi phí lý thuyết mỗi vòng của mọi phương án đều tỉ lệ bậc nhất với $n$ (độ dốc log–log lý thuyết bằng `1`). Nhóm đo thời gian trên $n \in \{1\,000, 2\,000, 4\,000, 8\,000\}$ ở chế độ đếm `200` vòng (`results/do_doc_log_log.csv`). Với GD, Nesterov và Adam, số lần tính gradient cố định ở mọi $n$ nên độ dốc theo vòng và theo lần tính gradient trùng nhau; riêng L-BFGS ghi dạng `theo vòng (theo gradient)`:

| Cấu hình ($r = 100$) | Mô hình | Trạng thái | GD | Nesterov | Adam | L-BFGS: vòng (grad) |
|---|---|---|---:|---:|---:|---:|
| Dữ liệu dày ($s = 0$) | Tuyến tính | `tho` | 0,917 | 0,641 | 0,767 | 0,728 (0,720) |
| Dữ liệu dày ($s = 0$) | Tuyến tính | `zscore` | 0,700 | 0,735 | 0,829 | 1,000 (0,704) |
| Dữ liệu dày ($s = 0$) | Tuyến tính | `co_gian` | 0,705 | 0,949 | 0,961 | 1,098 (0,889) |
| Dữ liệu dày ($s = 0$) | Logistic | `tho` | 0,712 | 0,835 | 0,756 | 0,753 (0,758) |
| Dữ liệu dày ($s = 0$) | Logistic | `zscore` | 0,981 | 0,983 | 0,763 | 0,903 (0,954) |
| Dữ liệu dày ($s = 0$) | Logistic | `co_gian` | 1,329 | 0,858 | 0,652 | 0,901 (0,950) |
| Thưa 99% ($s = 0{,}99$) | Tuyến tính | `tho` (CSR) | −0,093 | −0,085 | 0,199 | 0,108 (0,116) |
| Thưa 99% ($s = 0{,}99$) | Tuyến tính | `zscore` (dày) | 0,468 | 0,430 | 0,439 | 0,310 (0,346) |
| Thưa 99% ($s = 0{,}99$) | Tuyến tính | `co_gian` (CSR) | −0,101 | 0,174 | 0,010 | 0,221 (0,276) |
| Thưa 99% ($s = 0{,}99$) | Logistic | `tho` (CSR) | 0,647 | 0,658 | 0,346 | 0,346 (0,329) |
| Thưa 99% ($s = 0{,}99$) | Logistic | `zscore` (dày) | 0,203 | 0,600 | 0,659 | 0,403 (0,410) |
| Thưa 99% ($s = 0{,}99$) | Logistic | `co_gian` (CSR) | 0,204 | 0,548 | 0,545 | 0,427 (0,412) |

Ba cơ chế giải thích phần chênh lệch giữa độ dốc đo được và bậc lý thuyết `1`:

1. **Chi phí cố định khi gọi hàm ($c_0$).** Thời gian thực mỗi vòng có dạng $t(n) = c_0 + c_1 n$, trong đó $c_0$ không đổi theo $n$ (gọi hàm Python, cấp phát và kiểm tra kiểu mảng NumPy, quản lý cấu trúc `scipy.sparse`, lớp bao SciPy/`callback` và phép toán cỡ $d$ hay $md$). Độ dốc cục bộ trên thang log–log bằng $\frac{d\ln t}{d\ln n} = \frac{c_1 n}{c_0 + c_1 n} < 1$. Ở tuyến tính CSR ($s = 0{,}99$), `nnz` chỉ từ `555` đến `3 996` nên phần nhân ma trận $c_1 n$ chỉ tốn vài micro-giây, bị $c_0$ (`120`–`240 µs`) lấn át hoàn toàn làm đường cong gần như đi ngang (độ dốc sát `0`). Ngược lại, logistic tính `expit` và `logaddexp` trên đủ $n$ mẫu nên $c_1$ lớn hơn, đẩy độ dốc lên `0,65`–`0,98` ở dữ liệu dày và `0,33`–`0,66` ngay cả trên CSR.
2. **L-BFGS dừng sớm ở trạng thái đã chuẩn hoá.** Trên bài tuyến tính `zscore` và `co_gian` ($\kappa \approx 1{,}8$), L-BFGS chạm sàn sai số máy `float64` và tự kết thúc tìm kiếm theo hướng sau `9`–`17` vòng thay vì đủ `200` vòng (`results/chi_phi.csv`). Ở vòng chạm sàn, bộ tìm kiếm thử thêm nhiều điểm làm tỉ số `so_lan_grad / so_vong` dao động theo $n$ (như dữ liệu dày `zscore` ở $n = 8\,000$ chạy `10` vòng nhưng tốn `17` lần gradient, đẩy thời gian/vòng lên `596,4 µs` và kéo độ dốc theo vòng lên `1,000`–`1,098`). Chia theo `so_lan_grad` (`350,8 µs`/lần gradient) loại bỏ nhiễu bước thử, đưa độ dốc về `0,704` và `0,889`, khớp vùng `0,70`–`0,96` của các thuật toán bậc một.
3. **Nhiễu đo vi mô và bộ nhớ đệm CPU.** Ở $n \le 8\,000$, ma trận dày chỉ chiếm `0,4`–`3,2` MB (nằm trong bộ nhớ đệm L2/L3) và mỗi vòng chỉ dài khoảng `42`–`1 731 µs`. Dù đã đặt 1 luồng BLAS và lấy trung vị (`3` lần lặp, riêng L-BFGS `15` lần), nhiễu lập lịch hệ điều hành trên 4 điểm hồi quy vẫn gây sai số chuẩn `0,042`–`0,390`, giải thích các điểm vọt trên `1` (như GD logistic `co_gian` đạt `1,329 ± 0,174`) hay âm nhẹ quanh `0` ở vùng phẳng CSR.

### 4.3. Chi phí trên dữ liệu thưa ở kích cỡ lớn và đối chiếu dự đoán mục 5

![Hình 4: Chi phí thời gian mỗi vòng lặp theo kích cỡ mẫu n trên thang log–log](../results/h4_chi_phi_log_log.png)

**Hiệu ứng làm dày dữ liệu thưa theo kích cỡ $n$ (`results/h4_chi_phi_log_log.png`, `results/chi_phi.csv`).** Ở bài toán tuyến tính với $s = 0{,}99$, tại cỡ lưới chính $n = 2\,000$ (`nnz = 970` so với `100 000` sau `zscore`), một lần tính gradient ở `zscore` (`81,5 µs` với GD; `191,3 µs` với Nesterov; `68,1 µs` với Adam; `109,5 µs` với L-BFGS) **không chậm hơn** dữ liệu thô CSR (`127,0`; `192,9`; `130,2`; `218,6 µs`): ở kích cỡ nhỏ, nhân ma trận dày bằng BLAS SIMD liên tục bù lại chi phí truy cập chỉ số gián tiếp và lớp bao Python của `scipy.sparse`. Tuy nhiên, khi đo mở rộng ở $n = 20\,000$ và $n = 80\,000$ (`50` vòng, ngoài miền hồi quy; tại $n = 80\,000$ CSR có `nnz = 39 969` còn `zscore` có `4 000 000` phần tử), nhánh `zscore` (nét đứt trên hình `h4`) tách vọt lên theo đường $O(n)$: mỗi lần tính gradient sau `zscore` chậm hơn dữ liệu thô CSR **`4,16`–`6,09` lần** ở các thuật toán bậc một (GD: `7 630,4` so với `1 835,0 µs`, gấp `4,16×`, và gấp `6,06×` so với `co_gian` `1 259,7 µs`; Nesterov: `11 051,0 / 2 356,1 = 4,69×`; Adam: `6 669,7 / 1 095,5 = 6,09×`; L-BFGS: `6 532,1 / 1 859,0 = 3,51×`). Trạng thái `co_gian` bảo toàn cấu trúc CSR nên giữ nguyên vùng thời gian thấp như dữ liệu thô.

**Đối chiếu dự đoán D5.1–D5.4 trong `report/du_doan.md`:**

- **D5.1 (Sai về biên độ ở họ thang đo, đúng ở họ tương quan):** Dự đoán tỉ số vòng `tho/zscore` của L-BFGS chỉ `5–30×` ($r = 100$) và `20–150×` ($r = 1\,000$), nhưng thực tế (`results/khoang_tin_cay.csv`) là **`78,12×`** (tuyến tính) / **`62,02×`** (logistic) ở $r = 100$ và **`714,16×`** / **`611,22×`** ở $r = 1\,000$ — cao gấp `2,5`–`5` lần dự đoán, vì hiệu chỉnh hạng tối đa $2m = 20 < 51$ quanh $\gamma_k I$ không bao phủ kịp phổ trải đều nhiều bậc. Ngược lại, khi phổ gom cụm ở $\rho = 0{,}99$ `zscore`, L-BFGS hội tụ sau trung vị `7` vòng (tuyến tính) và `34` vòng (logistic), **đúng** dự đoán `< 30` và `< 60` vòng.
- **D5.2 (Đúng):** Ở $n = 2\,000$, dữ liệu dày `tho` (`200` vòng đủ), thời gian mỗi vòng của L-BFGS gấp **`2,29×`** GD trên tuyến tính (`127,3 / 55,7 µs`, nằm trong khoảng `2–5×` dự đoán) và giảm xuống **`1,37×`** trên logistic (`265,2 / 194,1 µs`, đúng dự đoán tỉ số ở logistic nhỏ hơn tuyến tính); đồng thời hiện tượng dừng sớm đẩy thời gian/vòng ở `zscore` tuyến tính lên `228,6 µs` diễn ra đúng như cảnh báo rủi ro trong D5.2.
- **D5.3 (Đúng chiều `< 1`, lệch thấp hơn ở CSR tuyến tính):** Độ dốc dữ liệu dày của GD, Nesterov, Adam hầu hết nằm trong `0,641`–`0,983` (khớp khoảng `0,6–0,95`), còn CSR tuyến tính thực tế phẳng hơn dự đoán (`-0,101` đến `0,199` so với `0,1–0,5`) do $c_0$ của `scipy.sparse` chiếm ưu thế tuyệt đối khi `nnz` dưới `4 000`.
- **D5.4 (Đúng):** Bộ nhớ làm việc cấp phát thêm của cả bốn thuật toán ở $n = 2\,000$ nằm trong khoảng `50`–`114` KB, và tỉ số đỉnh giữa L-BFGS với GD chỉ là **`1,60×`** (tuyến tính) và **`1,37×`** (logistic), khớp dự đoán dưới `2–3×`.

## 5. Ưu điểm và nhược điểm

## 6. Bảng quyết định và thí nghiệm nghịch

> **Số liệu chạy thử** từ PR #15 (`99251da`). Sau khi gộp PR, nhóm sẽ
> chạy lại trên `main` để chốt số liệu.

### 6.1. Chọn thuật toán theo đặc tính đo được

Bảng xét hồi quy tuyến tính ($n=2\,000$, $d=50$). Mỗi dòng thay một đặc tính
của cấu hình gốc. Đặc tính đo trên dữ liệu thô và số vòng đều lấy trung vị
5 hạt. Số vòng ít hơn chưa chắc nhanh hơn vì Nesterov tính thêm giá trị
hàm và L-BFGS có thể thử nhiều bước trong một vòng.

| Đặc tính và yêu cầu | Nên chọn | Bằng chứng trên cùng 5 hạt |
|---|---|---|
| Tỉ lệ thang đo 1,07, ưu tiên cách đơn giản | GD trên dữ liệu thô | GD cần 7 vòng cả trước và sau z-score. |
| Tương quan tuyệt đối trung bình 0,497, muốn tránh lưu lịch sử như L-BFGS | Nesterov sau z-score | 55 vòng so với 371 của GD và 131 của Adam. |
| Tương quan tuyệt đối trung bình 0,990 | L-BFGS sau z-score | 7 vòng với 12 lần tính gradient. Nesterov cần 426 vòng, Adam 2 354, GD chạm trần cả 5 hạt. |
| 99,01% phần tử bằng 0, phải giữ nguyên dữ liệu thô | Adam với $\alpha=0{,}1$ | 136 vòng so với 326 của L-BFGS và 761 của Nesterov. GD chạm trần cả 5 hạt. |
| Dữ liệu dày, độ lệch tâm đo được 10,30 | Z-score trước khi tối ưu | **Mặc định chỉ co giãn là sai.** Nesterov chạm trần cả 5 hạt, còn sau z-score chỉ cần 5 vòng. |

Ở độ thưa 99,01%, nếu chỉ cần giữ các số 0 (dạng CSR), Nesterov sau co giãn
cần 6 vòng, bằng khi dùng z-score. Trái dự đoán D6.2, ở cỡ này Adam đạt
ngưỡng nhanh hơn với z-score ở đa số hạt. Thời gian trung vị là 7,49 ms
với z-score và 9,26 ms với dữ liệu thô, chưa tính tiền xử lý.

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

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

<!-- Phụ trách: Vũ Văn Thắng. Đối chiếu trực tiếp report/du_doan.md với bộ số liệu chốt 19/12 trong results/. -->

### 8.1. Đối chiếu các dự đoán sai hoặc lệch so với `report/du_doan.md`

Các dự đoán về quy luật số điều kiện $\kappa$ (`D2.1–D2.3`), bậc $\sqrt{\kappa}$ và cách chọn $\mu$ của Nesterov (`D3.2–D3.3`), tác động của lệch tâm và bước học Adam (`D4.3–D4.5`), tỉ số chi phí và bộ nhớ đỉnh (`D5.2`, `D5.4`), cảnh báo kích cỡ nhỏ của dữ liệu thưa (`D6.1`, `D6.3`) cùng thứ tự độ nhạy `GD > Nesterov > L-BFGS > Adam` (`D8.1–D8.2`) đều khớp số liệu thực nghiệm. Bảng dưới tổng hợp các dự đoán **sai hoặc lệch đáng kể** và nguyên nhân số học:

| Mã | Dự đoán trước khi chạy | Số liệu thực tế (`results/`) | Nguyên nhân sai lệch |
|---|---|---|---|
| **D2.4** | GD sau `zscore` cần `20–30` vòng. | Trung vị **`7` vòng** (tuyến tính) và `13`–`17` vòng (logistic, họ thang đo). | Cận $\kappa\ln(1/\varepsilon)$ dùng xấp xỉ $1/\kappa$ lỏng khi $\kappa \approx 1{,}84$, dừng theo $f$ co theo $(1-\lambda_i/L)^2$, và sai số đầu trải trên khối giữa phổ thay vì dồn vào $\lambda_{\min}$ (mục 3.2). |
| **D3.1** | Nesterov `tho` cần ~`1 400` vòng ở $r = 100$ và chạm trần `10 000` ở $r = 1\,000$ (~`13 800` vòng). | Hội tụ đủ **`5/5` hạt**: trung vị `850` / `939` vòng ($r = 100$) và **`7 478` / `8 136` vòng** ($r = 1\,000$). | Cùng cơ chế với D2.4: tiêu chí dừng theo độ hụt hàm mục tiêu $f$ và phân bố phổ thực tế dễ đạt hơn cận trường hợp xấu nhất theo tham số. |
| **D3.4** | Với logistic, chuẩn vô cùng của gradient tại nghiệm đối chứng trên hệ gốc không vượt $10^{-10}$. | **23/55** nghiệm vượt ngưỡng. Giá trị lớn nhất là $1{,}97\times10^{-6}$ ở lệch tâm 10, hạt 0. | Thang đo và lệch tâm có thể khuếch đại gradient khi đổi về hệ gốc. Trong ví dụ ở mục 3.1, sai lệch ước tính của $f^*$ chỉ khoảng $7\times10^{-11}$, thấp hơn ngưỡng dừng tuyệt đối $10^{-8}$ trên hai bậc độ lớn. |
| **D4.1, D4.2** | Tỉ số vòng `tho/zscore` của Adam cỡ vài đến vài chục lần ở họ thang đo; gần nhau (`1`–vài lần) ở họ tương quan. | Họ thang đo tuyến tính chỉ **`1,00`–`1,90×`**; nhưng ở $\rho = 0{,}9$ lên tới **`6,32×`** (tuyến tính) và **`≥ 20,56×`** (logistic). | Dò $\alpha$ riêng cho từng trạng thái thu hẹp chênh lệch khi $\rho = 0$; khi $\rho$ cao trên dữ liệu thô, các cột $\sigma_j$ lớn có $w^*_j$ rất nhỏ buộc Adam lùi về $\alpha$ nhỏ nên chậm hơn `zscore` (mục 5.1). |
| **D5.1** | Tỉ số vòng `tho/zscore` của L-BFGS ở họ thang đo chỉ `5–30×` ($r = 100$) và `20–150×` ($r = 1\,000$). | **`78,12×` / `62,02×`** ($r = 100$) và **`714,16×` / `611,22×`** ($r = 1\,000$). | Cửa sổ $m = 10$ chỉ hiệu chỉnh hạng tối đa $2m = 20 < 51$ quanh $\gamma_k I$; khi phổ trải đều nhiều bậc (khác phổ gom cụm ở họ tương quan), L-BFGS liên tục mất thông tin độ cong cũ (mục 4.3). |
| **D6.2** | Ở $s = 0{,}99$, `zscore` phá độ thưa làm tổng thời gian thực của Adam tăng rõ rệt (`tho/zscore < 1`). | Ở $n = 2\,000$, tỉ số thời gian `tho/zscore` là **`0,758` `[0,445; 1,293]`** (tuyến tính) và **`1,071` `[0,678; 1,692]`** (logistic). | Cả hai khoảng 95% đều chứa `1` (không chênh lệch rõ): ở `nnz ≈ 970`, chi phí cố định $c_0$ của `scipy.sparse` và tốc độ BLAS dày xóa nhòa lợi thế FLOPs của CSR, đúng cảnh báo D6.1, D6.3. Phải lên $n = 80\,000$ mới thấy mỗi lần tính gradient sau `zscore` chậm gấp `6,09×` (mục 4.3). |
| **D7.1** | Tính tỉ số vòng `tho/zscore` của Nesterov theo từng hạt. Trung vị trên 5 hạt của hai mô hình chênh nhau không quá 2 lần. | **Đúng ở họ thang đo** với $r=100$ và $r=1\,000$. Ở độ thưa 99%, hai trung vị **126,83×** (tuyến tính) và **26,48×** (logistic) chênh **4,79 lần**. | Ở độ thưa 99%, khi chuyển từ tuyến tính sang logistic, số vòng trung vị sau `zscore` tăng từ 6 lên 43, gấp hơn 7 lần. Trên dữ liệu thô, số vòng chỉ tăng từ 761 lên 1 705. |
| **D7.2** | Nửa độ rộng khoảng tin cậy 95% của log tỉ số vòng từ 0,02 đến 0,10. Adam có trung vị lớn nhất. | Trung vị theo thuật toán dao động từ **0,108 đến 0,191**. Adam đứng đầu như dự đoán, nhưng cả bốn trung vị đều vượt 0,10. | Khoảng rộng nhất thuộc về Nesterov ở bài logistic thưa 99% (nửa độ rộng 1,722). Số vòng sau `zscore` dao động từ 22 đến 1 553 giữa 5 hạt (mục 7.4). |
| **D7.3** | Độ phủ khoảng 90%, dự kiến trong khoảng 85–95%. | **39/40** khoảng chứa giá trị tham chiếu, đạt **97,5%**, cao hơn dự đoán. | Chênh lệch 2,5 điểm phần trăm so với mức danh nghĩa 95% nhỏ hơn một sai số chuẩn mô phỏng (khoảng 3,4 điểm phần trăm). Chưa đủ bằng chứng để kết luận phủ thiếu hay phủ thừa (mục 7.2). |

### 8.2. Hạn chế của thiết kế thí nghiệm và phép đo

- **Trần 10 000 vòng.** Có 208/1 320 lượt chạm trần, riêng GD trên dữ liệu thô là 90/110. Sau khi loại các lần lặp của cấu hình gốc, **28/88** tổ hợp cấu hình, mô hình và thuật toán có dưới 2 hạt mà cả `tho` và `zscore` cùng hội tụ. Vì vậy, nhóm không tính được khoảng tin cậy hai phía cho tỉ số vòng ở 28 tổ hợp này. Trong đó, **26 tổ hợp** vẫn có cận dưới. Với GD ở $\rho=0{,}99$ trên cả hai mô hình, cả `tho` và `zscore` đều chạm trần ở cả 5 hạt nên **2 tổ hợp còn lại** không có cận dưới.
- **Số hạt giống và phạm vi kiểm tra độ phủ.** Với 5 hạt, khoảng tin cậy nhạy với biến động giữa các lần chạy. Chẳng hạn, ở bài logistic thưa 99%, khoảng 95% cho tỉ số vòng của Nesterov trải từ 4,08 đến 127,6. Nhóm mới kiểm tra độ phủ cho GD tuyến tính ở $r=10$, nơi cả hai trạng thái đều hội tụ. Độ phủ cho Adam và các cấu hình gần trần vẫn chưa được kiểm chứng.
- **Đơn giản hoá của dữ liệu tổng hợp và lưới tham số:** Cấu trúc tương quan đều chỉ tạo $1$ trị riêng lớn và $d - 1$ trị riêng trùng nhau, thuận lợi cho xấp xỉ hạng thấp của L-BFGS hơn phổ suy giảm từ từ của dữ liệu thực. Lưới mức ($r \in \{1, 10, 100, 1000\}$, $m \in \{0, 1, 10\}$) còn thưa nên chưa xác định chính xác ngưỡng chuyển $r \approx 30$ hay $m \approx 3$ ở D8.2. Ngoài ra, Adam giữ cố định $\varepsilon = 10^{-8}$ và có `7/66` trường hợp chọn $\alpha$ rơi vào biên lưới `{10⁻³, 1}`, còn L-BFGS cố định $m = 10$.
- **Nhiễu đo thời gian và giới hạn đo bộ nhớ:** Thời gian chạy đo trên một máy CPU duy nhất, mỗi vòng ở cỡ $n \le 8\,000$ chỉ vài chục đến vài trăm micro-giây nên nhạy với lập lịch hệ điều hành, và chưa cộng chi phí tiền xử lý tính $(\mu, \sigma)$. Ở chế độ đếm vòng, L-BFGS tự dừng sớm khi chạm sàn `float64`; còn `tracemalloc` chỉ theo dõi cấp phát qua Python/NumPy, không bắt được bộ nhớ cấp phát nội bộ tầng C/Fortran của SciPy.

### 8.3. Điều sẽ làm khác nếu thực hiện lại

1. **Kết hợp hai thước dừng bổ trợ:** Giữ thước số vòng/thời gian tới ngưỡng $10^{-6}$ cho vùng hội tụ, nhưng bổ sung thước **độ hụt sau ngân sách cố định** (ví dụ sau cùng số phép nhân ma trận hoặc cùng thời gian chạy) để định lượng chênh lệch ở `208` lượt chạm trần mà không vượt giới hạn `15` phút.
2. **Mở rộng lưới siêu tham số có điều kiện:** Tự động nới lưới bước học của Adam khi nghiệm dò chạm biên `10⁻³` hoặc `1`, đồng thời khảo sát thêm $\varepsilon \in \{10^{-8}, 10^{-4}, 10^{-1}\}$ của Adam và số cặp lịch sử $m \in \{3, 10, 25, 50\}$ của L-BFGS để thấy trực tiếp quá trình chuyển tiếp từ bậc một sang gần Newton khi $m \to d$.
3. **Đưa phổ thực tế và dữ liệu thưa chiều cao vào đối chứng:** Bổ sung họ dữ liệu tổng hợp có phổ hiệp phương sai suy giảm lũy thừa $\lambda_j \propto j^{-\alpha}$, quét mịn quanh ngưỡng $m \in [1, 10]$, và thử nghiệm trên ít nhất một tập dữ liệu thưa thực tế có cả $n$ lẫn $d$ lớn (đo gộp cả thời gian tiền xử lý `zscore` và `co_gian`).
4. **Ổn định phép đo chi phí và bất định:** Tăng số hạt giống lên `15–20` cho các cấu hình độ thưa và lệch tâm lớn; tách phép đo thời gian mỗi bước khỏi điều kiện thoát tìm kiếm theo hướng của SciPy để mọi thuật toán chạy đủ số bước cố định ở mọi kích cỡ $n$.

<!-- KẾT QUẢ CHÍNH: results/h3_ket_qua_chinh_ti_so.png (đánh dấu rõ trong mục được chọn). -->
