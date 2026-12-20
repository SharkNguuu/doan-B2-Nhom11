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
Ở cấu hình gốc `zscore`, đỉnh bộ nhớ cấp phát thêm của L-BFGS gấp 1,60 / 1,37 lần GD,
dưới mức 2–3 lần dự đoán. Chỉ có số đo ở $n=2\,000$ nên chưa kiểm chứng được độ dốc bộ nhớ.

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

Ở độ thưa 99%, bảng so sánh `zscore/tho` theo **thời gian mỗi vòng** $T/K$ (D6.1, Hình 4).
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

![Hình 4. Thời gian mỗi vòng trên thang log–log. Hai cỡ 20 000 và 80 000 nằm ngoài hồi quy.](../results/h4_chi_phi_log_log.png)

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

<!-- Phụ trách: Vũ Văn Thắng. Đối chiếu report/du_doan.md với results/ chốt 19/12.
     Nguồn: chi_tiet_luoi.csv, khoang_tin_cay.csv, nesterov_anh_huong_mu.csv, do_phu.csv.
     D5.1–D5.4 và D6.1, D6.3 còn được đối chiếu ở mục 4. -->

### 8.1. Dự đoán nào sai và vì sao?

Ở cấu hình gốc, tỉ số vòng `tho/zscore` giảm theo thứ tự **GD > Nesterov > L-BFGS > Adam**
trên cả hai mô hình (D8.1). Ngay cả cận dưới của GD cũng vượt tỉ số của Nesterov.
Xu hướng của $\kappa$ phù hợp với D2.1–D2.3. Với Nesterov logistic sau `zscore`, dùng $\mu$
tại nghiệm thay cho giá trị ban đầu giúp giảm số vòng trung vị từ 12 xuống 8 (D3.3).

**D3.2 đánh giá thấp tỉ số vòng của Nesterov.** Trên tuyến tính ở $r=10$, $100$ và
$1\,000$, căn bậc hai của tỉ số $\kappa$ (`tho/zscore`) cho 7,72×, 75,58× và 772,22×.
Tỉ số vòng thực tế đạt 15,31×, 163,33× và 1 399,48× (trung bình nhân trên 5 cặp hạt).
Cận theo $\sqrt{\kappa}$ mô tả trường hợp xấu nhất của từng lần chạy. Sau `zscore`,
trung vị chỉ còn 5 vòng ở cả ba mức nên tỉ số nhạy với chênh lệch một vòng.

**D5.1 đúng ở tương quan cao.** Với $\rho=0{,}99$, L-BFGS sau `zscore` cần trung vị
7 / 34 vòng, dưới 30 / 60 vòng như dự đoán. Khi lệch tâm bằng 10, L-BFGS thô chạm trần
ở 4/5 và 2/5 hạt. Các cặp số ghi theo thứ tự **tuyến tính / logistic**.

| Dự đoán | Kết quả đo | Giải thích |
|---|---|---|
| **D2.4** GD cần 20–30 vòng sau `zscore`. | Trung vị 7 / 13–17 vòng trong họ thang đo. | Với tuyến tính, độ hụt hàm theo từng hướng giảm theo bình phương hệ số co của sai số (mục 3.2). |
| **D3.1** Nesterov thô cần 1 400 vòng ở $r=100$, chạm trần ở $r=1\,000$. | Cả 5 hạt hội tụ. Trung vị lần lượt là 850 / 939 và 7 478 / 8 136 vòng. | Cận trường hợp xấu nhất bỏ qua việc các hướng có độ cong nhỏ đóng góp ít vào độ hụt hàm. |
| **D3.4** Chuẩn vô cùng của gradient logistic tại nghiệm đối chứng không quá $10^{-10}$. | Trên hệ gốc, 23/55 nghiệm vượt ngưỡng, lớn nhất $1{,}97\times10^{-6}$. | Đổi về hệ gốc có thể khuếch đại gradient khi lệch tâm lớn. Sai lệch ước tính của $f^*$ vẫn nhỏ (mục 3.1). |
| **D4.1–D4.2** Tỉ số vòng `tho/zscore` của Adam đạt vài đến vài chục lần ở họ thang đo, chỉ vài lần ở họ tương quan. | Tuyến tính đạt 1,00–1,90× ở họ thang đo. Với $\rho=0{,}9$, tỉ số là 6,32× và ít nhất 20,56×. | Adam điều chỉnh từng toạ độ nên khó khử tương quan. Cận dưới của logistic tính cả 3/5 lượt thô chạm trần. |
| **D5.1** Với $r=1\,000$, L-BFGS có $G/K$ khoảng 1,2–2,5 ở `tho` và 1,0–1,2 ở `zscore`. | Trung vị 5 hạt ở `tho` thấp hơn ở `zscore` trên cả tuyến tính (1,065 so với 1,25) và logistic (1,063 so với 1,20). | $G$ tính cả gradient ban đầu. Chỉ cần thêm một gradient mỗi vòng trong 4 vòng thì $G/K=5/4$. |
| **D6.2** Z-score làm tăng tổng thời gian Adam ở độ thưa 99%. | Ở 2 000 mẫu, `tho/zscore` đạt 0,758 [0,445–1,293] và 1,071 [0,678–1,692]. | Hai khoảng 95% chứa 1 nên chưa thể kết luận tổng thời gian tăng. Mức 6,09× ở mục 4.3 là tỉ số `zscore/tho` của $T/G$ ở 80 000 mẫu. |
| **D7.1** Trung vị tỉ số vòng Nesterov theo hạt chênh tối đa 2 lần giữa hai mô hình. | Đúng ở $r=100$ và $r=1\,000$. Với độ thưa 99%, hai trung vị 126,83× và 26,48× chênh 4,79 lần. | Từ tuyến tính sang logistic, trung vị số vòng tăng từ 6 lên 43 sau `zscore`, còn trên dữ liệu thô từ 761 lên 1 705. |
| **D7.2** Nửa độ rộng khoảng 95% của log tỉ số vòng là 0,02–0,10. | Sau khi bỏ cấu hình lặp, trung vị theo thuật toán là 0,108–0,191. Adam có trung vị cao nhất. | Khoảng rộng nhất thuộc về Nesterov logistic thưa 99% (nửa độ rộng 1,722). Sau `zscore`, số vòng dao động từ 22 đến 1 553. |
| **D7.3** Độ phủ 85–95%. | 39/40 khoảng chứa giá trị tham chiếu (97,5%). | Chênh 2,5 điểm phần trăm so với 95%, dưới một sai số chuẩn mô phỏng (3,4 điểm). Chưa thể kết luận phủ thừa. |

### 8.2. Hạn chế và điều sẽ làm khác

Sau khi bỏ các dòng lặp, 28/88 tổ hợp cấu hình, mô hình và thuật toán thiếu khoảng tin cậy
hai phía vì có dưới 2 cặp cùng hội tụ. Trong đó, 26 tổ hợp còn cận dưới. Riêng GD ở
$\rho=0{,}99$ trên cả hai mô hình, `tho` và `zscore` đều chạm trần ở mọi hạt.

| Hạn chế | Nếu thực hiện lại |
|---|---|
| **Trần 10 000 vòng.** Có 208 trên 1 320 lượt chạm trần, riêng GD thô là 90/110. | So sánh độ hụt khi các thuật toán đã thực hiện cùng số phép nhân ma trận–vector. |
| **Phạm vi.** Dữ liệu tổng hợp, 5 hạt. Chỉ kiểm tra độ phủ cho GD tuyến tính ở $r=10$. Chưa xác nhận các mốc $r=30$, $m=3$ (D8.2). | Thử dữ liệu thưa thực tế, thêm mức quanh hai mốc, tăng số hạt và kiểm tra độ phủ gần trần. |
| **Tham số.** Adam thô chạm trần cả 5 hạt ở $m=10$ trên cả hai mô hình (D4.3–D4.4). Ở họ thang đo với $r\ge100$, bước chọn trên dữ liệu thô nhỏ hơn sau `zscore` (D4.5). | Mở rộng lưới vì 7/66 bước học nằm ở biên. So bước chung với bước dò riêng cho Adam. Thử nhiều độ dài lịch sử L-BFGS. |
| **Chi phí.** Đo trên một máy, chưa tính chuẩn hoá và dò bước. `tracemalloc` chỉ đo ở hạt 0, tối đa 50 vòng. | Đo riêng tiền xử lý và bộ nhớ đỉnh theo $n$. Ghi lý do SciPy dừng L-BFGS và số bước thử trong từng lần tìm kiếm dọc hướng. |

<!-- KẾT QUẢ CHÍNH: results/h3_ket_qua_chinh_ti_so.png (đánh dấu rõ trong mục được chọn). -->
