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

### Gia tốc Nesterov (Đồng Thanh Tuấn)

Nhóm tự cài Nesterov trong `src/b2/thuat_toan.py`. Đặt $x_{-1}=x_0$ và giữ hệ số
động lượng cố định trong từng lần chạy. Mỗi bước ngoại suy theo chuyển động trước
rồi dùng gradient tại điểm nhìn trước để hiệu chỉnh hướng đi.

$$
\beta=\frac{1-\sqrt{\mu/L}}{1+\sqrt{\mu/L}},\qquad
y_k=x_k+\beta(x_k-x_{k-1}),\qquad
x_{k+1}=y_k-\frac{1}{L}\nabla f(y_k).
$$

Với hồi quy tuyến tính, Hessian cố định, $L$ và $\mu$ là hai trị riêng lớn nhất
và nhỏ nhất. Khi $\kappa=L/\mu$ lớn, bước $1/L$ khiến GD tiến chậm theo hướng
ít cong nhất. Động lượng tích luỹ dịch chuyển trên hướng này. Với cùng độ hụt
tương đối đích $\varepsilon$, cận số vòng giảm từ $O(\kappa\log(1/\varepsilon))$
xuống $O(\sqrt{\kappa}\log(1/\varepsilon))$. Thí nghiệm bậc hai tách ảnh hưởng
của phổ Hessian khỏi việc sinh dữ liệu (`nesterov_quet_kappa.csv`).

Với logistic, $p_i(1-p_i)\leq 1/4$ cho cận trên toàn cục $L$. Nhóm lấy
$\mu=\lambda_{\min}(H(\theta^*))$. Khi xác suất gần 0 hoặc 1, trọng số cong có
thể tiến về 0 và hệ số chặn không chịu phạt L2. Vì vậy $\mu$ chỉ mô tả lân cận
nghiệm. Cận số vòng trên không được bảo đảm dọc toàn bộ quỹ đạo. Đặc biệt,
$L/\mu$ dùng để tính động lượng có thể lớn hơn $\kappa(H(\theta^*))$ đo tại nghiệm.
Nhóm so sánh với $\lambda_{\min}(H(\theta_0))$ trên cùng hạt, điểm đầu và $L$.

**Kiểm tra trên hàm bậc hai.** Với $d=50$, hạt 20262 và $\kappa$ lần lượt
1, 10, 30, 100, 1000, Nesterov cần 1, 18, 29, 56, 135 vòng, còn GD cần
1, 48, 119, 401, 2295 vòng. Bỏ trường hợp cả hai giải xong sau một bước,
độ dốc log–log của số vòng theo $\sqrt{\kappa}$ với Nesterov là 0,882 và
theo $\kappa$ với GD là 0,846. Tại $\kappa=100$, độ dốc log độ hụt theo
vòng là −0,207, gần $2\log(1-1/\sqrt{\kappa})$ (−0,211). Độ hụt là hàm
bậc hai của sai lệch tham số nên có thể giảm nhanh hơn cận lý thuyết.

**Thử hai cách chọn $\mu$ cho logistic.** Trên cấu hình gốc (tỉ lệ thang đo
100, các đặc tính khác bằng 0), $\mu$ tại điểm đầu lớn hơn tại nghiệm ở cả
5 hạt trong từng hệ. Dùng $\mu$ tại nghiệm giảm trung vị số vòng từ 1301
xuống 939 trên dữ liệu thô và từ 12 xuống 8 khi chỉ co giãn hoặc z-score.
Cả 30 lần đều đạt ngưỡng. Kết quả này ủng hộ D3.3 trên cấu hình đã thử
(`nesterov_anh_huong_mu.csv`).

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

## 5. Ưu điểm và nhược điểm

## 6. Bảng quyết định và thí nghiệm nghịch

Khi chọn giữa GD và Nesterov, so thời gian của các lần cùng đạt ngưỡng trên
cùng hạt. Nesterov phải tiết kiệm đủ số vòng để bù lần tính hàm bổ sung mỗi
vòng. Với dữ liệu thưa, cần tính cả ảnh hưởng của việc z-score làm ma trận
trở nên dày trong cả hai lần đánh giá, còn phép chỉ co giãn giữ được cấu trúc CSR.

**So sánh riêng GD và Nesterov trên hồi quy tuyến tính.** Bảng dùng trung vị
5 hạt trong `chi_tiet_luoi.csv`, giữ tỉ lệ thang đo 100. Trần là 10 000 vòng.

| Trường hợp | Lựa chọn | Căn cứ |
|---|---|---|
| Tương quan 0, z-score | GD nếu ưu tiên cách đơn giản | Nesterov cần 5 vòng so với 7 của GD nhưng mất 1,17 ms so với 1,12 ms. |
| Tương quan 0,5, z-score | Nesterov | 55 vòng so với 371 của GD, thời gian giảm từ 36,92 xuống 9,45 ms. |
| Tương quan 0,99, z-score | Nesterov | Đạt ngưỡng sau 426 vòng ở trung vị. GD chạm trần cả 5 hạt. |
| Lệch tâm 10 | Z-score trước Nesterov | Trung vị 5 vòng. Dữ liệu thô và chỉ co giãn đều chạm trần cả 5 hạt. |

Dòng đầu là phản ví dụ cho việc chọn thuật toán chỉ theo số vòng. Chênh lệch
thời gian rất nhỏ và phụ thuộc máy, chưa đủ để kết luận GD luôn nhanh hơn.

## 7. Định lượng bất định

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

<!-- KẾT QUẢ CHÍNH: results/h3_ket_qua_chinh_ti_so.png (đánh dấu rõ trong mục được chọn). -->
