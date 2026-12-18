# Chuẩn hoá đặc trưng đổi điều gì — Báo cáo đồ án B2

<!-- Tối đa 12 trang. Mục 3 + 4 + 5 >= một nửa số trang. Mọi con số phải tìm được trong results/. -->

## 1. Bài toán, dữ liệu và sự thật đối chứng

<!-- Phụ trách: Thông. Công thức và bảng lấy từ code và config; các đoạn giải thích là câu
     trả lời của Thông. Số trong bảng hiện lấy từ results_kham_pha/ (script khám phá, 1 hạt giống). Khi run_all
     chạy được phải thay bằng số trong results/ (quy định: mọi con số tìm được trong results/). -->

### 1.1. Bài toán

Cho dữ liệu X ∈ ℝ^(n×d) (n = 2000 mẫu, d = 50 đặc trưng) và nhãn y, ta cực tiểu

f(w, b) = (1/n) Σᵢ ℓ(xᵢᵀw + b, yᵢ) + (λ/2)‖w‖²,  λ = 10⁻⁴,

với hai mô hình:

- hồi quy tuyến tính: ℓ(z, y) = ½(z − y)²;
- hồi quy logistic: ℓ(z, y) = log(1 + eᶻ) − y·z, với y ∈ {0, 1}.

Hệ số chặn b không bị phạt. Phạt L2 luôn tính trên **hệ số gốc** w, ở mọi trạng thái chuẩn hoá.

**Vì sao phạt trên hệ số gốc.** Nếu ở trạng thái zscore ta phạt thẳng hệ số mới v, thì vì
vⱼ = σⱼwⱼ nên (λ/2)‖v‖² = (λ/2)Σⱼ σⱼ²wⱼ²: mỗi wⱼ thực chất chịu hệ số phạt λσⱼ². Với r = 1000,
cột có σⱼ = 1000 bị phạt nặng hơn cột có σⱼ = 1 tới 10⁶ lần. Tại cùng một θ gốc, hai trạng thái
cho cùng dự đoán nên phần mất mát như nhau, nhưng phần phạt khác nhau. Vì vậy hai hàm mục tiêu
không bằng nhau và θ* cũng khác. Chúng chỉ trùng khi mọi σⱼ = 1 hoặc λ = 0. Phần dịch tâm μ thì
không gây khác biệt, vì hệ số chặn (không bị phạt) hấp thụ nó.

Khi nghiệm, f* và độ cong của số hạng phạt đều đổi, chênh lệch số vòng giữa các trạng thái trộn
hai thứ: hiệu ứng điều kiện hoá của chuẩn hoá (thứ ta muốn đo) và hiệu ứng của việc chuyển sang
một bài toán khác do đổi số hạng phạt. Để chỉ đo tác động của chuẩn hoá, ta giữ phạt trên w ở mọi
trạng thái, tức ở zscore phạt (λ/2)Σⱼ(vⱼ/σⱼ)². Khi đó mọi trạng thái có cùng θ* và f*, chỉ khác
cách tham số hoá. Cách làm thông thường "`StandardScaler` rồi `Ridge`" phạt v, tức là chọn một mô
hình khác. Cách đó không sai, nhưng không dùng được cho phép so sánh của đề tài này.

### 1.2. Ba trạng thái chuẩn hoá

| Trạng thái | Biến đổi | Đổi hệ số | Giữ độ thưa? |
| --- | --- | --- | --- |
| `tho` | x' = x | v = w, c = b | có |
| `zscore` | x' = (x − μ)/σ | v = σ ⊙ w, c = b + μᵀw | không |
| `co_gian` | x' = x/σ | v = σ ⊙ w, c = b | có |

Đây chỉ là đổi biến: tại mỗi θ gốc, f ở ba trạng thái bằng nhau (test
`test_f_bat_bien_qua_chuan_hoa`). Trong hệ của trạng thái, phạt có trọng số 1/σⱼ² để vẫn
bằng (λ/2)‖w‖². Ba trạng thái có **cùng nghiệm** θ*; chỉ hình học của bài toán (Hessian, κ)
thay đổi.

### 1.3. Dữ liệu tổng hợp

Mỗi cột sinh theo xⱼ = σⱼ(Zⱼ + m), sau đó nhân với mặt nạ thưa:

- **tương quan đều**: Zⱼ = √ρ·g + √(1 − ρ)·eⱼ, với g chung cho mọi cột và g, eⱼ ~ N(0, 1)
  độc lập, nên corr(Zⱼ, Zₖ) = ρ;
- **thang đo**: σⱼ trải đều trên thang log từ 1 tới r;
- **lệch tâm**: m cộng *trước* mặt nạ, nên số 0 của độ thưa là 0 thật;
- **độ thưa**: mỗi phần tử bị đặt bằng 0 với xác suất s; lưu dạng CSR khi s > 0.

Nhãn sinh từ X đã z-score: η = X_zscore·v + b, với v ~ N(0, I/d). Từ đó
y_tuyến tính = η + 0,5·ε và y_logistic ~ Bernoulli(sigmoid(η)).

**Vì sao nhãn sinh từ X đã chuẩn hoá.** Nếu sinh từ X thô, đóng góp của cột j vào η là xⱼvⱼ,
có độ lệch chuẩn σⱼ|vⱼ|. Với cùng vⱼ, cột có σⱼ = 1000 đóng góp lớn gấp 1000 lần về độ lệch
chuẩn, tức gấp 10⁶ lần về phương sai. Khi đó Var(η) = Σⱼσⱼ²vⱼ² bị các cột có σ lớn chi phối và
lên cỡ 10⁶ (độ lệch chuẩn của η cỡ 1000), trong khi với X đã chuẩn hoá thì Var(η) ≈ ‖v‖² ≈ 1.

Với logistic, η lớn như vậy làm nhãn gần như tất định và dữ liệu gần như tách được tuyến tính.
Nếu tách được hoàn toàn mà không có phạt thì logistic không có nghiệm hữu hạn: θ* chạy ra vô cùng.
Có phạt L2 thì θ* hữu hạn, nhưng độ lớn của nó do λ quyết định chứ không phản ánh v thật. Về tối
ưu, sigmoid bão hoà nên gradient và Hessian gần bằng 0. Mặt mất mát vì vậy rất phẳng và điều kiện
xấu: hội tụ chậm vì bài toán gần như tách được, chứ không phải vì thang đo.

Như vậy, nếu sinh nhãn từ X thô thì khi r tăng có hai thứ cùng thay đổi:

1. thang đo và độ điều kiện của đặc trưng, là thứ ta muốn nghiên cứu;
2. bản thân bài toán học: phân phối của η, tỉ lệ tín hiệu trên nhiễu, mức tách được của dữ liệu,
   và kéo theo θ*, f*.

Sinh nhãn từ X đã chuẩn hoá giữ cố định thứ hai: phân phối của η và độ khó thống kê giống nhau ở
mọi r. Khi r tăng, chỉ còn thang đo của X thay đổi, nên chênh lệch số vòng có thể quy cho thang đo.

**Lưới thí nghiệm.** Cấu hình gốc là r = 100, ρ = 0, s = 0, m = 0. Mỗi họ đổi đúng một đặc
tính từ cấu hình gốc:

| Họ | Các mức |
| --- | --- |
| thang đo r | 1, 10, 100, 1000 |
| tương quan ρ | 0; 0,5; 0,9; 0,99 |
| độ thưa s | 0; 0,9; 0,99 |
| lệch tâm m (theo σ) | 0, 1, 10 |

Tổng cộng 11 cấu hình khác nhau × 2 mô hình × 3 trạng thái × 4 thuật toán × 5 hạt giống.

**Vì sao cấu hình gốc là r = 100.** Ở r = 1, thang đo không lệch nên chuẩn hoá gần như không cải
thiện κ. So `tho` với `zscore` trên họ thưa khi đó chỉ cho thấy chuẩn hoá chẳng được lợi gì: không
có lợi ích về điều kiện hoá để đặt lên bàn cân với cái giá "mất độ thưa do trừ trung bình". Câu
hỏi "mất độ thưa có đáng không" vì thế không trả lời được, vì đáp án hiển nhiên là không nên
chuẩn hoá.

Gốc r = 100 gần với dữ liệu thật hơn: các cột khác đơn vị (đếm từ, số tiền, cờ 0/1), thường kèm
thưa. Ở đó chuẩn hoá có lợi thật vì giảm phần κ do thang đo, nhưng cũng có cái giá thật. Với họ
thưa, trừ trung bình làm ma trận đặc lại. Với họ tương quan, chuẩn hoá không sửa được phần κ do
tương quan gây ra. Có cả lợi lẫn hại thì câu hỏi "có nên chuẩn hoá" mới có ý nghĩa.

Mặt trái của lựa chọn này là hiện tượng chạm trần. GD ở dữ liệu thô chạm trần 10 000 vòng ở mọi
cấu hình có r ≥ 100, tức 9/11 cấu hình. Số vòng quan sát được khi đó bị kiểm duyệt phải: giá trị
ghi nhận bằng mức trần, không phải số vòng thật. Hệ quả:

1. Ở các cấu hình đó, GD ở dữ liệu thô đều ra cùng một con số là mức trần. Mọi khác biệt do
   tương quan, thưa hay lệch tâm bị che mất, nên không tách được tác động riêng của từng yếu tố
   lên GD ở dữ liệu thô.
2. Tỉ số thô/zscore thực chất là trần/zscore: chỉ là cận dưới, và phụ thuộc vào mức trần ta tự
   chọn. Khoảng tin cậy tính như bình thường (kể cả bootstrap) sẽ lệch và hẹp giả tạo vì các giá
   trị dồn về trần.

Có ba cách xử lý: nâng trần; dùng phương pháp cho dữ liệu kiểm duyệt (Kaplan–Meier, Tobit); hoặc
đổi thước đo, chẳng hạn đo khoảng cách f − f* tại trần thay cho số vòng.

<!-- CẦN CẬP NHẬT khi nhóm chốt (PR #8): cách nhóm thực sự dùng. Hiện dự kiến: loại cặp chạm
     trần khỏi khoảng tin cậy, đếm riêng (so_cap_cham_tran) và báo cận dưới trần/zscore. Không
     được viết là đã dùng Kaplan–Meier/Tobit nếu không làm. -->


**Đặc tính đo lại trên mẫu thật** (không tin con số danh nghĩa, hạt giống khám phá):

| Cấu hình | r đo | ρ đo | s đo | m đo |
| --- | --- | --- | --- | --- |
| r = 1 | 1,06 | 0,018 | 0 | 0,045 |
| r = 10 | 9,99 | 0,018 | 0 | 0,050 |
| r = 100 (gốc) | 96,0 | 0,018 | 0 | 0,065 |
| r = 1000 | 966 | 0,019 | 0 | 0,052 |
| ρ = 0,5 | 102 | 0,503 | 0 | 0,046 |
| ρ = 0,9 | 101 | 0,896 | 0 | 0,059 |
| ρ = 0,99 | 99,8 | 0,990 | 0 | 0,018 |
| s = 0,9 | 94,8 | 0,017 | 0,899 | 0,049 |
| s = 0,99 | 118 | 0,006 | 0,990 | 0,049 |
| m = 1 | 101 | 0,018 | 0 | 1,08 |
| m = 10 | 98,1 | 0,019 | 0 | 10,5 |

(ρ đo là trung bình |hệ số tương quan| ngoài đường chéo; m đo là max |μⱼ|/σⱼ.)

Đặc tính đo khớp danh nghĩa, trừ hai chỗ lệch. Cả hai đều giải thích được bằng dao động của mẫu
hữu hạn, không phải lỗi sinh dữ liệu.

- **ρ đo ≈ 0,018 khi ρ = 0.** Với hai cột độc lập, hệ số tương quan mẫu xấp xỉ N(0, 1/n). Với
  n = 2000, độ lệch chuẩn của nó là 1/√2000 ≈ 0,0224. ρ đo lấy trung bình của |r| nên luôn dương,
  với kỳ vọng E|r| ≈ 0,0224·√(2/π) ≈ 0,018, khớp với giá trị đo. Đây là độ chệch tất yếu của
  thống kê |r|, không có tương quan thật nào bị cài vào.
- **r đo = 118 ở s = 0,99.** Mỗi cột chỉ còn khoảng 20 số khác 0, nên σ ước lượng rất kém chính
  xác. Bản thân số phần tử khác 0 dao động khoảng ±√20 ≈ ±4,5 (khoảng 22 %), làm σ lệch khoảng
  11 %. Giá trị của 20 phần tử đó góp thêm khoảng 1/√(2·20) ≈ 16 %. Gộp lại, sai số tương đối của
  σ cỡ 15–20 %. Tỉ số r đo = max σ / min σ còn khuếch đại nhiễu này theo một chiều cố định: cột có
  σ lớn nhất thường là cột bị nhiễu đẩy lên, cột nhỏ nhất thường là cột bị đẩy xuống. Chỉ cần mỗi
  đầu lệch khoảng 8 % đã có 1,08/0,92 ≈ 1,17. Vì vậy r đo bị chệch lên, không dao động đối xứng
  quanh 100.

Ảnh hưởng đến kết luận: ρ ≈ 0,018 không đáng kể và không ảnh hưởng đến κ. Với r = 118, vì κ tăng
cỡ r², κ của họ thưa có thể lớn hơn danh nghĩa khoảng 1,4 lần. Dữ liệu xác nhận điều này: κ_thô
ở s = 0,99 là 1,39·10⁴, so với 1,02·10⁴ ở cấu hình gốc (gấp 1,36 lần). So `tho` với `zscore`
trong cùng một cấu hình thì không sao. Nhưng nếu so số vòng giữa họ thưa và họ đặc "cùng
r = 100", phần chênh này là một yếu tố gây nhiễu. Vì vậy báo cáo luôn ghi r và κ đo được bên cạnh
giá trị danh nghĩa, và kiểm tra rằng kết luận không đổi khi dùng giá trị đo.

### 1.4. Sự thật đối chứng

Nghiệm θ* (`nghiem_doi_chung`, phần của Tuấn) được giải trong hệ zscore, nơi bài toán có điều
kiện tốt, rồi đổi về hệ gốc:

- tuyến tính: giải trực tiếp bằng bình phương tối thiểu trên ma trận ghép phạt (`lstsq`),
  không lặp;
- logistic: `scipy.optimize.minimize(method="trust-exact")` với Hessian chính xác; chấp nhận
  khi ‖∇f(θ*)‖∞ ≤ 10⁻⁸ trong hệ zscore.

Mọi thuật toán đo độ hụt tương đối (f(θₖ) − f*)/(f(θ₀) − f*) và dừng khi ≤ 10⁻⁶ hoặc sau
10 000 vòng. Nếu f(θₖ) < f* quá 10⁻⁹ thì chương trình dừng với lỗi: đối chứng sai không được im
lặng (test `test_bo_dung_bat_loi_f_sao_sai`).

**Sai số của chính nghiệm đối chứng**, ‖∇f(θ*)‖∞ trên hệ gốc:

| Cấu hình | tuyến tính | logistic |
| --- | --- | --- |
| r = 1 | 8·10⁻¹⁶ | 2·10⁻¹⁶ |
| r = 10 | 3·10⁻¹⁵ | 2·10⁻⁹ |
| r = 100 (gốc) | 1·10⁻¹³ | 1·10⁻¹³ |
| r = 1000 | 4·10⁻¹³ | 6·10⁻⁸ |
| ρ = 0,5 / 0,9 / 0,99 | 3·10⁻¹⁴ / 6·10⁻¹³ / 6·10⁻¹⁵ | 4·10⁻⁹ / 1·10⁻⁸ / 6·10⁻⁹ |
| s = 0,9 / 0,99 | 1·10⁻¹⁴ / 2·10⁻¹⁴ | 4·10⁻⁹ / 5·10⁻¹⁵ |
| m = 1 / 10 | 2·10⁻¹³ / 3·10⁻¹² | 2·10⁻¹¹ / 4·10⁻¹¹ |

**Sai số này đủ nhỏ để tin ngưỡng dừng.** Gần cực tiểu, f(θ) − f* ≈ ½gᵀH⁻¹g ≤ ‖g‖₂²/(2μ). Vì f*
là cùng một số ở mọi trạng thái, ta tính trong hệ zscore, nơi nghiệm được kiểm tra với
‖g‖∞ ≤ 10⁻⁸, tức ‖g‖₂ ≤ √51·10⁻⁸ ≈ 7·10⁻⁸. Trị riêng nhỏ nhất μ của Hessian trong hệ zscore đo
được từ 1,2·10⁻³ đến 0,7. Trong hệ này phần phạt chỉ còn λ/σⱼ², nên μ đến từ phần dữ liệu chứ
không từ λ.

- Trường hợp xấu nhất (logistic, ρ = 0,99, μ = 1,24·10⁻³): sai lệch của f* tối đa
  (7·10⁻⁸)²/(2·1,24·10⁻³) ≈ 2·10⁻¹², so với ngưỡng dừng tuyệt đối 10⁻⁶·(f(θ₀) − f*) ≈ 8·10⁻⁸.
  Biên an toàn khoảng 4–5 bậc.
- Logistic r = 1000 (μ = 0,12): sai lệch tối đa khoảng 2·10⁻¹⁴, so với ngưỡng 1,7·10⁻⁷, tức
  khoảng 7 bậc.

Sai lệch của f* đối chứng vì thế không làm thay đổi vòng dừng của thuật toán nào.

Gradient trên hệ gốc của logistic r = 1000 (≈ 6·10⁻⁸) lớn hơn ngưỡng 10⁻⁸ không có nghĩa là
nghiệm sai. Theo quy tắc chuỗi, ∂f/∂wⱼ = σⱼ·∂f/∂vⱼ. Các cột có σⱼ lớn (tới khoảng 1000) khuếch
đại thành phần gradient tương ứng, nên cùng một nghiệm có ‖∇_v f‖ ≲ 10⁻⁸ nhưng ‖∇_w f‖ ≈ 6·10⁻⁸.
Đó vẫn là cùng một điểm θ với cùng giá trị f; chỉ chuẩn của gradient phụ thuộc hệ tọa độ vì nó đổi
theo phép co giãn trục. Vì vậy nhóm báo sai số bằng đại lượng bất biến theo hệ tọa độ: độ hụt
f(θ) − f* hoặc dạng tương đối (f(θ) − f*)/(f(θ₀) − f*). Đại lượng này bất biến vì hàm phạt được
định nghĩa thống nhất trên w (mục 1.1). Nếu muốn một thước đo dựa trên gradient thì dùng Newton
decrement √(gᵀH⁻¹g), vốn bất biến dưới mọi phép biến đổi tuyến tính của tham số.

<!-- Số μ và f(θ₀) − f* lấy từ chuan_bi, hạt giống khám phá; khi có results/ thì thay. -->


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

### 3.2. Sai số dừng tối ưu

<!-- Số liệu mục 3.2 hiện lấy từ results_kham_pha/ (scripts/kham_pha_kappa.py, 1 hạt giống).
     Thay bằng số trong results/ khi run_all chạy được; độ dốc log–log cần được run_all ghi ra bảng. -->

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
ngưỡng nhanh hơn với z-score trên cả 5 hạt. Thời gian trung vị là 7,49 ms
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

<!-- KẾT QUẢ CHÍNH: results/h3_ket_qua_chinh_ti_so.png (đánh dấu rõ trong mục được chọn). -->
