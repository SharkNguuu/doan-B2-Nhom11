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

<!-- Phụ trách: Thiên. Khung + lý thuyết viết trước; ô [..] điền từ results/ khi run_all chạy được. -->

### 5.1. Adam: cơ chế và điều cần kiểm chứng

Với g_t = ∇f(θ_{t−1}), mọi phép toán theo từng toạ độ:

m_t = β₁m_{t−1} + (1 − β₁)g_t,  v_t = β₂v_{t−1} + (1 − β₂)g_t²,
m̂_t = m_t/(1 − β₁ᵗ),  v̂_t = v_t/(1 − β₂ᵗ),  θ_t = θ_{t−1} − α·m̂_t/(√v̂_t + ε).

Nhóm dùng β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸ (`config.yaml`). Hiệu chỉnh bias (chia 1 − βᵗ) bù cho việc m, v khởi tạo bằng 0 nên bị kéo về 0 ở các vòng đầu. Cài đặt dùng gradient đầy đủ (tất định), nên mọi dao động quanh nghiệm đến từ bước học cố định chứ không phải từ nhiễu lấy mẫu.

**Chọn bước học.** α được dò trên lưới {10⁻³, 10⁻², 10⁻¹, 1}, riêng cho từng trạng thái (thô, z-score, co giãn), cùng lưới và cùng trần vòng, trên hạt giống riêng (999) không dùng lại để đánh giá. Tiêu chí: trong các bước hội tụ lấy bước có ít vòng nhất; nếu không bước nào hội tụ thì lấy bước có độ hụt cuối nhỏ nhất. Bước đã chọn: [bảng: cấu hình × trạng thái → α]. Vì mỗi trạng thái được dò bước riêng, tỉ số thô/z-score của Adam so sánh hai trạng thái đã được tinh chỉnh tốt nhất trên lưới. Tiêu chí này có hai điểm yếu: nếu bước chọn rơi vào biên lưới ([__] lượt chọn 10⁻³) thì lưới có thể chưa đủ rộng; và bước chọn trên một hạt giống có thể không tối ưu cho các hạt giống khác.

**Vì sao Adam ít nhạy thang đo hơn GD.** Nhân gradient của toạ độ j với hằng số c_j làm tử m̂_j và mẫu √v̂_j cùng nhân c_j, nên bước không đổi (khi ε đủ nhỏ). Ở vòng đầu (k = 1) có m̂ = g và v̂ = g², nên bước là α·g/(|g| + ε) ≈ α·sign(g): mọi toạ độ dịch cỡ α bất kể gradient lớn hay nhỏ. Chia cho √v̂_j là một tiền điều kiện **đường chéo**, có tác dụng gần như chia mỗi cột cho σ_j. Nhưng Adam không bất biến theo cách tham số hoá: bước mỗi toạ độ cỡ α trong không gian w, còn w*_j ∝ 1/σ_j. Ở dữ liệu thô, cột có σ lớn có w* rất nhỏ nên bước α dễ vượt nghiệm; vì vậy thô vẫn chậm hơn z-score một chút (dự đoán D4.1).

**Vì sao không sửa được tương quan và lệch tâm.** Tiền điều kiện đường chéo chỉ xử lý được chênh lệch thang đo. Phần ngoài đường chéo của ma trận tương quan R vẫn còn, nên κ ≈ (1 + 49ρ)/(1 − ρ) không đổi (D2.2). Lệch tâm m làm các cột gần cùng hướng với cột hệ số chặn, tương đương tương quan hiệu dụng ρ_eff = m²/(1 + m²) (D4.3), nên Adam ở dữ liệu thô vẫn bị ảnh hưởng; trừ trung bình (z-score) mới sửa được.

**Hai hành vi chỉ có ở Adam.**
1. *Ảnh hưởng của ε.* ε chặn mẫu số khi √v̂_j nhỏ; gần nghiệm, khi gradient tiến về 0, ε bắt đầu chi phối bước. Nhóm đo bằng cách đổi ε trong {[..]}, giữ nguyên bước học đã chọn, và báo số vòng và độ hụt cuối: [kết quả].
2. *Bước cố định không đảm bảo đạt 10⁻⁶.* Khi g → 0, tỉ số m̂/√v̂ không nhất thiết → 0 nên bước vẫn cỡ α, và Adam dao động quanh nghiệm thay vì hội tụ chính xác. Nhóm báo các lượt Adam chạm trần kèm `hut_cuoi` để phân biệt "trượt sát ngưỡng" với "còn rất xa" (mục 3.2).

**Kiểm chứng (số từ results/):**

| Họ | Quan sát (thô → z-score) | Khớp D4.x? |
| --- | --- | --- |
| Thang đo r = 100 | [__ vòng → __ vòng, tỉ số __] | [..] |
| Tương quan ρ = 0,9 | [__ → __] | [..] |
| Lệch tâm m = 10 | [__ → __] | [..] |
| ε ∈ {[..]} | [số vòng / độ hụt cuối] | [..] |

### 5.2. Bảng ưu và nhược điểm của bốn thuật toán

Số vòng là trung vị 5 hạt giống ở cấu hình gốc (r = 100), lấy từ `ket_qua.csv`.

| Thuật toán | Ưu điểm (có số) | Nhược điểm (có số) |
| --- | --- | --- |
| GD | Đơn giản, 1 lần f_va_grad mỗi vòng; ở z-score cần [__] vòng. | Nhạy thang đo nhất: ở dữ liệu thô chạm trần ở [__/11] cấu hình, tỉ số thô/z-score ≥ [__]. |
| Nesterov | Số vòng ∝ √κ: z-score [__] vòng; thô r = 100 chỉ [__] vòng (GD: [__]). | Cần L, μ; với logistic μ chỉ là ước lượng cục bộ, ảnh hưởng [__]% số vòng. |
| Adam | Ít nhạy thang đo: tỉ số thô/z-score [__] so với [__] của GD. | Bước cố định: chạm trần [__/__] lượt, độ hụt cuối trung vị [__]; chậm nhất ở z-score ([__] vòng so với [__] của L-BFGS). |
| L-BFGS | Ít vòng nhất ở z-score: [__] vòng (tuyến tính). | Mỗi vòng đắt hơn GD [__]× (thời gian), thêm bộ nhớ [__] KB; kém hơn khi thô ([__] vòng). |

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

<!-- Phụ trách: Thiên. Thay số khi có results/. -->

### 7.1. Phương pháp

Mỗi cấu hình chạy k = 5 hạt giống. Với hạt giống i, T_i là số vòng ở trạng thái thô và M_i là số vòng ở z-score trên **cùng một bộ dữ liệu**, nên hai số ghép cặp theo hạt giống. Đặt d_i = ln(T_i/M_i). Khoảng tin cậy mức 1 − α cho log tỉ số là

d̄ ± t_{1−α/2, k−1} · s / √k,

rồi lấy mũ hai đầu để được khoảng cho tỉ số (hàm `khoang_tin_cay_log_ti_so`). Kiểm tra tay trong `tests/test_khoang_tin_cay.py`: với d = [1, 2, 3], d̄ = 2, s = 1, nửa độ rộng = 4,302653/√3 = 2,484138.

- **Vì sao dùng log.** Tỉ số có tính nhân; lấy log làm quy mô đối xứng và gần chuẩn hơn, và khoảng sau khi lấy mũ luôn dương.
- **Vì sao ghép cặp.** Cùng hạt giống thì cùng dữ liệu và khởi tạo, nên phần dao động chung bị khử, chỉ còn dao động của tỉ số.
- **Vì sao dùng t thay vì z.** Với k = 5, t_{0,975;4} = 2,776, nửa độ rộng là 1,24·s; nếu dùng z = 1,96 thì chỉ 0,88·s, hẹp hơn khoảng 41% và phủ thiếu.
- Cặp có giá trị không hữu hạn hoặc ≤ 0 ở tử hoặc mẫu bị bỏ; còn dưới 2 cặp thì trả NaN.
- Khoảng tin cậy chỉ tính trên các cặp mà **cả hai** trạng thái hội tụ; số cặp dùng được ghi ở `so_cap_dung`, số cặp bị loại ở `so_cap_cham_tran`.
- Cùng cách tính được áp cho thời gian (`ti_so_thoi_gian*`), nhưng thời gian còn chịu nhiễu của máy mà hạt giống không bao phủ.

### 7.2. Giả định

1. Các d_i độc lập giữa các hạt giống và xấp xỉ phân phối chuẩn.
2. s ước lượng từ chỉ 5 số nên bản thân nó rất bất định (4 bậc tự do).
3. Số vòng nguyên và nhỏ (ví dụ 5–7 vòng ở z-score) làm d_i rời rạc: chênh 1 vòng đã đổi tỉ số hàng chục phần trăm.
4. Hạt giống chỉ bao phủ dao động của dữ liệu và khởi tạo, **không** bao phủ các nguồn khác (sai số của f*, nhiễu đo thời gian).

### 7.3. Kiểm tra độ phủ

Để biết khoảng 95% có thật sự phủ 95%, nhóm lặp lại phép dựng khoảng 40 lần (`so_lan_mo_phong`). Mỗi lần dùng 5 hạt giống mới và tính khoảng tin cậy cho log tỉ số thô/z-score. Đối chứng là trung bình log tỉ số trên 60 hạt giống riêng, tách biệt hoàn toàn với các hạt giống của 40 lần dựng lại. Kiểm tra chạy trên **GD, hồi quy tuyến tính, họ thang đo ở r = 10**, nơi GD ở dữ liệu thô không chạm trần (ở r ≥ 100 thì chạm trần, mục 1.3), nên mọi giá trị đều là số vòng thật. Độ phủ thực nghiệm: [__/40] (dự đoán D7.3: khoảng 0,90).

Có ba điều cần nhớ khi đọc con số này. (1) Đối chứng chỉ là ước lượng từ 60 hạt giống chứ không phải giá trị thật của tổng thể; sai số này làm độ phủ giảm nhẹ, ước lượng thô còn khoảng 0,94 thay vì 0,95. (2) Với 40 lần dựng lại, sai số lấy mẫu của độ phủ là √(0,95·0,05/40) ≈ 0,034, nên chênh dưới cỡ 0,07 chưa đủ để kết luận khoảng bị sai. (3) Kiểm tra chỉ áp dụng cho GD ở r = 10; nó **không** kiểm tra khoảng của Adam hay của các cấu hình có chạm trần.

### 7.4. Khi nào khoảng tin cậy không còn đáng tin

**Lượt chạm trần (dữ liệu bị kiểm duyệt).** Số vòng ghi nhận khi chạm trần là mức trần, không phải số vòng thật (mục 1.3). Nhóm xử lý như sau: các cặp có lượt chạm trần bị loại khỏi khoảng tin cậy và được đếm riêng ở `so_cap_cham_tran`. Nếu trạng thái thô chạm trần còn z-score hội tụ, tỉ số của cặp đó chỉ là **cận dưới** (tỉ số thật ≥ trần/z-score). Cột `ti_so_vong_can_duoi` là trung bình nhân của các tỉ số như vậy; khi `la_can_duoi = True`, bảng báo "≥ X lần" thay cho khoảng. Nếu chính trạng thái mẫu chạm trần thì cặp không cho thông tin nào và bị bỏ hẳn. Nhóm không dùng Kaplan–Meier hay Tobit.

Cách này có một điểm yếu cần nói rõ: khi chỉ một phần số hạt giống chạm trần, khoảng tin cậy tính trên phần còn lại chỉ gồm các hạt giống mà thuật toán hội tụ nhanh, nên bị **lệch xuống** chứ không chỉ hẹp (chọn mẫu theo biến phụ thuộc). Vì vậy khoảng ở những cấu hình có `so_cap_cham_tran > 0` chỉ mang tính tham khảo; ở [__/__] cấu hình có `so_cap_dung < 2` khoảng không tính được.

**Khoảng rộng 0 không có nghĩa là chắc chắn.** Nếu mọi hạt giống cho cùng một tỉ số (GD, Nesterov, L-BFGS gần tất định), s = 0 và khoảng thu về một điểm. Đó là do thuật toán ít nhạy với hạt giống, không phản ánh độ bất định thật, vì hạt giống không bao phủ sai số của f* hay nhiễu đo thời gian.

**k nhỏ.** Với k = 5, t_{0,975;4} = 2,776; nếu chỉ còn 3 cặp dùng được thì hệ số t là 4,30, và với 2 cặp là 12,71, nên khoảng rộng đến mức ít cho biết gì.

**Phạm vi của kiểm tra độ phủ.** Mục 7.3 chỉ kiểm tra GD, hồi quy tuyến tính, họ thang đo ở r = 10. Adam không được kiểm tra vì cần bước học đã chọn riêng cho từng trạng thái, và độ phủ ở các cấu hình khác hay ở lượt có chạm trần chưa được kiểm chứng.

**So sánh nhiều khoảng cùng lúc.** Bảng có [__] khoảng; ở mức 95%, kỳ vọng khoảng [__] khoảng không phủ giá trị thật dù mọi giả định đúng.

### 7.5. Kết quả

[Bảng: cấu hình × thuật toán → tỉ số, khoảng 95%, `so_cap_dung`, `so_cap_cham_tran`; lấy từ bảng khoảng tin cậy trong results/.] Cách đọc: khi `la_can_duoi = False` báo `ti_so_vong` kèm [`ti_so_vong_duoi`, `ti_so_vong_tren`]; khi `la_can_duoi = True` báo "≥ `ti_so_vong_can_duoi`" và ghi `so_cap_cham_tran`; khi `so_cap_dung < 2` khoảng là NaN. Thuật toán có khoảng rộng nhất là [__] (dự đoán D7.2: Adam). Kết luận "z-score giúp ít hoặc nhiều" chỉ được nêu khi khoảng không chứa 1.

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

<!-- KẾT QUẢ CHÍNH: results/h3_ket_qua_chinh_ti_so.png (đánh dấu rõ trong mục được chọn). -->
