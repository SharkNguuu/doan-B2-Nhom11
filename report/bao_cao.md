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
