# Chuẩn hoá đặc trưng đổi điều gì — Báo cáo đồ án B2

<!-- Tối đa 12 trang. Mục 3 + 4 + 5 >= một nửa số trang. Mọi con số phải tìm được trong results/. -->

## 1. Bài toán, dữ liệu và sự thật đối chứng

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

| Nguồn | Cách đọc `nesterov_ba_nguon_sai_so.csv` trên cấu hình gốc |
|---|---|
| Nghiệm đối chứng | Chuẩn vô cùng của gradient trong từng hệ. Với tuyến tính, so thêm $\|\theta_{\rm lstsq}-\theta_{\rm trust}\|_2/\|\theta_{\rm lstsq}\|_2$ trên hệ gốc. |
| Tối ưu | $f(x_k)-f^*$ bằng `hut_cuoi` nhân với $f(x_0)-f^*$. Phân biệt lần đạt ngưỡng với lần chạm trần qua `hoi_tu`. |
| Làm tròn | $\epsilon_{64}\kappa$ ước lượng độ nhạy tương đối. Khi đại lượng này gần ngưỡng dừng, cần kiểm tra độ chính xác của nghiệm trước khi quy sai lệch cho thuật toán. |

**Đối chiếu D3.4.** Đếm mỗi cặp cấu hình và hạt một lần trong
`chi_tiet_luoi.csv`, mỗi mô hình có 55 nghiệm. Trên hệ gốc, chuẩn gradient
nằm trong khoảng $6{,}59\times10^{-16}$ đến $2{,}67\times10^{-12}$ với
tuyến tính và $5{,}33\times10^{-17}$ đến $1{,}97\times10^{-6}$ với logistic.
Có **23/55** nghiệm logistic vượt dự đoán $10^{-10}$. Giá trị lớn nhất
ứng với lệch tâm 10, hạt 0. Khi đổi về hệ gốc, gradient theo trọng số có
thêm thành phần bằng trung bình cột nhân với gradient theo hệ số chặn.
Vì vậy lệch tâm lớn có thể khuếch đại sai số đo được.

Riêng trên cấu hình gốc, sai khác tương đối lớn nhất giữa hai nghiệm tuyến
tính là $1{,}69\times10^{-15}$. Giá trị $\epsilon_{64}\kappa$ lớn nhất trên
hai mô hình là $3{,}23\times10^{-12}$, nhỏ hơn nhiều so với ngưỡng dừng
$10^{-6}$. Đây là chỉ báo độ nhạy, không phải cận chặt của độ hụt tối ưu.

Các số liệu GD và Nesterov ở mục 2, 3 và 6 lấy từ `results/kiem_tra_nesterov/`
khi chạy `python scripts/run_all.py --config config.yaml --chi-nesterov`.
Luồng đầy đủ ghi các bảng và hình cùng tên trực tiếp trong `results/`.

## 4. Độ phức tạp và chi phí

Sau khởi tạo, mỗi vòng Nesterov gọi `f_va_grad(y_k)` và thêm `f(x_{k+1})`
cho bộ dừng. GD dùng ngay giá trị hàm trong `f_va_grad(x_{k+1})`. Vì thế Nesterov
đánh giá trên dữ liệu hai lần mỗi vòng, GD một lần. Lần tính riêng giá trị hàm
không cần nhân chuyển vị để tính gradient nên chi phí mỗi vòng không nhất thiết
gấp đôi. Các cột `so_lan_grad`, `so_lan_f` và `thoi_gian_s` cho phép kiểm tra riêng.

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
