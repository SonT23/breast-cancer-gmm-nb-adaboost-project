# Gaussian Naive Bayes: tìm hiểu từ căn bản

> **Tóm tắt.** Gaussian Naive Bayes là bộ phân loại **có giám sát** dựa trên **định lý Bayes**: với mỗi khối u, nó tính xác suất "ác tính" và "lành tính"
> từ các số đo rồi chọn lớp có xác suất lớn hơn. Để tính được, nó đưa ra hai giả định mạnh: các đặc trưng **độc lập** với nhau khi đã biết lớp ("ngây thơ"),
> và mỗi đặc trưng có phân phối **Gaussian** trong từng lớp. Huấn luyện chỉ là tính trung bình và phương sai, mất khoảng 1 mili giây.
> Trên bộ Breast Cancer Wisconsin, dù cả hai giả định đều sai rõ ràng, mô hình vẫn đúng khoảng 94%.
>
> Code và toàn bộ số liệu: notebook [`02_gaussian_naive_bayes`](../../02_gaussian_naive_bayes/02_gaussian_naive_bayes.ipynb).
> So sánh với hai thuật toán còn lại: notebook [`04_so_sanh`](../../04_so_sanh/04_so_sanh.ipynb).

---

## 1. Bài toán: phân loại bằng xác suất

**Phân loại có giám sát:** có sẵn các khối u đã biết nhãn (lành / ác), học từ đó để đoán nhãn cho khối u mới. Có nhiều cách: KNN nhìn hàng xóm gần nhất,
cây quyết định đặt các câu hỏi "có / không". Naive Bayes đi theo hướng **xác suất**:

> Với số đo $x$ của một khối u, tính $P(\text{ác tính} \mid x)$ và $P(\text{lành tính} \mid x)$, rồi chọn lớp có xác suất lớn hơn.

Câu hỏi là tính hai xác suất đó bằng cách nào. Câu trả lời là định lý Bayes.

## 2. Kiến thức nền

### 2.1. Xác suất có điều kiện

$P(A \mid B)$ là xác suất xảy ra $A$ **khi đã biết** $B$ xảy ra: $P(A \mid B) = P(A \cap B) / P(B)$.
Ví dụ: $P(\text{ác tính} \mid \text{khối u rất to})$ cao hơn nhiều so với $P(\text{ác tính})$ nói chung.

### 2.2. Định lý Bayes

$$P(y \mid x) = \frac{P(x \mid y)\,P(y)}{P(x)}$$

Định lý cho phép "lật ngược" xác suất: từ $P(x \mid y)$ (dễ ước lượng: trong các khối u ác tính, số đo thường ra sao) tính được $P(y \mid x)$
(thứ ta cần: thấy số đo này thì khả năng ác tính là bao nhiêu).

**Ví dụ kinh điển: xét nghiệm y khoa.** Một bệnh có ở 1% dân số. Xét nghiệm phát hiện đúng 90% người bệnh, nhưng cũng báo dương tính nhầm 9% người khỏe.
Một người có kết quả dương tính thì xác suất thật sự mắc bệnh là bao nhiêu?

$$P(\text{bệnh} \mid +) = \frac{0{,}90 \times 0{,}01}{0{,}90 \times 0{,}01 + 0{,}09 \times 0{,}99} = \frac{0{,}009}{0{,}0981} \approx 9{,}2\%$$

Chỉ 9,2%, không phải 90%: vì bệnh rất hiếm, phần lớn ca dương tính là người khỏe bị báo nhầm. Bài học: **xác suất ban đầu (prior) quan trọng không kém bằng chứng.**

### 2.3. Bốn thành phần

| Thành phần | Ký hiệu | Ý nghĩa trong bài toán khối u |
|---|---|---|
| **Prior** | $P(y)$ | Tỉ lệ mỗi lớp **trước khi** nhìn số đo: tập train có 170/455 ≈ 37,4% ác tính, 62,6% lành tính |
| **Likelihood** | $P(x \mid y)$ | Nếu khối u thuộc lớp $y$, khả năng thấy đúng số đo $x$ là bao nhiêu |
| **Posterior** | $P(y \mid x)$ | Xác suất của lớp **sau khi** thấy số đo: thứ cần tính |
| **Evidence** | $P(x)$ | Giống nhau cho mọi lớp, chỉ để chuẩn hóa cho hai posterior cộng lại bằng 1 |

### 2.4. Phân phối Gaussian

$$\mathcal{N}(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

Đường cong hình chuông với đỉnh ở $\mu$, độ rộng $\sigma$. Đây là **mật độ**, không phải xác suất, nên có thể lớn hơn 1 khi $\sigma$ nhỏ
(ví dụ `mean_concave_points` có giá trị cỡ 0,05 nên mật độ lên tới vài chục). Bài GMM giải thích kỹ hơn.

## 3. Từ định lý Bayes đến bộ phân loại

**Quy tắc phân loại:** chọn lớp có posterior lớn nhất. Vì $P(x)$ giống nhau cho mọi lớp nên chỉ cần so sánh tử số:

$$\hat y = \arg\max_{y}\; P(y)\,P(x \mid y)$$

**Khó khăn:** $x$ có 30 số đo. Ước lượng trực tiếp $P(x \mid y)$ là ước lượng một phân phối 30 chiều cho mỗi lớp; nếu là Gaussian 30 chiều thì riêng
ma trận hiệp phương sai đã có 465 tham số mỗi lớp, trong khi tập train chỉ có 455 mẫu.

**Giả định "ngây thơ":** các đặc trưng **độc lập với nhau khi đã biết lớp**:

$$P(x \mid y) = P(x_1 \mid y)\,P(x_2 \mid y) \cdots P(x_{30} \mid y) = \prod_{j=1}^{30} P(x_j \mid y)$$

Nghĩa là: trong cùng một lớp, biết bán kính của khối u không cho thêm thông tin gì về độ lõm của nó. Bài toán 30 chiều tách thành 30 bài toán 1 chiều.

Giả định này **sai rõ ràng** trên dữ liệu này: bán kính và chu vi tương quan 0,998 (chu vi ≈ $2\pi r$), có 21 cặp đặc trưng tương quan trên 0,9.
Mục 6 giải thích vì sao mô hình vẫn hoạt động.

**Tính bằng log:** nhân 30 mật độ có thể tràn về 0 hoặc rất lớn, nên trong thực tế cộng log:

$$\log P(y \mid x) = \log P(y) + \sum_{j=1}^{30} \log P(x_j \mid y) + \text{hằng số}$$

Mỗi đặc trưng như một "lá phiếu" cộng thêm bằng chứng cho lớp này hay lớp kia.

## 4. Gaussian Naive Bayes

"Gaussian" nghĩa là mỗi $P(x_j \mid y)$ được giả định là phân phối chuẩn, với $\mu_{jy}$ và $\sigma^2_{jy}$ ước lượng từ các mẫu lớp $y$ trong tập train:

$$P(x_j \mid y) = \mathcal{N}(x_j \mid \mu_{jy}, \sigma^2_{jy})$$

**Huấn luyện** chỉ là tính trung bình và phương sai của từng đặc trưng trong từng lớp: $2 \text{ lớp} \times 30 \text{ đặc trưng} \times 2 = 120$ số, cộng prior.
Không có vòng lặp tối ưu nào. `GaussianNB` của scikit-learn cộng thêm vào mọi phương sai một lượng rất nhỏ (`var_smoothing` × phương sai lớn nhất)
để tránh chia cho 0.

![Định lý Bayes trên một đặc trưng](hinh/nb_01_bayes_mot_dac_trung.png)

*Hình 1. Định lý Bayes trên riêng đặc trưng `worst_concave_points`. Trên: prior × likelihood của mỗi lớp (đường cong Gaussian ước lượng từ tập train,
nền là histogram thật). Dưới: posterior $P(\text{ác tính} \mid x)$. Ranh giới nằm ở chỗ hai đường trên cắt nhau, khoảng 0,13. Nếu hai lớp có prior bằng nhau,
ranh giới sẽ ở khoảng 0,124 (thấp hơn điểm giữa hai trung bình 0,128 vì lớp lành tính có phương sai nhỏ hơn); prior nghiêng về lành tính (62,6%)
đẩy ranh giới lên phía lớp ác tính.*

**Ranh giới quyết định là đường cong.** Mỗi lớp có phương sai riêng, nên khi viết $\log P(\text{ác} \mid x) - \log P(\text{lành} \mid x)$ ra sẽ được
một biểu thức **bậc hai** theo từng $x_j$ (không có số hạng chéo $x_j x_l$ vì các đặc trưng độc lập). Nếu hai lớp có cùng phương sai thì các số hạng bậc hai
triệt tiêu và ranh giới thành đường thẳng.

![Ranh giới quyết định](hinh/nb_02_ranh_gioi.png)

*Hình 2. Gaussian NB trên 2 đặc trưng. Elip đứt nét là 2 độ lệch chuẩn của mỗi lớp: luôn nằm dọc theo trục vì giả định độc lập. Ranh giới (đường đen) cong,
bao quanh lớp lành tính có phương sai nhỏ hơn.*

**Có cần chuẩn hóa không?** Mỗi đặc trưng có $\mu$ và $\sigma$ riêng, nên đổi đơn vị một cột không đổi kết quả. Chỉ có `var_smoothing` (tỉ lệ với phương sai
lớn nhất) làm thang đo ảnh hưởng chút ít: cross-validation 94,1% trên dữ liệu gốc, 93,4% trên dữ liệu chuẩn hóa. Nhóm dùng dữ liệu gốc.

## 5. Ví dụ tính tay

Mẫu test số 11 (thật là ác tính), chỉ dùng 2 đặc trưng: `mean_radius` = 14,45 và `mean_concave_points` = 0,0598.

| | Ác tính | Lành tính |
|---|---|---|
| Prior $P(y)$ | 170/455 = 0,374 | 285/455 = 0,626 |
| `mean_radius`: $\mu$, $\sigma^2$ | 17,38; 9,961 | 12,09; 3,107 |
| $P(14{,}45 \mid y)$ | 0,0821 | 0,0924 |
| `mean_concave_points`: $\mu$, $\sigma^2$ | 0,0876; 0,001188 | 0,0249; 0,000237 |
| $P(0{,}0598 \mid y)$ | 8,359 | 1,989 |
| Prior × likelihood | 0,374 × 0,0821 × 8,359 = **0,2565** | 0,626 × 0,0924 × 1,989 = **0,1151** |
| Posterior | 0,2565 / 0,3716 = **0,690** | **0,310** |

- `mean_radius` gần như không phân biệt được (0,082 so với 0,092): 14,45 nằm giữa hai trung bình.
- `mean_concave_points` là bằng chứng quyết định: mật độ ở lớp ác tính gấp 4,2 lần lớp lành tính, đủ thắng prior đang nghiêng về lành tính.
- Kết luận: ác tính với xác suất 0,690, đúng. `GaussianNB().predict_proba` cho đúng 0,690289, khớp đến 6 chữ số.

![Ví dụ tính tay](hinh/nb_03_tinh_tay.png)

*Hình 3. Hai đường Gaussian của mỗi lớp và vị trí mẫu test số 11 (đường đứt).*

## 6. Vì sao "ngây thơ" mà vẫn phân loại tốt?

Bộ phân loại chỉ cần **lớp đúng có posterior lớn nhất**, không cần xác suất chính xác. Domingos và Pazzani (1997) chỉ ra Naive Bayes vẫn có thể cho
quyết định tối ưu ngay cả khi giả định độc lập sai nặng, miễn là sai lệch không làm đảo thứ tự giữa các lớp.

**Hệ quả thật của vi phạm độc lập: xác suất quá tự tin.** Bán kính, chu vi, diện tích (cả 3 cách tính) cùng mang thông tin "khối u to", nhưng Naive Bayes
nhân chúng vào như 9 bằng chứng riêng biệt: bằng chứng bị **đếm nhiều lần**, posterior bị đẩy về gần 0 hoặc 1. Trên tập test, 3 trong 4 ca ác tính bị bỏ sót
được mô hình gán $P(\text{ác tính}) \approx 0$: sai mà rất chắc chắn.

**Bỏ bớt đặc trưng tương quan có giúp không? Không.** Giữ lại 21/30 cột sao cho không cặp nào tương quan trên 0,9, accuracy cross-validation lại **giảm**
từ 94,1% xuống 91,4%, recall ác tính từ 90,0% xuống 86,5%. Lý do: các cột bị bỏ (`worst_perimeter`, `worst_radius`, `worst_area`, …) lại là những cột
tách lớp tốt nhất (dùng riêng một cột đạt khoảng 91,5%); tương quan cao không có nghĩa là trùng thông tin hoàn toàn (`worst_radius` là trung bình 3 giá trị lớn nhất trong ảnh,
khác `mean_radius` là giá trị trung bình). **Vi phạm độc lập làm hại xác suất nhiều hơn làm hại quyết định phân loại.**

![Tương quan trước và sau khi lọc](hinh/nb_05_tuong_quan.png)

*Hình 4. Ma trận tương quan của 30 đặc trưng (trái) và 21 đặc trưng còn lại sau khi lọc (phải).*

## 7. Kiểm tra giả định Gaussian

22/30 đặc trưng lệch phải mạnh (độ lệch > 1), nặng nhất là các cột `_error`. Biến đổi $\log(1 + x)$ sửa tốt các cột có giá trị lớn
(`area_error` 4,82 → 0,83) nhưng gần như không đổi các cột có giá trị nhỏ hơn 1 (vì khi $x \ll 1$ thì $\log(1+x) \approx x$).

Dù chỉ sửa được một phần, `log1p` tăng accuracy cross-validation từ 94,1% lên 95,2% và recall ác tính từ 90,0% lên 92,4%. Mức tăng này nằm trong
độ dao động giữa các fold (± 2,5%), và trên tập test cho đúng cùng dự đoán, nên mô hình cuối không dùng `log1p`.

![log1p](hinh/nb_04_log1p.png)

*Hình 5. Bốn đặc trưng lệch nhất: hàng trên dữ liệu gốc, hàng dưới sau `log1p`.*

## 8. Ngoại lai ảnh hưởng thế nào?

Naive Bayes ước lượng trung bình và phương sai, nên bị đuôi dài kéo lệch: độ lệch chuẩn của `area_error` ở lớp ác tính gấp 3,4 lần khi giữ các mẫu ngoại lai.
Bỏ ngoại lai (chỉ trên phần train của mỗi fold) giữ nguyên accuracy (93,9% so với 94,1%) nhưng tăng recall ác tính từ 90,0% lên 97,1%, đổi lại báo nhầm nhiều hơn
(recall lành tính từ 96,5% xuống 91,9%). Khác với AdaBoost gần như không bị ngoại lai ảnh hưởng. Nhóm vẫn giữ toàn bộ mẫu để 3 thuật toán so trên cùng dữ liệu.

## 9. Các biến thể của Naive Bayes

| Biến thể | Mỗi $P(x_j \mid y)$ là | Dùng cho |
|---|---|---|
| **Gaussian NB** | phân phối chuẩn | đặc trưng số thực (bài này) |
| Multinomial NB | phân phối đa thức (đếm) | văn bản: số lần mỗi từ xuất hiện (lọc thư rác kinh điển) |
| Bernoulli NB | phân phối Bernoulli (có / không) | đặc trưng nhị phân: từ có xuất hiện hay không |

Cả ba dùng chung định lý Bayes và giả định độc lập, chỉ khác dạng phân phối của từng đặc trưng.

## 10. Áp dụng vào bộ Breast Cancer Wisconsin

**Thiết lập:** 455 khối u train, 30 đặc trưng gốc, `GaussianNB()` mặc định (không có tham số nào phải chọn). Tập test 114 khối u (42 ác tính) chỉ dùng một lần.

| | Tập test | Cross-validation 5 fold (train) |
|---|---|---|
| Accuracy | 93,9% | 94,1% ± 2,5% |
| Recall ác tính | 90,5% | 90,0% |
| Precision ác tính | 92,7% | |
| Ác tính bị bỏ sót | 4 / 42 | 17 / 170 |
| Lành tính bị báo nhầm | 3 / 72 | 10 / 285 |
| AUC | 0,988 (cao nhất trong 3 thuật toán) | |

- Điểm test và điểm cross-validation gần nhau: mô hình có 122 tham số nên gần như không overfit.
- AUC cao nhất trong 3 thuật toán: Naive Bayes **xếp hạng** khối u theo mức nguy cơ rất tốt; accuracy thấp hơn AdaBoost chủ yếu do vị trí ngưỡng 0,5.
- So với GMM (không nhãn): accuracy ngang nhau, nhưng Naive Bayes bỏ sót nhiều hơn (test 4 so với 3, cross-validation 17 so với 11) và báo nhầm ít hơn.

## 11. Ưu điểm, hạn chế, khi nào dùng

**Ưu điểm**
- Cực kỳ đơn giản và nhanh: huấn luyện là tính trung bình, phương sai; khoảng 1 ms trên bộ dữ liệu này.
- Cần ít dữ liệu, ít tham số, khó overfit; gần như không có siêu tham số phải chỉnh.
- Dễ giải thích, tính tay được (mục 5).
- Xếp hạng tốt (AUC cao), là mô hình nền (*baseline*) rất mạnh.

**Hạn chế**
- Không học được tương tác giữa các đặc trưng (giả định độc lập).
- Xác suất đầu ra quá tự tin, không nên đọc như xác suất thật.
- Giả định Gaussian sai với dữ liệu lệch; nhạy với ngoại lai vì dùng trung bình và phương sai.

**Khi nào dùng:** cần một mô hình nhanh, đơn giản làm mốc so sánh; dữ liệu ít; văn bản (biến thể Multinomial); khi cần xếp hạng hơn là xác suất chính xác.

## 12. Câu hỏi thường gặp

**Vì sao gọi là "ngây thơ"?** Vì giả định các đặc trưng độc lập khi đã biết lớp, điều gần như không bao giờ đúng trong thực tế.

**Giả định sai như vậy sao vẫn đúng 94%?** Phân loại chỉ cần lớp đúng có posterior lớn nhất. Đếm trùng bằng chứng làm xác suất lệch về 0 hoặc 1,
nhưng thường đẩy cả hai lớp theo cùng hướng nên thứ tự ít bị đảo (mục 6).

**Sao không bỏ các cột tương quan để giả định "đúng" hơn?** Đã thử: accuracy giảm từ 94,1% xuống 91,4%, vì các cột bị bỏ là những cột tách lớp tốt nhất.

**Naive Bayes khác GMM thế nào?** Cùng mô tả mỗi nhóm bằng Gaussian và cùng dùng định lý Bayes. Naive Bayes **có nhãn** nên tính thẳng trung bình, phương sai từng lớp
(giống một bước M của EM); GMM **không có nhãn** nên phải lặp E–M. Naive Bayes tương đương một GMM kiểu `diag` mà mỗi cụm được gán sẵn theo nhãn.

**Vì sao Naive Bayes thua AdaBoost?** AdaBoost không giả định phân phối và ranh giới ghép từ nhiều ngưỡng nên linh hoạt hơn (cross-validation 98,0% so với 94,1%).
Nhưng không nên nói "vì vi phạm giả định độc lập": bỏ cột tương quan không làm Naive Bayes tốt lên (mục 6). Trên tập test, chênh lệch 2 thuật toán
chưa có ý nghĩa thống kê (kiểm định McNemar, p = 0,625).

**Có nên hạ ngưỡng để bỏ sót ít hơn không?** Với 3 trong 4 ca bỏ sót, mô hình gán $P(\text{ác tính}) \approx 0$, nên hạ ngưỡng vừa phải cũng không bắt được.
Ngưỡng nếu muốn đổi phải chọn bằng cross-validation, không chọn trên tập test.

## 13. Thuật ngữ

| Tiếng Việt | Tiếng Anh |
|---|---|
| Xác suất có điều kiện | Conditional probability |
| Xác suất tiên nghiệm / hậu nghiệm | Prior / posterior probability |
| Hàm hợp lý | Likelihood |
| Độc lập có điều kiện | Conditional independence |
| Ranh giới quyết định | Decision boundary |
| Mô hình nền | Baseline |
| Hiệu chỉnh xác suất | Probability calibration |

## Tài liệu tham khảo

- P. Domingos, M. Pazzani. *On the optimality of the simple Bayesian classifier under zero-one loss.* Machine Learning, 29(2–3), 103–130, 1997.
- H. Zhang. *The optimality of naive Bayes.* Proceedings of the 17th International FLAIRS Conference, 2004.
- I. Rish. *An empirical study of the naive Bayes classifier.* IJCAI 2001 Workshop on Empirical Methods in Artificial Intelligence, 2001.
- T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2nd ed., mục 6.6.3. Springer, 2009.
- scikit-learn User Guide: *Naive Bayes*, https://scikit-learn.org/stable/modules/naive_bayes.html
