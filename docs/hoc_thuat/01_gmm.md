# Gaussian Mixture Model (GMM): tìm hiểu từ căn bản

> **Tóm tắt.** GMM là thuật toán **phân cụm không giám sát**: không cần nhãn, nó giả sử dữ liệu được trộn từ vài "đám" có dạng hình chuông
> (phân phối Gaussian), rồi dùng thuật toán **EM** để tìm vị trí, hình dạng và tỉ lệ của từng đám. Khác K-Means, GMM cho biết **xác suất**
> mỗi điểm thuộc mỗi cụm và cho phép cụm có **hình elip**. Trên bộ Breast Cancer Wisconsin, GMM không dùng nhãn mà vẫn tách đúng 93% khối u lành / ác.
>
> Code và toàn bộ số liệu: notebook [`01_gmm`](../../01_gmm/01_gmm.ipynb). So sánh với hai thuật toán còn lại: notebook [`04_so_sanh`](../../04_so_sanh/04_so_sanh.ipynb).

---

## 1. Bài toán: chia nhóm khi không có đáp án

**Học có giám sát** giống học có đáp án: mỗi khối u trong tập huấn luyện đã được bác sĩ ghi "lành" hay "ác", mô hình học cách đoán theo đáp án đó
(Naive Bayes, AdaBoost). **Học không giám sát** thì không có đáp án: chỉ có các số đo, và máy phải tự tìm ra cấu trúc trong dữ liệu.

**Phân cụm** (*clustering*) là bài toán không giám sát phổ biến nhất: chia dữ liệu thành các nhóm sao cho các điểm trong cùng nhóm giống nhau,
khác nhóm thì khác nhau. Câu hỏi của project cho phần này:

> Nếu giấu cột nhãn đi, máy có tự chia 569 khối u thành 2 nhóm **trùng với lành / ác** không?

Lớp đã học **K-Means** (tuần 6–7): chọn $K$ tâm, gán mỗi điểm vào tâm gần nhất, tính lại tâm, lặp lại. GMM mở rộng K-Means theo hai hướng:
1. **Gán mềm:** thay vì "điểm này thuộc cụm 1", GMM nói "điểm này thuộc cụm 1 với xác suất 0,7".
2. **Cụm hình elip:** K-Means ngầm coi mọi cụm là hình cầu cùng cỡ; GMM cho mỗi cụm một hình dạng, độ nghiêng và kích thước riêng.

## 2. Kiến thức nền

### 2.1. Phân phối Gaussian một chiều

Phân phối Gaussian (phân phối chuẩn) là "đường cong hình chuông", được xác định bởi hai số: **trung bình** $\mu$ (vị trí đỉnh) và **độ lệch chuẩn** $\sigma$ (độ rộng):

$$\mathcal{N}(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

Khoảng 68% giá trị nằm trong $\mu \pm \sigma$, 95% trong $\mu \pm 2\sigma$, 99,7% trong $\mu \pm 3\sigma$.
Ví dụ trong tập train: `mean_radius` của khối u lành tính xấp xỉ $\mathcal{N}(12{,}1;\ 1{,}76^2)$, của khối u ác tính xấp xỉ $\mathcal{N}(17{,}4;\ 3{,}16^2)$:
khối u ác tính vừa to hơn vừa đa dạng hơn.

Lưu ý: $\mathcal{N}(x)$ là **mật độ**, không phải xác suất, nên có thể lớn hơn 1 (khi $\sigma$ rất nhỏ). Xác suất là diện tích dưới đường cong.

### 2.2. Likelihood và ước lượng hợp lý cực đại

Cho dữ liệu $x_1, \dots, x_N$ và một mô hình có tham số $\theta$ (ví dụ $\theta = (\mu, \sigma)$). **Likelihood** đo mức "hợp lý" của $\theta$ với dữ liệu:
tích các mật độ $\prod_i p(x_i \mid \theta)$. Vì tích của nhiều số nhỏ dễ tràn về 0, người ta dùng **log-likelihood**:

$$\ell(\theta) = \sum_{i=1}^{N} \log p(x_i \mid \theta)$$

**Ước lượng hợp lý cực đại** (*maximum likelihood estimation*, MLE) chọn $\theta$ làm $\ell(\theta)$ lớn nhất. Với một Gaussian, đáp án rất quen:
$\hat\mu$ là trung bình mẫu, $\hat\sigma^2$ là phương sai mẫu (chia cho $N$). GMM cũng tìm tham số theo nguyên tắc này, chỉ là khó hơn (mục 4).

### 2.3. Gaussian nhiều chiều và ma trận hiệp phương sai

Mỗi khối u có $d = 30$ số đo, tức là một điểm $x \in \mathbb{R}^{30}$. Gaussian nhiều chiều:

$$\mathcal{N}(x \mid \mu, \Sigma) = \frac{1}{(2\pi)^{d/2}\,|\Sigma|^{1/2}}\exp\left(-\frac{1}{2}(x-\mu)^\top \Sigma^{-1}(x-\mu)\right)$$

- $\mu$ là **tâm** (vector 30 số).
- $\Sigma$ là **ma trận hiệp phương sai** $30 \times 30$: đường chéo là phương sai của từng đặc trưng; phần tử $\Sigma_{jl}$ ngoài đường chéo cho biết
  đặc trưng $j$ và $l$ có "cùng tăng, cùng giảm" không. $\Sigma$ quyết định **hình dạng** đám điểm.
- Các điểm có cùng mật độ nằm trên một **elip**. Nếu các đặc trưng không tương quan ($\Sigma$ đường chéo) thì elip nằm dọc theo các trục;
  nếu có tương quan thì elip **xoay nghiêng**. Ví dụ `mean_radius` và `mean_perimeter` tương quan 0,998 (chu vi ≈ $2\pi r$), nên đám điểm của hai cột này
  là một elip rất dẹt nằm chéo.
- $(x-\mu)^\top \Sigma^{-1}(x-\mu)$ là bình phương **khoảng cách Mahalanobis**: khoảng cách "có tính đến hình elip". K-Means dùng khoảng cách Euclid,
  tương ứng $\Sigma = \sigma^2 I$ (hình cầu).

### 2.4. Định lý Bayes (đủ dùng cho GMM)

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

GMM dùng định lý này để tính "điểm $x$ thuộc cụm $k$ với xác suất bao nhiêu" (mục 3). Bài về Gaussian Naive Bayes giải thích kỹ hơn.

## 3. Mô hình hỗn hợp Gaussian

Một Gaussian chỉ mô tả được **một** đám điểm. GMM giả sử mỗi điểm dữ liệu được sinh ra theo hai bước:

1. Tung một "xúc xắc" có $K$ mặt để chọn nhóm $k$, mặt $k$ ra với xác suất $\pi_k$ (**trọng số** của nhóm, $\pi_k \ge 0$, $\sum_k \pi_k = 1$).
2. Sinh điểm $x$ từ Gaussian của nhóm đó, $\mathcal{N}(\mu_k, \Sigma_k)$.

Ta chỉ thấy $x$, không thấy mặt xúc xắc $z$ đã ra (**biến ẩn**). Mật độ của một điểm là tổng có trọng số của $K$ Gaussian:

$$p(x) = \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x \mid \mu_k, \Sigma_k)$$

Tham số cần học: $\theta = \{\pi_k, \mu_k, \Sigma_k\}_{k=1}^{K}$.

![Hỗn hợp 2 Gaussian](hinh/gmm_01_hon_hop.png)

*Hình 1. Trái: hai Gaussian có trọng số (đường đứt) cộng lại thành một phân phối hai đỉnh (đường liền). Phải: GMM 2 cụm học trên riêng cột
`worst_concave_points` của 455 khối u, **không dùng nhãn**, tìm ra hai cụm π = 0,62 / 0,38 với tâm 0,071 / 0,185. Các con số này gần như trùng với
tỉ lệ và trung bình thật của hai lớp lành / ác (0,626 / 0,374 và 0,073 / 0,183) mà Gaussian Naive Bayes tính được khi có nhãn.*

**Xác suất thuộc cụm.** Khi đã biết $\theta$, theo định lý Bayes, xác suất điểm $x_i$ do nhóm $k$ sinh ra là

$$\gamma_{ik} = P(z_i = k \mid x_i) = \frac{\pi_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}$$

$\gamma_{ik}$ (tiếng Anh: *responsibility*) nằm trong $[0, 1]$ và $\sum_k \gamma_{ik} = 1$. Đây là **gán mềm**. Muốn gán cứng thì chọn cụm có $\gamma_{ik}$ lớn nhất.
Trong scikit-learn: `predict_proba` trả về $\gamma$, `predict` trả về cụm có $\gamma$ lớn nhất.

## 4. Thuật toán EM

### 4.1. Vì sao cần một thuật toán riêng?

Ta muốn tìm $\theta$ làm cực đại log-likelihood

$$\ell(\theta) = \sum_{i=1}^{N} \log \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$$

Vì có **log của một tổng**, đạo hàm rồi cho bằng 0 không ra công thức nghiệm. Nhưng để ý một chuyện "con gà – quả trứng":
- **Nếu biết** mỗi điểm thuộc nhóm nào, tính tham số rất dễ: $\pi_k$ là tỉ lệ, $\mu_k$ là trung bình, $\Sigma_k$ là hiệp phương sai của từng nhóm
  (đây chính là cách Gaussian Naive Bayes làm, vì nó có nhãn).
- **Nếu biết** tham số, tính được mỗi điểm thuộc nhóm nào (công thức $\gamma$).

**EM** (*Expectation – Maximization*, Dempster, Laird và Rubin, 1977) làm luân phiên hai việc này.

### 4.2. Các bước

1. **Khởi tạo** $\pi_k, \mu_k, \Sigma_k$ (scikit-learn mặc định lấy kết quả K-Means làm điểm xuất phát).
2. **Bước E** (*Expectation*): với tham số hiện tại, tính $\gamma_{ik}$ cho mọi điểm, mọi cụm.
3. **Bước M** (*Maximization*): cập nhật tham số bằng trung bình **có trọng số** $\gamma$:

$$N_k = \sum_{i} \gamma_{ik}, \qquad \pi_k = \frac{N_k}{N}, \qquad \mu_k = \frac{1}{N_k}\sum_{i} \gamma_{ik}\, x_i, \qquad \Sigma_k = \frac{1}{N_k}\sum_{i} \gamma_{ik}\,(x_i - \mu_k)(x_i - \mu_k)^\top$$

   $N_k$ là "số điểm hiệu dụng" của cụm $k$: mỗi điểm góp vào cụm một phần đúng bằng xác suất nó thuộc cụm đó.
   So với công thức trung bình thông thường, chỉ khác là mỗi điểm được nhân với $\gamma_{ik}$.

4. **Lặp** bước E và M đến khi log-likelihood gần như không tăng nữa.

### 4.3. Ví dụ tính tay

Dữ liệu 10 điểm một chiều: 1; 2; 2,5; 3; 4; 5,5; 7; 8; 8,5; 9 (hai nhóm quanh 2–3 và 7–9, điểm 5,5 nằm giữa).
Khởi tạo cố ý lệch: $\mu = (3;\ 6)$, $\sigma = (2;\ 2)$, $\pi = (0{,}5;\ 0{,}5)$.

**Bước E, điểm $x = 5{,}5$:**
$\mathcal{N}(5{,}5 \mid 3, 2^2) = 0{,}0913$ và $\mathcal{N}(5{,}5 \mid 6, 2^2) = 0{,}1933$, nên

$$\gamma_{\text{cụm 1}} = \frac{0{,}5 \times 0{,}0913}{0{,}5 \times 0{,}0913 + 0{,}5 \times 0{,}1933} = 0{,}321$$

Điểm 5,5 góp 0,32 "phần" vào cụm 1 và 0,68 "phần" vào cụm 2. Tương tự cho các điểm khác:

| $x$ | 1 | 2 | 2,5 | 3 | 4 | 5,5 | 7 | 8 | 8,5 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| $\gamma$ cụm 1 | 0,932 | 0,867 | 0,818 | 0,755 | 0,593 | 0,321 | 0,133 | 0,068 | 0,047 | 0,033 |

**Bước M:** $N_1 = 4{,}566$, $N_2 = 5{,}434$, nên $\pi = (0{,}457;\ 0{,}543)$. $\mu_1 = \sum_i \gamma_{i1} x_i / N_1 = 13{,}282 / 4{,}566 = 2{,}909$.
Tâm cụm 2 dịch từ 6 sang 6,85, vì các điểm 7–9 thuộc cụm 2 với xác suất cao và "kéo" tâm về phía chúng.

| Vòng | $\mu_1$ | $\mu_2$ | $\sigma_1$ | $\sigma_2$ | $\pi_1$ | log-likelihood |
|---|---|---|---|---|---|---|
| 0 (khởi tạo) | 3,000 | 6,000 | 2,000 | 2,000 | 0,500 | −24,496 |
| 1 | 2,909 | 6,850 | 1,739 | 2,162 | 0,457 | −23,600 |
| 2 | 2,683 | 7,109 | 1,374 | 1,944 | 0,465 | −22,921 |
| 3 | 2,535 | 7,327 | 1,136 | 1,652 | 0,475 | −22,372 |
| 40 (hội tụ) | 2,558 | 7,626 | 1,080 | 1,243 | 0,508 | −22,090 |

`GaussianMixture` của scikit-learn với cùng điểm khởi tạo cho đúng các giá trị cuối cùng này.

![EM qua các vòng](hinh/gmm_02_em_tinh_tay.png)

*Hình 2. Khởi tạo, sau 1 vòng và khi hội tụ. Màu điểm là xác suất thuộc cụm 1 (xanh) hay cụm 2 (đỏ).*

### 4.4. Hai tính chất quan trọng

- **Log-likelihood không bao giờ giảm** sau mỗi vòng (bảng trên: −24,496 → −23,600 → −22,921 → …), nên EM luôn hội tụ.
- Nhưng EM chỉ hội tụ về một **cực đại địa phương**: xuất phát khác nhau có thể dừng ở nghiệm khác nhau. Vì vậy thường chạy EM nhiều lần
  với các điểm khởi tạo khác nhau và giữ lần có log-likelihood cao nhất (tham số `n_init`).

## 5. Hình dạng cụm: bốn kiểu ma trận hiệp phương sai

Mỗi $\Sigma_k$ đầy đủ ở 30 chiều có $30 \times 31 / 2 = 465$ tham số. scikit-learn cho phép ràng buộc $\Sigma_k$ (tham số `covariance_type`) để giảm số tham số:

| Kiểu | $\Sigma_k$ | Hình dạng cụm | Tổng tham số ($K = 2$, $d = 30$) |
|---|---|---|---|
| `spherical` | $\sigma_k^2 I$ | hình cầu, mỗi cụm một cỡ | 63 |
| `diag` | ma trận đường chéo | elip nằm dọc theo trục, không xoay | 121 |
| `tied` | một $\Sigma$ chung cho mọi cụm | elip xoay tự do, mọi cụm cùng hình dạng | 526 |
| `full` | mỗi cụm một $\Sigma_k$ riêng | elip xoay tự do, mỗi cụm một hình dạng | 991 |

Kiểu càng linh hoạt thì khớp dữ liệu càng sát, nhưng càng nhiều tham số và càng cần nhiều dữ liệu.

![Bốn kiểu covariance](hinh/gmm_03_kieu_covariance.png)

*Hình 3. Bốn kiểu covariance và K-Means trên dữ liệu thật, chiếu xuống 2 đặc trưng. Elip là hình dạng mỗi cụm (2 độ lệch chuẩn).
`diag` chỉ có elip thẳng; `tied` và `full` cho elip nghiêng theo tương quan giữa kích thước và độ lõm; `full` cho cụm ác tính rộng, cụm lành tính gọn.*

## 6. GMM và K-Means

| | K-Means | GMM |
|---|---|---|
| Gán cụm | cứng: mỗi điểm thuộc đúng 1 cụm | mềm: xác suất thuộc từng cụm |
| Hình dạng cụm | hình cầu, cỡ gần như nhau | elip, mỗi cụm một hình dạng, cỡ, trọng số |
| Mục tiêu | tổng bình phương khoảng cách tới tâm | log-likelihood |
| Vòng lặp | gán vào tâm gần nhất ↔ tính lại tâm | bước E ↔ bước M |
| Kết quả | các tâm cụm | một mô hình xác suất đầy đủ của dữ liệu (tính được mật độ, sinh được dữ liệu mới) |
| Chọn số cụm | elbow, silhouette | BIC |

**K-Means là trường hợp đặc biệt của GMM:** cho mọi $\Sigma_k = \sigma^2 I$, các $\pi_k$ bằng nhau rồi cho $\sigma \to 0$, thì $\gamma_{ik}$ chỉ còn 0 hoặc 1
(điểm thuộc hẳn về tâm gần nhất). Khi đó bước E thành "gán vào tâm gần nhất", bước M thành "tính lại tâm".
Hai thuật toán có chung nhược điểm: phải chọn trước số cụm và phụ thuộc điểm khởi tạo.

## 7. Chọn số cụm bằng BIC

Thêm cụm (hoặc dùng kiểu covariance linh hoạt hơn) thì log-likelihood **luôn** tăng, nên không thể chọn chỉ dựa vào log-likelihood.
**BIC** (*Bayesian Information Criterion*, Schwarz, 1978) cộng thêm khoản phạt theo số tham số $p$:

$$\text{BIC} = -2\,\ell(\hat\theta) + p \ln N$$

**BIC càng nhỏ càng tốt.** BIC không dùng nhãn, nên dùng được trong bài toán không giám sát thật sự.
Ví dụ với kiểu `full` trên 455 mẫu: từ 1 lên 2 cụm, $-2\ell$ giảm 7 063 trong khi phạt chỉ tăng 3 035 (đáng thêm); từ 2 lên 3 cụm, $-2\ell$ chỉ giảm 2 517
mà phạt tăng 3 036 (không đáng). BIC chọn `full`, 2 cụm.

![BIC](hinh/gmm_04_bic.png)

*Hình 4. BIC theo số cụm. `full` thấp hơn hẳn ba kiểu còn lại; `spherical`, `diag`, `tied` cứ giảm mãi vì phải ghép nhiều cụm thẳng / tròn để xấp xỉ
một elip nghiêng.*

**Lưu ý:** BIC dựa trên log-likelihood mà EM tìm được, nên cũng phụ thuộc khởi tạo. Khi chạy EM kỹ hơn (20 lần khởi tạo ngẫu nhiên), BIC của 3 và 4 cụm
xuống thấp hơn 2 cụm (4 772 và 4 591 so với 4 804). Kết luận "`full` tốt nhất" là chắc chắn; kết luận "đúng 2 cụm" thì không.

## 8. Đánh giá phân cụm khi có nhãn

GMM chỉ trả về **số thứ tự cụm** (0, 1), mà số thứ tự là tùy ý. Project có nhãn thật nên dùng nhãn **sau khi huấn luyện** để đánh giá:
- **ARI** (*Adjusted Rand Index*, Hubert và Arabie, 1985): xét mọi cặp mẫu, xem hai cách chia (theo cụm và theo nhãn) có cùng ý kiến "cùng nhóm / khác nhóm" không,
  hiệu chỉnh sao cho chia ngẫu nhiên được khoảng 0. ARI = 1 là trùng hoàn toàn. Không phụ thuộc số thứ tự cụm.
- **Đổi cụm thành nhãn:** mỗi cụm nhận nhãn xuất hiện nhiều nhất trong cụm đó trên tập train, rồi áp dụng cho tập test.
  Nhờ vậy tính được accuracy, recall, số ca bỏ sót để so với Naive Bayes và AdaBoost. Nhãn chỉ dùng cho đúng một việc là đặt tên cho 2 cụm.

## 9. Áp dụng vào bộ Breast Cancer Wisconsin

**Thiết lập:** 455 khối u train, 30 đặc trưng đã chuẩn hóa; GMM `full`, 2 cụm, `n_init = 10`. Tập test 114 khối u (42 ác tính) chỉ dùng một lần ở cuối.

**Kết quả chính:**
- Hai cụm có trọng số 0,62 / 0,38, rất gần tỉ lệ lành / ác thật (62,6% / 37,4%), dù mô hình không thấy nhãn. Cụm nhỏ có kích thước và độ lõm
  cao hơn cụm lớn khoảng 1,5–1,7 độ lệch chuẩn: GMM tự tìm ra nhóm "khối u to, đường viền lõm nhiều".
- Cụm càng linh hoạt càng khớp nhãn: ARI `spherical` 0,573 → `diag` 0,671 → `tied` 0,698 → `full` **0,760**; K-Means 0,654.

| | Tập test | Cross-validation 5 fold (train) |
|---|---|---|
| Accuracy | 93,0% | 93,2% ± 2,0% |
| Recall ác tính | 92,9% | 93,5% |
| Ác tính bị bỏ sót | 3 / 42 | 11 / 170 |
| Lành tính bị báo nhầm | 5 / 72 | 20 / 285 |

Không dùng nhãn mà đạt accuracy ngang Gaussian Naive Bayes (93,9% trên test) và bỏ sót ít hơn (3 so với 4).
Lý do: lành / ác trùng với cấu trúc nổi bật nhất của dữ liệu (khối u to và lõm nhiều so với khối u nhỏ và trơn).

**Bốn phát hiện đáng nhớ:**

1. **Xác suất ở 30 chiều quá tự tin.** Không mẫu nào có xác suất thuộc cụm dưới 0,9; cả 29 mẫu train bị xếp sai cũng có xác suất trên 0,9
   (26 mẫu trên 0,999).
   Mật độ 30 chiều là tích của rất nhiều thừa số, chênh lệch nhỏ ở mỗi chiều nhân lên thành tỉ lệ rất lớn. Chỉ khi giảm còn 2 đặc trưng thì gán mềm
   mới hiện rõ: 41 mẫu "lưỡng lự" (20 ác, 21 lành), đúng là các ca nằm chỗ hai elip giao nhau.

   ![Cụm mềm 2 chiều](hinh/gmm_05_cum_mem_2d.png)

2. **Chuẩn hóa ảnh hưởng qua bước khởi tạo.** Về lý thuyết `full` và `diag` không phụ thuộc thang đo (đổi đơn vị một cột chỉ làm $\mu$, $\Sigma$ đổi theo).
   Nhưng K-Means (bước khởi tạo) thì có: trên dữ liệu gốc, hai cột diện tích chiếm 99,2% tổng phương sai, K-Means gần như chỉ chia theo diện tích.
   Vì vậy GMM `full` trên dữ liệu gốc cho ARI khác (0,815), dù nghiệm đó có log-likelihood **thấp hơn** nghiệm trên dữ liệu chuẩn hóa.
3. **Cụm không phải lớp.** 30 lần khởi tạo ngẫu nhiên cho 30 nghiệm khác nhau (ARI từ −0,03 đến 0,815). Nghiệm có log-likelihood cao nhất lại chỉ có ARI 0,614.
   GMM tối ưu **độ khớp với dữ liệu**, không tối ưu **độ khớp với nhãn**; hai thứ đó trùng nhau ở bộ dữ liệu này chỉ một phần.

   ![Cực đại địa phương](hinh/gmm_06_cuc_dai_dia_phuong.png)

4. **BIC chọn 2 cụm chỉ với khởi tạo mặc định** (mục 7).

## 10. Ưu điểm, hạn chế, khi nào dùng

**Ưu điểm**
- Không cần nhãn; cho xác suất thuộc cụm và mô hình mật độ đầy đủ (dùng được để phát hiện điểm bất thường: điểm có $p(x)$ rất thấp).
- Cụm hình elip, mỗi cụm một hình dạng và tỉ lệ: linh hoạt hơn K-Means nhiều.
- Có tiêu chí chọn mô hình có cơ sở xác suất (BIC).

**Hạn chế**
- Phải chọn số cụm; kết quả phụ thuộc khởi tạo (cực đại địa phương).
- Kiểu `full` có số tham số tăng theo $d^2$: dữ liệu ít mà nhiều chiều thì dễ suy biến, phải thêm `reg_covar`.
- Giả định mỗi cụm là Gaussian; dữ liệu lệch nhiều (22/30 đặc trưng ở đây lệch phải mạnh) thì chỉ đúng gần đúng.
- Xác suất ở nhiều chiều thường quá tự tin.
- Cụm tìm được chưa chắc là lớp ta quan tâm.

**Khi nào dùng:** khám phá dữ liệu chưa có nhãn, phân khúc khách hàng, mô hình hóa phân phối dữ liệu, phát hiện bất thường,
hoặc làm bước đầu trước khi gán nhãn thủ công.

## 11. Câu hỏi thường gặp

**GMM khác K-Means ở đâu?** Gán mềm thay vì gán cứng; cụm elip với hình dạng, cỡ, trọng số riêng thay vì hình cầu cùng cỡ. K-Means là trường hợp giới hạn của GMM (mục 6).

**GMM là học không giám sát, sao lại tính được accuracy?** Huấn luyện không dùng nhãn. Sau khi huấn luyện xong, nhãn của tập train chỉ dùng để đặt tên
"ác tính / lành tính" cho 2 cụm, rồi mới tính accuracy trên tập test (mục 8).

**Vì sao chọn kiểu `full`?** BIC (không cần nhãn) chọn `full` thấp hơn hẳn ba kiểu còn lại, và `full` cũng khớp nhãn tốt nhất (ARI 0,760). Dữ liệu có nhiều
đặc trưng tương quan mạnh và cụm ác tính trải rộng hơn cụm lành tính, nên cần elip xoay tự do, mỗi cụm một hình dạng.

**Có cần chuẩn hóa dữ liệu không?** Với K-Means và `spherical` thì bắt buộc (dựa trên khoảng cách Euclid). Với `full` và `diag`, về lý thuyết không cần,
nhưng chuẩn hóa vẫn nên làm vì bước khởi tạo dùng K-Means (mục 9, phát hiện 2).

**EM có luôn tìm được nghiệm tốt nhất không?** Không. EM chỉ chắc chắn log-likelihood không giảm và hội tụ về một cực đại địa phương. Phải chạy nhiều lần (`n_init`).

**Xác suất 1,0 có nghĩa là chắc chắn đúng không?** Không. Ở 30 chiều, GMM gán xác suất gần 1 cho cả những mẫu xếp sai (mục 9, phát hiện 1).

**Vì sao GMM không dùng nhãn mà bỏ sót ít ca ác tính hơn Naive Bayes?** Cụm "ác tính" của GMM rất rộng, ranh giới lấn sang phía lành tính nên ôm thêm các ca giáp ranh;
đổi lại GMM báo nhầm nhiều hơn (test 5 so với 3, cross-validation 20 so với 10).

**GMM liên quan gì đến Gaussian Naive Bayes?** Cả hai đều mô tả mỗi nhóm bằng Gaussian và dùng định lý Bayes để tính xác suất thuộc nhóm.
Naive Bayes biết nhãn nên chỉ cần **một bước M** (tính trung bình, phương sai từng lớp); GMM không biết nhãn nên phải lặp E–M. Hình 1 (phải) cho thấy
trên một đặc trưng, GMM không nhãn tìm ra gần đúng các tham số mà Naive Bayes tính được khi có nhãn.

## 12. Thuật ngữ

| Tiếng Việt | Tiếng Anh |
|---|---|
| Phân cụm | Clustering |
| Học không giám sát | Unsupervised learning |
| Mô hình hỗn hợp Gaussian | Gaussian mixture model |
| Ma trận hiệp phương sai | Covariance matrix |
| Biến ẩn | Latent variable |
| Xác suất thuộc cụm | Responsibility |
| Gán mềm / gán cứng | Soft / hard assignment |
| Ước lượng hợp lý cực đại | Maximum likelihood estimation (MLE) |
| Cực đại địa phương | Local maximum |
| Tiêu chí thông tin Bayes | Bayesian Information Criterion (BIC) |
| Chỉ số Rand hiệu chỉnh | Adjusted Rand Index (ARI) |

## Tài liệu tham khảo

- A. P. Dempster, N. M. Laird, D. B. Rubin. *Maximum likelihood from incomplete data via the EM algorithm.* Journal of the Royal Statistical Society, Series B, 39(1), 1–38, 1977.
- C. M. Bishop. *Pattern Recognition and Machine Learning*, Chương 9: Mixture Models and EM. Springer, 2006.
- G. Schwarz. *Estimating the dimension of a model.* The Annals of Statistics, 6(2), 461–464, 1978.
- L. Hubert, P. Arabie. *Comparing partitions.* Journal of Classification, 2(1), 193–218, 1985.
- scikit-learn User Guide: *Gaussian mixture models*, https://scikit-learn.org/stable/modules/mixture.html
