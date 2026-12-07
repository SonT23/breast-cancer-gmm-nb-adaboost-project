# AdaBoost: tìm hiểu từ căn bản

> **Tóm tắt.** AdaBoost (*Adaptive Boosting*) là phương pháp **có giám sát** ghép nhiều mô hình rất yếu thành một mô hình mạnh. Mỗi mô hình yếu là một
> **stump**: cây quyết định chỉ hỏi đúng một câu "đặc trưng $j$ có $\le$ ngưỡng $v$ không?". Các stump được huấn luyện **nối tiếp**: khối u nào bị đoán sai
> thì được tăng trọng số, buộc stump sau phải chú ý vào nó. Cuối cùng tất cả bỏ phiếu, stump chính xác hơn có phiếu nặng hơn.
> Trên bộ Breast Cancer Wisconsin, một stump đúng khoảng 90%; ghép 100 stump được 98,0% khi cross-validation và 95,6% trên tập test.
>
> Code và toàn bộ số liệu: notebook [`03_adaboost`](../../03_adaboost/03_adaboost.ipynb) (Huỳnh Hoàn Phúc). Hình minh họa và kịch bản slide:
> [`03_adaboost/NOI_DUNG_SLIDE_ADABOOST.md`](03_adaboost/NOI_DUNG_SLIDE_ADABOOST.md). So sánh với hai thuật toán còn lại: notebook [`04_so_sanh`](../../04_so_sanh/04_so_sanh.ipynb).

---

## 1. Bài toán và ý tưởng

**Phân loại có giám sát:** học từ 455 khối u đã biết nhãn (lành / ác) để đoán nhãn khối u mới. Naive Bayes đi theo hướng xác suất: giả định dạng phân phối
của dữ liệu rồi dùng định lý Bayes. AdaBoost đi theo hướng khác hẳn: **không giả định gì về phân phối**, chỉ ghép rất nhiều quy tắc đơn giản.

**Ý tưởng giống cách ôn thi:** làm đề lần đầu, khoanh đỏ các câu sai; lần sau dành nhiều thời gian hơn cho đúng những câu đó. AdaBoost cũng vậy:
khối u bị đoán sai được "đặt quả cân" nặng hơn, quy tắc tiếp theo buộc phải chú ý vào chúng.

![Ý tưởng AdaBoost](03_adaboost/hinh/01_y_tuong.png)

*Hình 1. Khối u bị đoán sai (dấu ×) được gắn quả cân nặng hơn; mỗi câu hỏi sau sửa lỗi của câu hỏi trước.*

## 2. Kiến thức nền

### 2.1. Cây quyết định và stump

**Cây quyết định** phân loại bằng một chuỗi câu hỏi "có / không", mỗi câu so sánh một đặc trưng với một ngưỡng. **Stump** là cây chỉ có **đúng một câu hỏi**:

$$h(x) = \begin{cases} \text{lớp A} & \text{nếu } x_j \le v \\ \text{lớp B} & \text{nếu } x_j > v \end{cases}$$

Huấn luyện stump là thử **mọi đặc trưng** và **mọi ngưỡng**, chọn câu hỏi làm ít lỗi nhất. Trên 455 khối u train, stump tốt nhất hỏi
`worst_radius` ≤ 16,795?

| Trả lời | Số khối u | Trong đó | Stump đoán |
|---|---|---|---|
| Có (≤ 16,795) | 304 | 277 lành, **27 ác tính bị bỏ sót** | lành tính |
| Không (> 16,795) | 151 | 143 ác, 8 lành tính bị báo nhầm | ác tính |

Một câu hỏi đã đúng khoảng 90% (cross-validation 90,3%), nhưng bỏ sót 27/170 ca ung thư là quá nhiều. Đó là **mô hình yếu**:
tốt hơn đoán bừa nhưng không đủ để dùng một mình.

![Stump trên dữ liệu thật](03_adaboost/hinh/02a_stump_du_lieu_that.png)

*Hình 2. 455 khối u train xếp theo `worst_radius` và vạch chia của stump. Vùng chồng lấn quanh vạch chia là nơi một câu hỏi không đủ.*

**Không cần chuẩn hóa:** stump chỉ so sánh lớn / nhỏ, đổi đơn vị một cột (mm sang cm) không đổi thứ tự các khối u nên không đổi cách chia.

### 2.2. Ghép nhiều mô hình: bagging và boosting

Ghép nhiều mô hình (*ensemble*) có hai hướng chính:

| | Bagging (ví dụ Random Forest) | Boosting (ví dụ AdaBoost) |
|---|---|---|
| Cách huấn luyện | Nhiều cây **song song, độc lập**, mỗi cây trên một mẫu bootstrap | Nhiều cây **nối tiếp**, cây sau phụ thuộc lỗi của cây trước |
| Loại cây | Cây sâu (mỗi cây đã mạnh nhưng dao động) | Cây nông, thường là stump (mỗi cây yếu) |
| Bỏ phiếu | Đều nhau | Có trọng số theo độ chính xác |
| Chủ yếu giảm | Phương sai (*variance*) | Độ chệch (*bias*) |

Stump quá đơn giản nên có **độ chệch lớn**: một vạch thẳng không thể vẽ được ranh giới phức tạp. Boosting giảm độ chệch bằng cách cộng dồn nhiều vạch
ở nhiều đặc trưng khác nhau.

### 2.3. Sai số có trọng số

Trong AdaBoost mỗi mẫu $i$ có một trọng số $w_i \ge 0$ (tổng bằng 1) cho biết nó quan trọng đến đâu. Stump không còn đếm số lỗi mà tính
**tổng trọng số của các mẫu bị đoán sai**:

$$\varepsilon = \sum_{i:\, h(x_i) \ne y_i} w_i$$

Mẫu nặng bị đoán sai thì $\varepsilon$ tăng nhiều, nên stump được chọn sẽ cố đoán đúng các mẫu nặng.

## 3. Thuật toán AdaBoost

Đổi nhãn thành $y_i \in \{-1, +1\}$ để viết công thức gọn. Cho $N$ mẫu.

1. **Khởi tạo** trọng số đều: $w_i = 1/N$.
2. **Lặp** $t = 1, \dots, T$:
   1. Huấn luyện stump $h_t$ có sai số có trọng số $\varepsilon_t$ nhỏ nhất.
   2. Tính **trọng số của stump** (độ to của phiếu bầu):
   $$\alpha_t = \frac{1}{2}\ln\frac{1-\varepsilon_t}{\varepsilon_t}$$
   3. **Cập nhật trọng số mẫu:** mẫu đoán đúng nhân $e^{-\alpha_t}$ (nhẹ đi), mẫu đoán sai nhân $e^{+\alpha_t}$ (nặng lên), rồi chia cho tổng $Z_t$
   để tổng trọng số lại bằng 1. Viết gọn: $w_i \leftarrow w_i\, e^{-\alpha_t y_i h_t(x_i)} / Z_t$.
3. **Dự đoán:** mỗi stump bầu cho lớp nó chọn với $\alpha_t$ phiếu; lớp có tổng phiếu lớn hơn thắng:
$$H(x) = \operatorname{sign}\Big(\sum_{t=1}^{T} \alpha_t h_t(x)\Big)$$

![Bốn bước](03_adaboost/hinh/03_bon_buoc.png)

*Hình 3. Bốn bước của AdaBoost lặp lại $T$ vòng.*

**Ý nghĩa của $\alpha$:**

| Sai số $\varepsilon_t$ | $\alpha_t$ | Ý nghĩa |
|---|---|---|
| gần 0 | rất lớn | stump gần như luôn đúng, phiếu rất nặng |
| 0,077 (stump đầu tiên trên dữ liệu thật) | 1,24 | phiếu nặng nhất trong 100 stump |
| 0,3 | 0,42 | tốt hơn đoán bừa, phiếu vừa phải |
| 0,5 | 0 | bằng tung đồng xu, không được bỏ phiếu |
| trên 0,5 | âm | đoán ngược lại còn tốt hơn |

Vì vậy AdaBoost chỉ cần mỗi stump **tốt hơn đoán bừa** ($\varepsilon_t < 0{,}5$), điều stump gần như luôn làm được.

![α theo ε](03_adaboost/hinh/05_alpha.png)

*Hình 4. Trọng số phiếu bầu $\alpha$ theo sai số $\varepsilon$.*

## 4. Ví dụ tính tay

### 4.1. Một vòng trên 10 khối u

Lấy 10 khối u thật trong tập train (5 ác, 5 lành), chỉ dùng cột `worst_radius`. Trọng số ban đầu mỗi khối 0,1.

**Bước 1, tìm vạch chia.** Vạch tốt nhất: `worst_radius` ≤ 15,01 → lành, ngược lại → ác. Sai 2 khối nằm ở vùng chồng lấn: một ác tính nhỏ (13,24) và một
lành tính to (16,46). Không vạch nào tách được cả hai. `DecisionTreeClassifier` của scikit-learn trên đúng 10 mẫu này cũng chọn ngưỡng 15,01.

**Bước 2, tính ε và α.** $\varepsilon = 0{,}1 + 0{,}1 = 0{,}2$, nên $\alpha = \tfrac12\ln\tfrac{0{,}8}{0{,}2} = \tfrac12\ln 4 = \ln 2 \approx 0{,}693$.

**Bước 3, cập nhật trọng số.** Mẫu đúng nhân $e^{-0{,}693} = 0{,}5$; mẫu sai nhân $e^{0{,}693} = 2$; tổng mới $Z = 8 \times 0{,}05 + 2 \times 0{,}2 = 0{,}8$.

| `worst_radius` | Nhãn thật | Stump đoán | Kết quả | $w$ trước | Nhân với | $w$ sau (÷ 0,8) |
|---|---|---|---|---|---|---|
| 9,63 | Lành | Lành | đúng | 0,1 | 0,5 | 0,0625 |
| 12,81 | Lành | Lành | đúng | 0,1 | 0,5 | 0,0625 |
| **13,24** | **Ác** | Lành | **SAI** | 0,1 | 2 | **0,25** |
| 13,67 | Lành | Lành | đúng | 0,1 | 0,5 | 0,0625 |
| 14,55 | Lành | Lành | đúng | 0,1 | 0,5 | 0,0625 |
| 15,47 | Ác | Ác | đúng | 0,1 | 0,5 | 0,0625 |
| 15,49 | Ác | Ác | đúng | 0,1 | 0,5 | 0,0625 |
| **16,46** | **Lành** | Ác | **SAI** | 0,1 | 2 | **0,25** |
| 17,87 | Ác | Ác | đúng | 0,1 | 0,5 | 0,0625 |
| 26,68 | Ác | Ác | đúng | 0,1 | 0,5 | 0,0625 |

Sau một vòng, mỗi mẫu sai nặng gấp 4 lần mỗi mẫu đúng ($e^{2\alpha} = 4$).

![Vạch chia và ε](03_adaboost/hinh/04_vach_chia_epsilon.png)

*Hình 5. 10 khối u, vạch chia 15,01 và hai mẫu bị đoán sai.*

### 4.2. Tính chất quan trọng nhất: nhóm sai luôn nặng đúng 0,5

Sau cập nhật: nhóm sai $2 \times 0{,}25 = 0{,}5$, nhóm đúng $8 \times 0{,}0625 = 0{,}5$. Đây không phải trùng hợp: với mọi $\varepsilon_t$,

$$\varepsilon_t e^{\alpha_t} = (1-\varepsilon_t)e^{-\alpha_t} = \sqrt{\varepsilon_t(1-\varepsilon_t)}$$

nên sau khi chuẩn hóa mỗi nhóm luôn giữ đúng một nửa tổng trọng số. Trên trọng số mới, stump vừa chọn **chỉ còn ngang tung đồng xu** ($\varepsilon = 0{,}5$),
nên vòng sau không thể chọn lại nó mà phải tìm một câu hỏi khác, bổ sung cho nó.

![Cân bằng 0,5](03_adaboost/hinh/06b_can_bang_0_5.png)

*Hình 6. Sau khi cập nhật, nhóm sai và nhóm đúng nặng bằng nhau.*

### 4.3. Bỏ phiếu trên một khối u thật

Khối u số 2 trong tập test, thật là **ác tính**, với mô hình cuối (100 stump):

| Stump | Câu hỏi | Giá trị của khối u | Bầu cho | $\alpha$ |
|---|---|---|---|---|
| 1 | `worst_radius` ≤ 16,795? | 16,01: có | lành (**sai**) | 1,24 |
| 2 | `worst_concave_points` ≤ 0,145? | 0,152: không | ác | 0,87 |
| 3 | `worst_texture` ≤ 22,065? | 32,94: không | ác | 0,90 |
| | Sau 3 stump | | ác 1,78 – lành 1,24 | |
| | Sau đủ 100 stump | | **ác 24,79 – lành 12,64** | đoán đúng |

Nếu chỉ có stump đầu tiên thì ca ung thư này bị bỏ sót. Các stump sau hỏi về đặc trưng khác (độ lõm, kết cấu) và sửa lại lỗi đó.

![Bỏ phiếu](03_adaboost/hinh/07_bo_phieu.png)

*Hình 7. Ba câu hỏi đầu tiên và tổng phiếu sau 100 câu hỏi cho khối u số 2.*

## 5. Vì sao AdaBoost hiệu quả

### 5.1. α không phải đặt tùy ý

Gọi $F(x) = \sum_t \alpha_t h_t(x)$ là tổng phiếu. AdaBoost đang giảm dần **hàm mất mát mũ**:

$$L = \sum_i e^{-y_i F(x_i)}$$

Mẫu đoán đúng chắc chắn ($y_i F(x_i)$ lớn, dương) gần như không bị phạt; mẫu đoán sai ($y_i F(x_i)$ âm) bị phạt theo hàm mũ. Trọng số $w_i$ chính là mức phạt
hiện tại của mẫu $i$. Khi thêm stump $h_t$ với phiếu $\alpha$, mất mát (theo trọng số hiện tại) là

$$L(\alpha) = (1-\varepsilon_t)\,e^{-\alpha} + \varepsilon_t\, e^{\alpha}$$

Đạo hàm theo $\alpha$ rồi cho bằng 0: $-(1-\varepsilon_t)e^{-\alpha} + \varepsilon_t e^{\alpha} = 0$, suy ra $e^{2\alpha} = \tfrac{1-\varepsilon_t}{\varepsilon_t}$, tức
$\alpha_t = \tfrac12\ln\tfrac{1-\varepsilon_t}{\varepsilon_t}$: đúng công thức ở mục 3. Friedman, Hastie và Tibshirani (2000) chỉ ra cách nhìn này: AdaBoost là
một mô hình cộng dồn, mỗi vòng thêm một bước tối ưu hàm mất mát mũ.

### 5.2. Sai số trên tập train giảm theo hàm mũ

Thay $\alpha_t$ vào, giá trị nhỏ nhất là $Z_t = 2\sqrt{\varepsilon_t(1-\varepsilon_t)} < 1$ khi $\varepsilon_t < 0{,}5$. Freund và Schapire (1997) chứng minh
tỉ lệ mẫu train bị đoán sai không vượt quá $\prod_t Z_t$, tích này giảm theo hàm mũ khi số vòng tăng.

Trên dữ liệu thật, tích của 100 stump bằng 0,00046: tỉ lệ sai trên train phải nhỏ hơn 0,046%, tức dưới 0,2 mẫu trên 455. Thực tế mô hình đúng **100% tập train**.
Nhưng trên tập test chỉ đúng 95,6%: train 100% không nói lên chất lượng mô hình.

### 5.3. Mặt trái: nhạy với nhiễu nhãn

Vì phạt theo hàm mũ, một mẫu **bị gán nhãn sai** sẽ bị đoán "sai" mãi, trọng số tăng theo cấp số nhân và kéo các vòng sau lệch đi. AdaBoost **nhạy với
mẫu bị đoán sai nhiều lần** (nhãn sai hoặc vùng chồng lấn), nhưng **không nhạy với giá trị cực lớn**: stump chỉ so sánh lớn / nhỏ, nên một khối u to
gấp 3 lần hay 10 lần đều nằm cùng một phía vạch chia.

Notebook 03 (mục 7) kiểm tra điều này trên dữ liệu thật:

- Sau 100 vòng, 20 mẫu nặng nhất giữ **63,2%** tổng trọng số (nếu chia đều chỉ 4,4%), và chúng đều nằm **sát ranh giới** hai lớp.
- Mẫu có ngoại lai (theo quy tắc IQR) chiếm 31% tập train nhưng chỉ giữ **26,1%** tổng trọng số: ít hơn phần của chúng.
- Lý do: ngoại lai ở bộ này chủ yếu là khối u ác tính rất to, rất điển hình, stump đoán đúng ngay từ đầu nên trọng số của chúng giảm dần.

![Trọng số và ngoại lai](03_adaboost/hinh/11a_trong_so_va_ngoai_lai.png)

*Hình 8. Trọng số sau 100 vòng dồn vào mẫu sát ranh giới, không phải mẫu ngoại lai.*

## 6. Hai tham số chính

| Tham số | Ý nghĩa | Ảnh hưởng |
|---|---|---|
| `n_estimators` | số stump $T$ | ít quá thì chưa đủ mạnh; nhiều quá có thể khớp cả nhiễu |
| `learning_rate` $\nu$ | nhân vào mọi $\alpha_t$ | nhỏ thì mỗi bước "rụt rè", cần nhiều stump hơn; phải chỉnh **cùng** `n_estimators` |

Chọn bằng cross-validation 5 fold trên tập train (không dùng tập test):

| Số stump | lr = 0,1 | lr = 0,5 | lr = 1,0 |
|---|---|---|---|
| 1 | 90,3% | 90,3% | 90,3% |
| 25 | 94,7% | 95,8% | 96,5% |
| 100 | 96,0% | 97,4% | **98,0%** |
| 400 | 97,6% | 96,7% | 97,4% |

- Tăng nhanh từ 1 đến 25 stump, đạt đỉnh khoảng 100 stump, sau đó không tăng.
- `learning_rate` nhỏ cần nhiều stump hơn: với 0,1 thì tới 400 stump đường vẫn còn đi lên.
- Chọn **100 stump, `learning_rate` = 1,0**. Mấy cặp đứng sau chỉ kém 0,2–0,7 điểm %, nhỏ hơn độ dao động giữa các fold, nên coi như ngang nhau.

![Chọn tham số](03_adaboost/hinh/08_chon_tham_so_notebook.png)

*Hình 9. Accuracy cross-validation theo số stump và `learning_rate`.*

**Lưu ý khi đối chiếu với scikit-learn:** `AdaBoostClassifier` dùng biến thể **SAMME** (Zhu và cộng sự, 2009), với 2 lớp thì
$\alpha_t = \nu\ln\tfrac{1-\varepsilon_t}{\varepsilon_t}$, **gấp đôi** công thức ở mục 3. Mọi phiếu cùng nhân 2 nên bên thắng không đổi.
Notebook 03 tự cài AdaBoost theo đúng 4 bước và được 100 stump giống hệt, trùng 100% dự đoán trên tập test.

## 7. Đặc trưng quan trọng

AdaBoost dùng 19/30 đặc trưng. Đứng đầu là `worst_concave_points`, khớp với phân tích dữ liệu (đặc trưng tách hai lớp rõ nhất). Nhưng chỉ 3/10 đặc trưng
trùng với top 10 tương quan với nhãn: AdaBoost chọn thêm `worst_texture`, `area_error`, độ trơn, độ đặc.

Lý do: bán kính, chu vi, diện tích tương quan trên 0,9 với nhau; hỏi về "độ to" một lần là đủ. Sau câu hỏi đó, trọng số dồn vào các khối u mà "độ to"
không phân biệt được, nên câu hỏi sau phải dùng thông tin **khác**. Đây là điểm khác với Naive Bayes, vốn nhân vào cả 9 cột kích thước như 9 bằng chứng riêng.

![Đặc trưng quan trọng](03_adaboost/hinh/10_dac_trung_quan_trong_notebook.png)

*Hình 10. Độ quan trọng của 10 đặc trưng đầu theo AdaBoost.*

## 8. Áp dụng vào bộ Breast Cancer Wisconsin

**Thiết lập:** 455 khối u train, 30 đặc trưng gốc (không chuẩn hóa), 100 stump, `learning_rate` = 1,0, `random_state` = 42.
Tập test 114 khối u (42 ác tính) chỉ dùng một lần.

| | 1 stump (test) | AdaBoost (test) | AdaBoost (cross-validation 5 fold) |
|---|---|---|---|
| Accuracy | 92,1% | **95,6%** | 98,0% ± 1,9% |
| Recall ác tính | 85,7% | 90,5% | 95,9% |
| Precision ác tính | | 97,4% | |
| Ác tính bị bỏ sót | 6 / 42 | **4 / 42** | 7 / 170 |
| Lành tính bị báo nhầm | 3 / 72 | **1 / 72** | 2 / 285 |
| AUC | | 0,982 | |

- **Từ 1 stump lên 100 stump:** cross-validation tăng từ 90,3% lên 98,0%, giảm khoảng 4/5 số lỗi.
- **Test thấp hơn cross-validation khoảng 2,4 điểm %** (khoảng 3 mẫu trên 114). Một phần vì tham số được chọn trên chính các fold đó nên điểm
  cross-validation hơi lạc quan; con số để báo cáo là kết quả trên tập test.
- **4 ca bỏ sót đều nằm sát ranh giới:** ví dụ một ca ác tính có `worst_radius` chỉ 12,84, nhận 21,1 phiếu lành so với 16,3 phiếu ác. Đó là khối u ác tính có
  số đo giống lành tính.
- **So với hai thuật toán kia:** AdaBoost cao nhất ở cả 5 fold cross-validation và ít lỗi nhất ở cả hai loại; trên tập test chênh lệch chưa có ý nghĩa
  thống kê (McNemar: p = 0,625 với Naive Bayes, 0,45 với GMM) vì 114 mẫu quá ít.
- **Xác suất đầu ra bị nén quanh 0,5** (khoảng 0,15 đến 0,85): cách scikit-learn đổi tổng phiếu thành xác suất làm vậy. Dùng để xếp hạng được (AUC 0,982),
  nhưng không nên đọc như xác suất thật.
- Thời gian huấn luyện khoảng 0,13 giây: chậm hơn Naive Bayes (1 ms) vì 100 vòng phải chạy nối tiếp.

## 9. Ưu điểm, hạn chế, khi nào dùng

**Ưu điểm**
- Không giả định phân phối dữ liệu; ranh giới ghép từ nhiều ngưỡng nên linh hoạt.
- Ít tham số (số stump, `learning_rate`); không cần chuẩn hóa.
- Tự chọn đặc trưng: chỉ dùng 19/30, tự tránh hỏi lặp thông tin trùng.
- Không nhạy với giá trị cực lớn (ngoại lai về độ lớn).
- Dễ giải thích ở mức từng stump: danh sách câu hỏi "đặc trưng ≤ ngưỡng" kèm trọng số.

**Hạn chế**
- Nhạy với nhiễu nhãn và mẫu khó lặp đi lặp lại (hàm mất mát mũ).
- Huấn luyện nối tiếp, không chạy song song được như Random Forest.
- 100 stump cộng lại khó giải thích tổng thể hơn một cây đơn hay Naive Bayes.
- Xác suất đầu ra không đáng tin, cần hiệu chỉnh nếu muốn dùng như xác suất.

**Khi nào dùng:** dữ liệu dạng bảng, số mẫu vừa phải, nhãn tương đối sạch; khi cần mô hình mạnh hơn một cây đơn mà vẫn ít tham số.
Với dữ liệu lớn, các biến thể sau như Gradient Boosting (XGBoost, LightGBM) thường được dùng hơn; chúng tổng quát hóa ý tưởng của AdaBoost cho hàm mất mát bất kỳ.

## 10. Câu hỏi thường gặp

**AdaBoost khác Random Forest thế nào?** Random Forest trồng nhiều cây sâu, độc lập, song song, bỏ phiếu đều, chủ yếu giảm phương sai. AdaBoost trồng cây nông,
nối tiếp, cây sau sửa lỗi cây trước, bỏ phiếu theo $\alpha$, chủ yếu giảm độ chệch (mục 2.2).

**Vì sao chỉ cần stump tốt hơn đoán bừa?** Mỗi vòng có $\varepsilon_t < 0{,}5$ thì $Z_t < 1$, và sai số trên train bị chặn bởi $\prod_t Z_t$, giảm theo hàm mũ (mục 5.2).

**Vì sao α trong scikit-learn gấp đôi công thức?** scikit-learn dùng SAMME: với 2 lớp $\alpha = \ln\tfrac{1-\varepsilon}{\varepsilon}$. Mọi phiếu cùng nhân 2 nên
bên thắng không đổi (mục 6).

**Train 100% có phải là overfit không?** Train 100% nhưng test 95,6% và cross-validation 98,0%, nên mô hình vẫn tổng quát hóa tốt. Nhưng tăng lên 200, 400 stump
(với `learning_rate` 0,5 và 1,0) thì cross-validation giảm nhẹ, nên không phải càng nhiều stump càng tốt.

**Ngoại lai có làm hỏng AdaBoost không?** Trên bộ này thì không: mẫu ngoại lai được đoán đúng ngay nên trọng số giảm (26,1% trọng số so với 31% số mẫu).
AdaBoost chỉ sợ mẫu bị đoán sai nhiều lần (mục 5.3).

**Vì sao AdaBoost tốt hơn Naive Bayes?** Không giả định phân phối và ranh giới ghép từ nhiều ngưỡng nên linh hoạt hơn. Không nên nói "vì Naive Bayes vi phạm
giả định độc lập": bỏ cột tương quan không làm Naive Bayes tốt lên (xem bài Naive Bayes, mục 6).

## 11. Thuật ngữ

| Tiếng Việt | Tiếng Anh |
|---|---|
| Mô hình yếu / mạnh | Weak / strong learner |
| Cây quyết định 1 lần chia | Decision stump |
| Kết hợp mô hình | Ensemble |
| Sai số có trọng số | Weighted error |
| Trọng số mẫu | Sample weight |
| Hàm mất mát mũ | Exponential loss |
| Tốc độ học | Learning rate |
| Độ chệch / phương sai | Bias / variance |
| Độ quan trọng của đặc trưng | Feature importance |

## Tài liệu tham khảo

- Y. Freund, R. E. Schapire. *A decision-theoretic generalization of on-line learning and an application to boosting.* Journal of Computer and System Sciences,
  55(1), 119–139, 1997.
- J. Friedman, T. Hastie, R. Tibshirani. *Additive logistic regression: a statistical view of boosting.* The Annals of Statistics, 28(2), 337–407, 2000.
- J. Zhu, H. Zou, S. Rosset, T. Hastie. *Multi-class AdaBoost.* Statistics and Its Interface, 2(3), 349–360, 2009.
- R. E. Schapire, Y. Freund. *Boosting: Foundations and Algorithms.* MIT Press, 2012.
- T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2nd ed., chương 10. Springer, 2009.
- scikit-learn User Guide: *AdaBoost*, https://scikit-learn.org/stable/modules/ensemble.html#adaboost
