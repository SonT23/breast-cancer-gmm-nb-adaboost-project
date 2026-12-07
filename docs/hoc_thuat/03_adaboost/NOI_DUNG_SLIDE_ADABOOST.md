# Nội dung slide phần AdaBoost (Thành viên 3 – Phúc)

Nguồn: notebook `03_adaboost/03_adaboost.ipynb` trên `main` (PR #2). Mọi con số dưới đây lấy từ output đã chạy của notebook, không làm tròn khác đi.
Hình nằm trong thư mục `hinh/`, tên file bắt đầu bằng số slide. Hình có chữ "Phần 1/2/3" ở góc là khung lấy từ clip giảng, có thể cắt bỏ phần tiêu đề nếu muốn dùng tiêu đề của slide.

Gợi ý thời lượng: 12 slide, khoảng 7–8 phút. Nếu bị giới hạn thời gian, có thể bỏ slide 5 và slide 11 (gộp ý chính vào slide 12).

Quy ước: `target = 0` là ác tính, `target = 1` là lành tính. "Bỏ sót" = khối u ác tính mà mô hình đoán là lành tính.

---

## Slide 1. AdaBoost: ghép nhiều câu hỏi yếu thành một mô hình mạnh

**Chữ trên slide**
- Học có giám sát, thuộc nhóm boosting
- Mỗi "câu hỏi" rất đơn giản: chỉ so sánh một cột với một ngưỡng
- Câu hỏi sau tập trung vào những khối u mà câu hỏi trước đoán sai
- Cuối cùng tất cả cùng bỏ phiếu, câu hỏi giỏi hơn có phiếu to hơn

**Hình:** `hinh/01_y_tuong.png`

**Lời nói:** Ý tưởng của AdaBoost giống cách một bạn ôn bài: lần đầu làm bài thì khoanh đỏ các câu sai, lần sau dành nhiều thời gian hơn cho đúng những câu đó. AdaBoost cũng vậy: khối u nào bị đoán sai thì được "đặt quả cân" nặng hơn, câu hỏi tiếp theo buộc phải chú ý vào chúng.

---

## Slide 2. Mô hình yếu: stump (cây quyết định 1 lần chia)

**Chữ trên slide**
- Stump chỉ hỏi đúng 1 câu: `worst_radius ≤ 16,795 ?`
- Có → đoán lành: 304 khối u, trong đó 27 ác tính bị bỏ sót
- Không → đoán ác: 151 khối u, trong đó 8 lành tính bị báo nhầm
- Cross-validation 5-fold trên train: accuracy 90,3%, recall ác tính 82,9%

**Hình:** `hinh/02a_stump_du_lieu_that.png` (455 khối u train xếp theo bán kính), `hinh/02b_stump_notebook.png` (cây vẽ bằng `plot_tree`)

**Lời nói:** Một câu hỏi duy nhất đã đúng khoảng 90%, nhưng bỏ sót 27 ca ung thư trên tập train là quá nhiều. AdaBoost dùng chính loại câu hỏi đơn giản này, chỉ là ghép rất nhiều câu lại.

---

## Slide 3. Thuật toán AdaBoost: 4 bước lặp lại

**Chữ trên slide**
1. Khởi tạo trọng số đều: $w_i = 1/N$
2. Huấn luyện stump $h_t$ làm sai ít trọng số nhất, tính sai số $\varepsilon_t$ = tổng trọng số các mẫu đoán sai
3. Tính trọng số của stump: $\alpha_t = \tfrac{1}{2}\ln\dfrac{1-\varepsilon_t}{\varepsilon_t}$
4. Cập nhật: mẫu đúng nhân $e^{-\alpha_t}$, mẫu sai nhân $e^{+\alpha_t}$, rồi chuẩn hóa cho tổng bằng 1
- Lặp lại T vòng, dự đoán cuối: $H(x) = \text{sign}\big(\sum_t \alpha_t h_t(x)\big)$

**Hình:** `hinh/03_bon_buoc.png`

**Lời nói:** Toàn bộ AdaBoost chỉ có 4 bước này lặp lại. Phần tiếp theo là một vòng tính tay với số thật.

---

## Slide 4. Ví dụ tính tay (1): tìm vạch chia và ε

**Chữ trên slide**
- 10 khối u thật trong tập train (5 ác, 5 lành), chỉ dùng cột `worst_radius`
- Trọng số ban đầu: mỗi khối 0,1
- Vạch tốt nhất: `worst_radius ≤ 15,01` → lành, ngược lại → ác
- Sai 2 khối (một ác tính nhỏ 13,24 và một lành tính to 16,46)
- $\varepsilon = 0{,}1 + 0{,}1 = 0{,}2$

**Hình:** `hinh/04_vach_chia_epsilon.png`

**Lời nói:** Stump thử mọi vị trí đặt vạch chia và chọn chỗ sai ít trọng số nhất. Hai khối bị sai nằm ở vùng chồng lấn, không vạch nào tách được. Notebook đối chiếu: stump của scikit-learn trên đúng 10 mẫu này cũng chọn ngưỡng 15,01.

---

## Slide 5. Ví dụ tính tay (2): α là độ to của phiếu bầu

**Chữ trên slide**
- $\alpha = \tfrac12 \ln\dfrac{1-0{,}2}{0{,}2} = \tfrac12\ln 4 = \ln 2 \approx 0{,}69$
- Sai càng ít thì α càng lớn (ε = 0,077 → α = 1,24)
- ε = 0,5 (bằng tung đồng xu) → α = 0, không được bỏ phiếu
- ε > 0,5 → α âm (đoán ngược lại còn tốt hơn)

**Hình:** `hinh/05_alpha.png`

**Lời nói:** α không phải đặt tùy ý: đó là giá trị làm hàm mất mát mũ $\sum_i e^{-y_i F(x_i)}$ giảm nhiều nhất ở mỗi vòng. Stump đầu tiên trên dữ liệu thật có ε = 0,077 nên có α lớn nhất là 1,24.

---

## Slide 6. Ví dụ tính tay (3): cập nhật trọng số

**Chữ trên slide**
- Mẫu đúng × $e^{-0{,}69}$ = × 0,5; mẫu sai × $e^{0{,}69}$ = × 2; rồi chia cho Z = 0,8
- 8 khối đúng: 0,1 → 0,0625; 2 khối sai: 0,1 → 0,25 (nặng gấp 4)
- Tổng trọng số nhóm sai = 2 × 0,25 = 0,5 = tổng nhóm đúng (8 × 0,0625)
- Tính chất này đúng ở mọi vòng: stump vừa chọn giờ chỉ còn như tung đồng xu, vòng sau buộc phải tìm câu hỏi khác

**Hình:** `hinh/06a_cap_nhat_trong_so.png`, `hinh/06b_can_bang_0_5.png`

**Lời nói:** Đây là ý quan trọng nhất. Sau khi cập nhật, nhóm sai và nhóm đúng nặng bằng nhau, mỗi bên 0,5. Nhờ vậy câu hỏi sau không thể lặp lại câu trước mà phải bổ sung cho nó.

---

## Slide 7. Ví dụ tính tay (4): bỏ phiếu trên một khối u thật

**Chữ trên slide**
- Khối u số 2 trong tập test, thật là ác tính, `worst_radius` = 16,01
- Câu 1: bán kính ≤ 16,795? Có → bầu lành, α = 1,24 (sai)
- Câu 2: `worst_concave_points` = 0,152 > 0,145 → bầu ác, α = 0,87
- Câu 3: `worst_texture` = 32,94 > 22,065 → bầu ác, α = 0,90
- Sau 3 câu: ác 1,78 – lành 1,24. Sau đủ 100 câu: ác 24,79 – lành 12,64 → đoán đúng là ác tính

**Hình:** `hinh/07_bo_phieu.png`

**Lời nói:** Nếu chỉ có câu hỏi đầu tiên thì ca ung thư này bị bỏ sót. Các câu hỏi sau dùng cột khác (độ lõm, kết cấu) và sửa lại lỗi đó.

---

## Slide 8. Chọn số cây và learning_rate bằng cross-validation

**Chữ trên slide**
- Thử 8 mức `n_estimators` (1, 5, 10, 25, 50, 100, 200, 400) × 3 mức `learning_rate` (0,1; 0,5; 1,0), CV 5-fold trên tập train
- Accuracy tăng nhanh từ 1 đến 25 stump, đạt đỉnh ở khoảng 100 stump, sau đó không tăng
- `learning_rate` nhỏ cần nhiều stump hơn (0,1 cần khoảng 400 stump)
- Chọn: 100 stump, `learning_rate = 1,0` → accuracy CV 98,0% (± 1,9%), recall ác tính 95,9%

| Số stump | lr = 0,1 | lr = 0,5 | lr = 1,0 |
|---|---|---|---|
| 1 | 90,3% | 90,3% | 90,3% |
| 25 | 94,7% | 95,8% | 96,5% |
| 100 | 96,0% | 97,4% | 98,0% |
| 400 | 97,6% | 96,7% | 97,4% |

**Hình:** `hinh/08_chon_tham_so_notebook.png`

**Lời nói:** Tập test không được dùng để chọn tham số. Các cặp đứng sau chỉ kém 0,2–0,7 điểm %, nhỏ hơn độ lệch giữa các fold, nên mấy cặp tốt nhất coi như ngang nhau.

---

## Slide 9. Kết quả trên tập test (114 mẫu, 42 ác tính)

**Chữ trên slide**

| | 1 stump | AdaBoost (100 stump) |
|---|---|---|
| Accuracy | 92,1% | 95,6% |
| Recall ác tính | 85,7% | 90,5% |
| Ác tính bị bỏ sót | 6 / 42 | 4 / 42 |
| Lành tính bị báo nhầm | 3 | 1 |

- Ma trận nhầm lẫn: 38 ác tính bắt đúng, 4 bỏ sót, 1 báo nhầm, 71 lành tính đúng
- 4 ca bỏ sót đều nằm sát ranh giới (máy do dự), ví dụ một ca ác tính có bán kính chỉ 12,84: 21,1 phiếu lành so với 16,3 phiếu ác

**Hình:** `hinh/09a_ket_qua_test.png`, `hinh/09b_confusion_notebook.png`

**Lời nói:** Test thấp hơn CV khoảng 2,4 điểm %, tức khoảng 3 mẫu trên 114. CV chọn tham số trên chính tập train nên hơi lạc quan; con số để báo cáo là kết quả trên tập test.

---

## Slide 10. Đặc trưng quan trọng

**Chữ trên slide**
- AdaBoost dùng 19/30 đặc trưng
- Đứng đầu: `worst_concave_points`, khớp với EDA (đặc trưng tách hai lớp rõ nhất)
- Nhưng chỉ 3/10 đặc trưng trùng top 10 của EDA: AdaBoost chọn thêm `worst_texture`, `area_error`, độ trơn, độ đặc
- Lý do: bán kính, chu vi, diện tích tương quan > 0,9; hỏi về "độ to" một lần là đủ, trọng số mẫu đẩy mô hình sang câu hỏi bổ sung

**Hình:** `hinh/10_dac_trung_quan_trong_notebook.png`

**Lời nói:** Đây là điểm khác với Naive Bayes: Naive Bayes "đếm trùng" nhóm kích thước, còn AdaBoost tự tránh lặp lại câu hỏi đã hỏi.

---

## Slide 11. Trọng số dồn vào đâu? Ngoại lai có làm hỏng AdaBoost không?

**Chữ trên slide**
- Tự cài AdaBoost theo đúng 4 bước: trùng 100% dự đoán với scikit-learn (α của scikit-learn = 2 × α công thức, kết quả bỏ phiếu không đổi)
- Sau 100 vòng: 20 mẫu nặng nhất giữ 63,2% tổng trọng số (chia đều chỉ 4,4%), đều nằm sát ranh giới hai lớp
- Mẫu có ngoại lai (IQR) chiếm 31% tập train nhưng chỉ giữ 26,1% trọng số, và nằm xa ranh giới hơn mẫu thường
- AdaBoost nhạy với ca khó và nhãn sai, không nhạy với giá trị lớn → giữ ngoại lai (quyết định ở notebook 00) là đúng

**Hình:** `hinh/11a_trong_so_va_ngoai_lai.png`, `hinh/11b_trong_so_notebook.png`

**Lời nói:** Ngoại lai trong bộ này chủ yếu là khối u ác tính rất to, rất dễ nhận ra, nên stump đoán đúng ngay và trọng số của chúng giảm dần. Phần này nối với mục 3.5 của notebook 00.

---

## Slide 12. Kết luận và câu hỏi thường gặp

**Chữ trên slide**
- Từ 1 stump (92,1%, bỏ sót 6/42) lên AdaBoost 100 stump (95,6%, bỏ sót 4/42)
- Không cần chuẩn hóa: stump chỉ so sánh lớn/nhỏ, đổi đơn vị không đổi cách chia
- Ưu điểm: ít tham số, tự chọn đặc trưng; nhược điểm: nhạy nhiễu nhãn, huấn luyện tuần tự

**Câu hỏi thầy có thể hỏi (để người trình bày chuẩn bị, không cần đưa lên slide)**
- AdaBoost khác Random Forest? Random Forest trồng nhiều cây sâu, độc lập, song song, bỏ phiếu đều, giảm phương sai. AdaBoost trồng cây nông, nối tiếp, cây sau sửa lỗi cây trước, bỏ phiếu theo α, giảm độ chệch.
- Vì sao α trong scikit-learn gấp đôi công thức? scikit-learn dùng biến thể SAMME, với 2 lớp $\alpha = \ln\frac{1-\varepsilon}{\varepsilon}$; mọi phiếu cùng nhân 2 nên bên thắng không đổi.
- Vì sao chỉ cần stump tốt hơn đoán bừa? Sai số trên tập train bị chặn bởi $\prod_t 2\sqrt{\varepsilon_t(1-\varepsilon_t)}$, giảm theo hàm mũ khi mỗi $\varepsilon_t < 0{,}5$.

---

## Phụ lục: bảng số liệu nguồn (để kiểm tra khi làm slide)

| Số liệu | Giá trị | Ở đâu trong notebook 03 |
|---|---|---|
| Train / test | 455 / 114 mẫu (170 / 42 ác tính) | Mục 0 |
| Ví dụ tính tay | ε = 0,2; α = 0,6931; Z = 0,8; 0,0625 và 0,25 | Mục 2 |
| 1 stump (CV) | accuracy 0,9033 ± 0,0082; recall ác 0,8294 | Mục 3 |
| Tham số chọn | 100 stump, lr 1,0; CV 0,9802 ± 0,0189; recall 0,9588 | Mục 4 |
| Test AdaBoost | accuracy 0,9561; recall ác 0,9048; precision ác 0,9744; F1 ác 0,9383 | Mục 5 |
| Test 1 stump | accuracy 0,9211; recall ác 0,8571; bỏ sót 6; báo nhầm 3 | Mục 5 |
| Đặc trưng | 19/30 được dùng; 3/10 trùng top EDA | Mục 6 |
| Trọng số | ngoại lai 31% số mẫu, 26,1% trọng số; 20 mẫu nặng nhất 63,2% | Mục 7 |
| Accuracy train | 100% (khác test 95,6%) | Mục 7 |
| Số phiếu bầu ở slide 7 và slide 9 | khối u test số 2: ác 24,79 – lành 12,64; ca bỏ sót bán kính 12,84: lành 21,1 – ác 16,3 | Không in trong notebook: tính riêng trên đúng mô hình ở mục 5 (cộng α/2 của từng stump theo lớp nó bầu) |
