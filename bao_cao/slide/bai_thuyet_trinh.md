# Bài thuyết trình: So sánh GMM, Gaussian Naive Bayes và AdaBoost

Lời nói đầy đủ cho 30 slide của `slide.html` (cùng nội dung với `Slide_GMM_NaiveBayes_AdaBoost.pdf`).
Mọi con số dưới đây đều có trên slide hoặc trong output của notebook 00–04.

**Cách đọc file này**
- **Nói:** câu nói gợi ý; không cần học thuộc từng chữ, chỉ cần giữ đúng ý và đúng số.
- **Chỉ vào:** chỗ trên slide nên chỉ tay hoặc trỏ chuột khi nói.
- **Nếu bị hỏi:** câu trả lời ngắn cho câu hỏi dễ gặp ở slide đó. Câu hỏi chung để ở cuối file.

**Điều khiển slide:** mũi tên phải hoặc Space là slide sau, mũi tên trái là slide trước, phím F để toàn màn hình.

## Phân công và thời gian

Kế hoạch nhóm chưa ghi thời lượng (mục "Hỏi thầy: … thời lượng trình bày" vẫn còn mở). Thời gian dưới đây được ước lượng từ độ dài phần "Nói", với tốc độ vừa phải khoảng 180 âm tiết mỗi phút: **cả bài khoảng 22 phút**. Nên tập một lần có bấm giờ.

| Phần | Slide | Người nói | Thời gian |
|---|---|---|---|
| Mở đầu: bài toán, dữ liệu, tiền xử lý | 1–5 | Trần Quang Sơn | 3 phút |
| 01 · GMM | 6–10 | Trần Quang Sơn | 5 phút |
| 02 · Gaussian Naive Bayes | 11–16 | Đoàn Nguyễn Đăng Khoa | 5 phút |
| 03 · AdaBoost | 17–23 | Huỳnh Hoàn Phúc | 4 phút 45 giây |
| 04 · So sánh và 05 · Kết luận | 24–30 | Trần Quang Sơn | 4 phút 30 giây |

**Bản rút gọn (khoảng 17 phút; nói nhanh hơn một chút thì khoảng 15 phút):** chín slide dưới đây chỉ nói một câu, các slide khác giữ nguyên. Không cắt các slide kết quả (10, 16, 22), các slide so sánh (24, 25) và slide kết luận (29).

| Slide | Câu nói thay cho cả phần "Nói" |
|---|---|
| 5 | Dữ liệu được chia một lần 80/20: train 455, test 114; cả ba thuật toán đánh giá trên cùng 114 mẫu test, và chỉ GMM dùng dữ liệu chuẩn hóa. |
| 9 | Kiểu full, mỗi cụm một elip nghiêng riêng, vừa có BIC thấp nhất vừa khớp nhãn nhất (ARI 0,760); nhóm giữ 2 cụm để so với bài toán hai lớp. |
| 13 | Naive Bayes giả định các đặc trưng độc lập khi đã biết lớp, nên chỉ cần nhân 30 hình chuông một chiều; huấn luyện chỉ là tính 120 con số. |
| 15 | Nhóm thử sửa từng giả định nhưng không cách nào giúp rõ rệt; bỏ cột tương quan còn làm accuracy giảm xuống 91,4%. |
| 19 | Tính tay trên 10 khối u: stump sai 2 khối, ε = 0,2, α ≈ 0,69, và hai khối sai nặng lên gấp 4 lần. |
| 21 | Tham số chọn bằng kiểm định chéo trên train: 100 stump, learning_rate 1,0, kiểm định chéo 98,0%. |
| 23 | 100 stump dùng 19 trên 30 đặc trưng, quan trọng nhất là `worst_concave_points`; quả cân dồn vào các mẫu sát ranh giới chứ không vào ngoại lai. |
| 26 | GMM bỏ sót ít nhất nhưng báo nhầm nhiều nhất; ghép ba mô hình bằng bỏ phiếu đa số không hơn AdaBoost một mình. |
| 27 | Có 3 ca ác tính nhỏ mà cả ba mô hình đều bỏ sót: giới hạn nằm ở dữ liệu, không ở thuật toán. |

---

# MỞ ĐẦU · Trần Quang Sơn

## Slide 1 · So sánh GMM, Gaussian Naive Bayes và AdaBoost (30 giây)

**Nói:** Em chào thầy và các bạn. Nhóm em gồm Trần Quang Sơn, Huỳnh Hoàn Phúc và Đoàn Nguyễn Đăng Khoa. Đề tài của nhóm là so sánh ba thuật toán trong phân loại khối u vú lành tính và ác tính: GMM thuộc học không giám sát, còn Gaussian Naive Bayes và AdaBoost thuộc học có giám sát. Bài gồm năm phần: bài toán và dữ liệu, ba thuật toán (bạn phụ trách thuật toán nào sẽ trình bày phần đó), so sánh, và kết luận.

**Chỉ vào:** ba nhãn màu xanh lá, cam, đỏ. Ba màu này đi theo từng thuật toán suốt bài.

## Slide 2 · Bỏ sót một khối u ác tính nguy hiểm hơn nhiều so với báo nhầm một khối u lành tính (40 giây)

**Nói:** Năm 2022 thế giới có khoảng 2,3 triệu ca ung thư vú mới và gần 670 nghìn ca tử vong. Trong chẩn đoán, hai loại lỗi không ngang nhau. Bỏ sót một ca ác tính thì người bệnh bị chậm điều trị; báo nhầm một ca lành tính thì chủ yếu là phải xét nghiệm thêm. Dữ liệu của nhóm có 37% ca ác tính, nên một mô hình lúc nào cũng đoán "lành tính" vẫn đạt accuracy khoảng 63%. Vì vậy ở mọi slide kết quả, ngoài accuracy, nhóm em luôn đếm số ca ác tính bị bỏ sót, tức âm tính giả.

## Slide 3 · Hai câu hỏi, ba thuật toán (40 giây)

**Nói:** Nhóm đặt hai câu hỏi. Câu thứ nhất: nếu không có nhãn, máy tự tách được khối u lành và ác đến mức nào? Thuật toán trả lời là GMM. Câu thứ hai: khi có nhãn, một mô hình xác suất đơn giản là Naive Bayes, hay một mô hình ghép nhiều quy tắc yếu là AdaBoost, chẩn đoán tốt hơn? Sợi chỉ nối ba thuật toán: GMM và Naive Bayes cùng mô tả dữ liệu bằng phân phối Gauss, một bên không có nhãn, một bên có nhãn. Còn AdaBoost không giả định dạng phân phối nào.

**Chỉ vào:** cột trái (không nhãn, GMM), rồi cột phải (có nhãn, hai thẻ cam và đỏ).

## Slide 4 · Breast Cancer Wisconsin: 569 khối u, 30 đặc trưng (50 giây)

**Nói:** Bộ dữ liệu có 569 khối u. Mỗi khối u là một ảnh chọc hút kim nhỏ đã số hóa. Trên ảnh, đường viền nhân tế bào được đo 10 đại lượng như bán kính, kết cấu, chu vi, diện tích, độ lõm. Mỗi đại lượng tóm tắt theo 3 cách: trung bình, sai số chuẩn và giá trị xấu nhất. Tổng cộng là 30 đặc trưng. Có 212 ca ác tính, chiếm 37,3%. Ở hình, khối u ác tính có nhân to hơn và lõm nhiều hơn. Hai điều cần nhớ cho phần sau. Một, 22 trên 30 đặc trưng lệch phải, nên giả định hình chuông Gauss chỉ đúng gần đúng. Hai, 21 cặp đặc trưng có tương quan trên 0,9, ví dụ bán kính và chu vi có r bằng 0,998.

**Chỉ vào:** ba con số lớn bên trái, rồi hình phân bố (đỏ là ác tính, xanh là lành tính).

## Slide 5 · Một quy trình dùng chung cho cả ba thuật toán (50 giây)

**Nói:** Dữ liệu sạch: không thiếu, không trùng. Có 13 khối u có độ lõm bằng 0 và đều là lành tính; đó là đường viền trơn thật nên nhóm giữ nguyên. Theo quy tắc IQR có 171 mẫu ngoại lai, nhưng 114 mẫu là ác tính, nên bỏ đi là bỏ chính thông tin cần học; nhóm giữ toàn bộ. Dữ liệu được chia đúng một lần, 80/20 có phân tầng: train 455 mẫu, test 114 mẫu với 42 ca ác tính. Cả ba thuật toán được đánh giá trên cùng 114 mẫu này. Tham số được chọn bằng kiểm định chéo 5 fold trên train; tập test chỉ dùng một lần ở bước cuối. Chỉ GMM dùng dữ liệu chuẩn hóa, lý do em sẽ nói ở phần GMM.

**Chỉ vào:** sơ đồ: notebook 00 chia dữ liệu, ba notebook thuật toán, notebook 04 so sánh.

**Chuyển:** Em xin bắt đầu với thuật toán thứ nhất, GMM, trả lời câu hỏi không có nhãn.

---

# 01 · GMM · Trần Quang Sơn

## Slide 6 · GMM: tự chia nhóm khi không có nhãn, và chia "mềm" (1 phút)

**Nói:** Mục đích của GMM: không cần nhãn, tự tìm các nhóm ẩn trong dữ liệu, và cho biết mỗi điểm thuộc mỗi nhóm với xác suất bao nhiêu. Bên trong có hai phần. Phần mô hình: mỗi nhóm là một hình chuông Gauss, có tỉ lệ π, tâm μ và hình dạng Σ. Phần cách học: thuật toán EM. Thuật toán gần nhất với GMM là K-Means. Ở hình, với cùng hai tâm 3 và 6, K-Means chỉ nói điểm 5,5 thuộc cụm 2. GMM thì nói điểm đó thuộc cụm 1 với xác suất 32%, cụm 2 với xác suất 68%. Đó là gán mềm, nên biết được điểm nào đang lưỡng lự. Bảng bên phải so sánh tiếp: cụm của K-Means là hình cầu, của GMM là elip; K-Means làm nhỏ tổng bình phương khoảng cách, GMM làm lớn log-likelihood; số cụm của GMM chọn được bằng BIC. Thật ra K-Means là trường hợp riêng của GMM, và GMM của nhóm còn dùng K-Means làm điểm xuất phát.

**Chỉ vào:** hàng trên của hình (màu đặc, có ranh giới), hàng dưới (màu nhạt dần, số 0,59 và 0,32).

**Nếu bị hỏi** "K-Means là trường hợp riêng nghĩa là sao": cho mọi cụm là hình cầu cùng cỡ, các tỉ lệ bằng nhau, rồi thu độ rộng σ về 0. Khi đó xác suất chỉ còn 0 hoặc 1, nên bước E thành "gán vào tâm gần nhất", bước M thành "tính lại tâm".

## Slide 7 · Dữ liệu là hỗn hợp của nhiều phân phối Gauss (1 phút)

**Nói:** Công thức bên phải là một hình chuông: μ là vị trí đỉnh, σ là độ rộng. Hệ số phía trước giữ diện tích dưới chuông bằng 1, nên chuông càng rộng thì càng thấp. Ở 30 chiều, σ được thay bằng ma trận Σ, và hình chuông thành một elip. Công thức bên trái là GMM: mật độ tại một điểm bằng tổng K hình chuông, mỗi chuông nhân với tỉ lệ π của cụm đó. Hình trái là ví dụ 10 điểm nhóm dùng để tính tay: hai nét đứt là hai chuông, nét đen là tổng của chúng. Hình phải là dữ liệu thật, chỉ một đặc trưng `worst_concave_points`: phân bố đã có hai ngọn đồi chồng lên nhau. GMM tìm được hai cụm với trọng số 0,62 và 0,38, rất sát tỉ lệ lành và ác thật là 62,6% và 37,4%, dù không nhìn thấy nhãn.

**Chỉ vào:** công thức Gauss, rồi hình phải (hai ngọn đồi).

## Slide 8 · Thuật toán EM: đoán nhóm, rồi cập nhật tham số (1 phút 10 giây)

**Nói:** Không có nhãn thì không tính thẳng được trung bình của từng nhóm, nên EM lặp hai bước. Bước E: với tham số đang có, tính xác suất γ để mỗi điểm thuộc mỗi cụm. Công thức này là định lý Bayes: phần của cụm k chia cho tổng phần của mọi cụm. Ví dụ điểm 5,5 ở vòng đầu thuộc cụm 1 với γ bằng 0,321. Bước M: coi γ là "phần" của điểm trong cụm, rồi tính lại tỉ lệ, tâm và hình dạng bằng trung bình có trọng số. Ở vòng đầu, cộng γ của cụm 1 được 4,566 điểm, và tâm mới là 2,909. Hình cho thấy từ khởi tạo cố ý lệch, sau một vòng hai chuông đã dịch về hai nhóm điểm, đến vòng 40 thì hội tụ. Log-likelihood tăng đều từ −24,496 lên −22,090, và kết quả tự viết trùng với scikit-learn. Lưu ý: EM chỉ đảm bảo tới cực đại địa phương, nên nhóm chạy 10 lần khởi tạo và giữ lần tốt nhất.

**Chỉ vào:** công thức γ ở thẻ trái, công thức μ ở thẻ phải, rồi ba khung hình từ trái sang phải (màu chấm là γ).

**Nếu bị hỏi** "log-likelihood là gì": là tổng log độ cao của mặt đất dưới chân mọi điểm, tức dữ liệu hợp với mô hình đến đâu. Càng cao càng khớp.

## Slide 9 · Chọn kiểu hiệp phương sai và số cụm (1 phút 10 giây)

**Nói:** Tham số `covariance_type` quyết định hình dạng cụm:
- spherical là hình cầu;
- diag là elip nằm dọc theo trục;
- tied là elip nghiêng nhưng mọi cụm cùng hình dạng;
- full là mỗi cụm một elip nghiêng riêng.

Vì kích thước và độ lõm tương quan mạnh, cụm càng linh hoạt thì càng khớp nhãn: ARI tăng từ 0,573 lên 0,760, còn K-Means chỉ 0,654. Nhưng ARI dùng nhãn, chỉ để đánh giá. Để chọn mô hình mà không cần nhãn, nhóm dùng BIC, gồm phần mức khớp cộng phần phạt theo số tham số. Full có BIC thấp nhất. Khi tăng từ 1 lên 2 cụm, phần khớp giảm 7 063 trong khi phần phạt chỉ tăng 3 035, nên đáng thêm cụm. Nhưng nếu chạy EM kỹ hơn với khởi tạo ngẫu nhiên, 3 và 4 cụm lại có BIC thấp hơn. Vì vậy kết luận "full tốt nhất" là vững, còn "đúng 2 cụm" thì không; nhóm giữ 2 cụm vì mục tiêu là so với bài toán hai lớp. Hình bên phải: elip ác tính rộng, elip lành tính gọn, vòng tròn đen là các mẫu lưỡng lự.

**Chỉ vào:** dòng tô hồng "GMM full (chọn)", ô BIC, rồi hai elip.

**Nếu bị hỏi** "991 tham số mà chỉ 455 mẫu có ổn không": đó là hạn chế thật. scikit-learn cộng một lượng rất nhỏ vào đường chéo để ma trận không suy biến, và đây cũng là lý do bề mặt likelihood gồ ghề, BIC phụ thuộc cách khởi tạo.

## Slide 10 · Không dùng nhãn mà vẫn đúng 93% (1 phút)

**Nói:** Sau khi huấn luyện, mỗi cụm được đặt tên theo nhãn chiếm đa số trong cụm trên tập train; nhãn chỉ dùng cho đúng việc đặt tên này. Trên tập test, GMM đúng 93,0%, kiểm định chéo 93,2%. GMM chỉ bỏ sót 3 trên 42 ca ác tính và báo nhầm 5 trên 72 ca lành tính. Lý do: ranh giới lành – ác trùng với cấu trúc nổi bật nhất của dữ liệu, khối u to và lõm nhiều so với khối u nhỏ và trơn. Có hai điểm cần cẩn thận. Một, cụm không phải là lớp: GMM tối ưu mức khớp với dữ liệu chứ không tối ưu mức khớp với nhãn. Ở hình, 30 lần khởi tạo cho ARI từ −0,03 đến 0,815, và nghiệm có log-likelihood cao nhất chỉ đạt 0,614. Hai, xác suất ở 30 chiều quá tự tin: không mẫu nào dưới 0,9, kể cả 29 mẫu train bị xếp sai, vì mật độ là tích của rất nhiều thừa số.

**Chỉ vào:** bốn con số lớn, rồi ngôi sao đỏ trên hình (mô hình nhóm dùng) so với chấm ngoài cùng bên phải.

**Chuyển:** GMM không có nhãn mà vẫn đúng 93%. Vậy khi có nhãn thì sao? Mời bạn Khoa trình bày Gaussian Naive Bayes.

---

# 02 · GAUSSIAN NAIVE BAYES · Đoàn Nguyễn Đăng Khoa

## Slide 11 · Định lý Bayes: prior quan trọng không kém bằng chứng (1 phút)

**Nói:** Em xin trình bày Gaussian Naive Bayes. Nền tảng là định lý Bayes, gồm bốn thành phần:
- P(y) là prior, tỉ lệ của lớp trước khi xem dữ liệu;
- P(x | y) là likelihood, dữ liệu có "hợp" với lớp đó không;
- P(y | x) là posterior, xác suất lớp sau khi đã xem dữ liệu, đây là thứ cần tìm;
- P(x) giống nhau cho mọi lớp, chỉ để chuẩn hóa.

Ví dụ bên phải: bệnh có ở 1% dân số, xét nghiệm bắt đúng 90% người bệnh nhưng báo nhầm 9% người khỏe. Một người dương tính thì xác suất mắc bệnh là bao nhiêu? Nhiều người đoán 90%, nhưng đáp án chỉ 9,2%, vì bệnh hiếm nên phần lớn ca dương tính là người khỏe bị báo nhầm. Bài học là xác suất ban đầu quan trọng không kém bằng chứng. Trong bài toán của nhóm, prior là tỉ lệ ác tính 37,4% trên tập train.

**Chỉ vào:** phép tính 0,009 / 0,0981 ≈ 9,2%.

## Slide 12 · Mỗi lớp: tính trung bình μ, độ lệch chuẩn σ, rồi vẽ chuông (1 phút)

**Nói:** Huấn luyện Gaussian Naive Bayes thật ra chỉ là tính trung bình và độ lệch chuẩn của từng lớp. Bảng bên trái là 10 khối u lấy làm ví dụ, 5 ác tính và 5 lành tính đầu tiên trong tập train, với đặc trưng `mean_concave_points`. Với lớp ác tính, trung bình là tổng năm giá trị chia 5, bằng 0,0891, và độ lệch chuẩn là 0,0229. Lớp lành tính có trung bình 0,0215 và độ lệch chuẩn 0,0170. GaussianNB chia cho N, không phải N trừ 1. Hai số này đặt vào hàm Gauss: μ là đỉnh chuông, σ là độ rộng. Hình bên phải là mô hình thật, làm đúng như vậy nhưng trên cả tập train. Lớp lành tính có tâm 0,025 và độ lệch chuẩn 0,015, nên chuông hẹp và cao. Lớp ác tính có tâm 0,088 và độ lệch chuẩn 0,034, nên chuông rộng và thấp. So với GMM: cũng là các hình chuông, nhưng đã biết nhãn nên tính thẳng, không cần EM.

**Chỉ vào:** dòng tính mẫu màu đỏ, rồi hai chuông trên hình.

**Nếu bị hỏi** "sao số trong bảng khác số trên hình": bảng chỉ có 5 mẫu mỗi lớp để tính tay được, còn hình tính trên cả 285 khối lành và 170 khối ác. Nếu bấm Excel phải dùng STDEV.P (chia N), dùng STDEV.S sẽ ra số khác.

## Slide 13 · Giả định "ngây thơ": các đặc trưng độc lập khi đã biết lớp (50 giây)

**Nói:** Khó khăn là mỗi khối u có 30 đặc trưng; ước lượng trực tiếp một phân phối 30 chiều cho mỗi lớp cần rất nhiều dữ liệu. Naive Bayes giả định các đặc trưng độc lập khi đã biết lớp, nên chỉ cần nhân 30 hình chuông một chiều, mỗi lớp một bộ μ và σ² riêng. Huấn luyện chỉ là tính 120 con số và 2 tỉ lệ lớp, không có vòng lặp tối ưu, mất khoảng 1 mili giây. Mỗi cột có μ, σ² riêng nên không cần chuẩn hóa. Trong thực tế nhóm tính trên logarit để tránh nhân nhiều số rất nhỏ. Hình: vì mỗi lớp có phương sai riêng nên ranh giới là đường cong; vì không có hiệp phương sai nên elip của mỗi lớp luôn nằm dọc theo trục.

**Chỉ vào:** đường ranh giới cong màu đen và hai elip không nghiêng.

## Slide 14 · Tính tay trên mẫu test số 11 (thật là ác tính) (1 phút)

**Nói:** Để thấy mô hình làm gì, nhóm tính tay trên một mẫu thật với hai đặc trưng. Bước 1, prior: 0,374 cho ác tính, 0,626 cho lành tính. Bước 2, với mỗi đặc trưng, lấy μ và σ² của lớp rồi tính mật độ Gauss tại giá trị của mẫu. Bán kính 14,45 nằm giữa hai lớp nên hai mật độ gần bằng nhau, 0,082 so với 0,092. Độ lõm 0,0598 gần lớp ác tính hơn nhiều: mật độ là 8,359 so với 1,989, gấp 4,2 lần. Bước 3, nhân prior với các mật độ được 0,2565 so với 0,1151, rồi chia cho tổng thì posterior ác tính là 0,690. Mẫu thật là ác tính, nên mô hình đoán đúng. Kết quả tính tay trùng scikit-learn đến 6 chữ số.

**Chỉ vào:** dòng P(0,0598 | y), rồi dòng posterior tô hồng.

**Nếu bị hỏi** "mật độ 8,359 lớn hơn 1 có sai không": không sai. Đó là mật độ chứ không phải xác suất; đặc trưng này có giá trị rất nhỏ nên mật độ có thể lớn hơn 1.

## Slide 15 · Giả định bị vi phạm, nhưng "sửa" không giúp nhiều (50 giây)

**Nói:** Nhóm kiểm tra ba câu hỏi bằng kiểm định chéo trên tập train.
- Giả định Gauss: biến đổi log1p làm dữ liệu cân đối hơn, accuracy tăng từ 94,1 lên 95,2%. Nhưng mức tăng nhỏ hơn dao động giữa các fold, và trên test cho đúng cùng dự đoán, nên mô hình cuối không dùng log1p.
- Giả định độc lập: bỏ bớt cột tương quan, còn 21 cột, thì accuracy lại giảm xuống 91,4%. Lý do là các cột bị bỏ chính là những cột tách lớp tốt nhất. Naive Bayes vẫn phân loại tốt dù giả định sai.
- Ngoại lai: bỏ ngoại lai làm recall ác tính tăng lên 97,1%, nhưng recall lành tính giảm từ 96,5 xuống 91,9%.

**Chỉ vào:** dòng tô hồng (bỏ cột tương quan làm kém đi).

## Slide 16 · 122 tham số, giả định sai rõ ràng, vẫn đúng gần 94% (50 giây)

**Nói:** Mô hình cuối dùng GaussianNB mặc định trên 30 cột gốc. Trên test đúng 93,9%, kiểm định chéo 94,1%, nên không overfit, đúng như dự đoán với chỉ 122 tham số. Mô hình bỏ sót 4 trên 42 ca ác tính và báo nhầm 3 trên 72 ca lành tính. Điểm đáng chú ý là cách mô hình sai: xác suất ác tính gán cho 4 ca bị bỏ sót là 0,0000, 0,0000, 0,0001 và 0,0989, tức sai mà rất tự tin. Lý do là các đặc trưng trùng thông tin như bán kính, chu vi, diện tích được nhân vào như những bằng chứng riêng biệt. Dù vậy AUC 0,988 là cao nhất trong ba mô hình: xác suất dùng để xếp hạng được, nhưng không nên đọc như xác suất thật.

**Chỉ vào:** bốn con số lớn, rồi thẻ "Sai mà rất tự tin".

**Chuyển:** Hai mô hình vừa rồi đều giả định dữ liệu có hình chuông. Mô hình cuối cùng không cần giả định đó. Mời bạn Phúc trình bày AdaBoost.

---

# 03 · ADABOOST · Huỳnh Hoàn Phúc

## Slide 17 · Nhiều câu hỏi đơn giản, câu sau sửa lỗi câu trước (50 giây)

**Nói:** Em xin trình bày AdaBoost. AdaBoost ghép nhiều bộ phân loại rất yếu gọi là stump: một cây quyết định chỉ hỏi đúng một câu, đặc trưng này có nhỏ hơn ngưỡng không. Hình bên phải là stump tốt nhất khi chỉ được hỏi một câu: `worst_radius` có nhỏ hơn hoặc bằng 16,795 không. Câu hỏi này đã đúng khoảng 90%, nhưng bỏ sót 27 trên 170 ca ác tính có kích thước nhỏ. Ý tưởng của AdaBoost là gắn cho mỗi khối u một quả cân. Khối u bị đoán sai thì quả cân nặng lên, nên câu hỏi tiếp theo buộc phải chú ý đến chúng. Cuối cùng mọi câu hỏi cùng bỏ phiếu, câu nào chính xác hơn thì phiếu to hơn.

**Chỉ vào:** hình quả cân bên trái, rồi hai nhánh của stump bên phải.

## Slide 18 · Bốn bước, lặp lại 100 lần, rồi bỏ phiếu (1 phút)

**Nói:** Thuật toán có bốn bước.
- Bước 1: mọi khối u có quả cân bằng nhau, 1 chia N.
- Bước 2: thử mọi đặc trưng và mọi ngưỡng, chọn stump có tổng quả cân của các mẫu bị đoán sai nhỏ nhất. Tổng đó là sai số ε.
- Bước 3: tính độ to phiếu α bằng một nửa ln của (1 trừ ε) chia ε. Nếu ε bằng 0,5, tức đoán bừa, thì α bằng 0; ε càng nhỏ thì α càng lớn.
- Bước 4: đổi quả cân. Mẫu đúng nhân e mũ trừ α nên nhẹ đi, mẫu sai nhân e mũ α nên nặng lên, rồi chia cho Z để tổng lại bằng 1.

Quay lại bước 2, lặp 100 lần. Cuối cùng 100 stump bỏ phiếu, mỗi phiếu nhân với α của nó, và lấy dấu của tổng.

**Chỉ vào:** vòng lặp trên hình, rồi lần lượt bốn công thức bên phải.

**Nếu bị hỏi** về α của scikit-learn: scikit-learn dùng α gấp đôi công thức này, nhưng kết quả phân loại không đổi.

## Slide 19 · Tính tay một vòng trên 10 khối u (50 giây)

**Nói:** Nhóm lấy 10 khối u để tính tay một vòng. Ban đầu mỗi khối nặng 0,1. Stump tốt nhất hỏi `worst_radius` có nhỏ hơn hoặc bằng 15,01 không, và sai 2 khối: một ca ác tính nhỏ 13,24 và một ca lành tính lớn 16,46. Vậy ε bằng 0,2, và α bằng ln 2, khoảng 0,69. Khi đổi quả cân, khối đúng nhân 0,5, khối sai nhân 2, rồi chia cho Z bằng 0,8. Kết quả: khối đúng còn 0,0625, khối sai lên 0,25, gấp 4 lần. Nhóm sai có tổng đúng bằng một nửa, nên với quả cân mới, stump vừa rồi chỉ như đoán bừa, và vòng sau buộc phải hỏi câu khác.

**Chỉ vào:** hai quả cân to ở 13,24 và 16,46, rồi thẻ "Cân bằng".

## Slide 20 · Một câu hỏi sai, cả hội đồng vẫn đúng (40 giây)

**Nói:** Đây là cách mô hình ra quyết định cho khối u số 2 của tập test, thật là ác tính. Bán kính lớn nhất 16,01, hơi nhỏ so với ca ác tính điển hình, nên câu 1, câu có phiếu to nhất với α 1,24, bầu lành tính và sai. Nhưng câu 2 hỏi độ lõm và câu 3 hỏi kết cấu đều bầu ác tính, cộng được 0,87 + 0,90 = 1,77, lớn hơn 1,24. Cộng đủ 100 câu, phía ác tính được 24,79, phía lành tính 12,64, nên mô hình đoán ác tính, và đúng. Mỗi câu hỏi yếu, nhưng chúng sửa lỗi cho nhau.

**Chỉ vào:** dấu X đỏ ở câu 1, rồi hai cột 24,79 và 12,64.

## Slide 21 · Chọn tham số bằng kiểm định chéo trên train (40 giây)

**Nói:** AdaBoost có hai tham số chính: số stump và learning_rate. Nhóm thử 8 mức số stump và 3 mức learning_rate, mỗi cặp đánh giá bằng kiểm định chéo 5 fold trên train. Accuracy tăng nhanh đến 25 stump, từ 90,3% lên 96,5%, và đạt đỉnh ở khoảng 100. Learning_rate nhỏ thì cần nhiều stump hơn: với 0,1, đến 400 stump vẫn còn tăng. Nhóm chọn 100 stump và learning_rate 1,0, với kiểm định chéo 98,0% và recall ác tính 95,9%. Tham số được chọn hoàn toàn trên train; tập test chỉ dùng một lần ở cuối.

## Slide 22 · 100 stump: báo nhầm ít nhất trong ba mô hình (50 giây)

**Nói:** Trên tập test AdaBoost đúng 95,6%, cao nhất trong ba mô hình. Mô hình bỏ sót 4 trên 42 ca ác tính, bằng Naive Bayes, nhưng chỉ báo nhầm 1 trên 72 ca lành tính; khi đoán ác tính thì đúng 97,4%. So với chỉ 1 stump, ghép 100 stump giảm bỏ sót từ 6 xuống 4 và báo nhầm từ 3 xuống 1. Hai lưu ý. Một, mô hình đúng 100% trên train nhưng 95,6% trên test, nên accuracy trên train không dùng để đánh giá. Kiểm định chéo cũng hơi lạc quan vì tham số được chọn trên chính các fold đó. Hai, nhóm tự viết lại đúng 4 bước, và kết quả trùng 100% dự đoán với scikit-learn.

**Chỉ vào:** bốn con số lớn, rồi bảng 1 stump và 100 stump.

## Slide 23 · Chọn đặc trưng bổ sung, dồn quả cân vào ca giáp ranh (40 giây)

**Nói:** Mở mô hình ra xem: 100 stump dùng 19 trên 30 đặc trưng. Đặc trưng quan trọng nhất là `worst_concave_points`, giống kết quả khám phá dữ liệu, nhưng chỉ 3 trên 10 đặc trưng đứng đầu trùng với top 10 của phần khám phá. Lý do: sau khi đã hỏi một câu về kích thước, các cột kích thước khác tương quan trên 0,9 nên không thêm thông tin, và quả cân đẩy mô hình sang kết cấu, `area_error`, độ trơn. Người ta hay lo AdaBoost nhạy với ngoại lai, nhưng ở đây thì không: ngoại lai chiếm 31% số mẫu nhưng chỉ giữ 26,1% trọng số. Quả cân dồn vào 20 mẫu sát ranh giới, giữ 63,2% trọng số.

**Chuyển:** Em xin mời bạn Sơn trình bày phần so sánh ba mô hình.

---

# 04 · SO SÁNH và 05 · KẾT LUẬN · Trần Quang Sơn

## Slide 24 · Trên tập test: AdaBoost cao nhất, nhưng chưa chắc hơn (1 phút)

**Nói:** Cả ba mô hình được đánh giá trên cùng 114 mẫu test.
- AdaBoost cao nhất về accuracy 95,6%, specificity và precision.
- GMM bỏ sót ít nhất, 3 ca, đổi lại báo nhầm nhiều nhất, 5 ca.
- Naive Bayes có AUC cao nhất, 0,988.

Nhưng khoảng tin cậy 95% của accuracy chồng lên nhau gần hết. Kiểm định McNemar so hai mô hình trên đúng những mẫu chúng bất đồng, và không cặp nào có p dưới 0,05. Mỗi mẫu test là 0,9 điểm phần trăm, mà ba mô hình chỉ chênh nhau 1 đến 3 mẫu: 114 mẫu quá ít để xếp hạng. Vì vậy nhóm nói "AdaBoost cao nhất trên tập test", không nói "AdaBoost tốt hơn hẳn".

**Chỉ vào:** dòng KTC 95%, rồi ba giá trị p.

## Slide 25 · Kiểm định chéo: AdaBoost thắng ở cả 5 fold (50 giây)

**Nói:** Vì tập test quá nhỏ, nhóm bổ sung kiểm định chéo 5 fold trên 455 mẫu train, dùng cùng 5 fold cho cả ba mô hình. AdaBoost cao nhất ở cả 5 fold, trung bình 98,0%, và ít lỗi nhất ở cả hai loại: bỏ sót 7 trên 170 và báo nhầm 2 trên 285. Thắng ở mọi fold nên khoảng cách này có vẻ là thật, dù điểm của AdaBoost hơi lạc quan. GMM và Naive Bayes ngang nhau về accuracy, nhưng GMM bỏ sót ít hơn, 11 so với 17, đổi lại báo nhầm gấp đôi. Một mô hình không dùng nhãn lại bỏ sót ít hơn mô hình có nhãn, vì cụm ác tính của GMM rất rộng nên ôm thêm các ca giáp ranh.

**Chỉ vào:** cột AdaBoost in đậm ở cả 5 fold.

## Slide 26 · Mỗi mô hình đánh đổi bỏ sót và báo nhầm khác nhau (40 giây)

**Nói:** Ma trận nhầm lẫn cho thấy cùng bức tranh đó: GMM bỏ sót ít nhất nhưng báo nhầm nhiều nhất, AdaBoost gần như không báo nhầm. Mẫu 84 là một ca ác tính chỉ GMM bắt được. Nhóm thử ghép ba mô hình bằng bỏ phiếu đa số, được 94,7%, bỏ sót 4, báo nhầm 2, không hơn AdaBoost một mình. Lý do là các lỗi bỏ sót trùng nhau, như slide sau.

## Slide 27 · Ba ca ác tính mà cả ba mô hình đều bỏ sót (40 giây)

**Nói:** Trong 114 mẫu test, 11 mẫu bị ít nhất một mô hình làm sai, và có 3 ca ác tính là mẫu 35, 53 và 65 bị cả ba mô hình bỏ sót. Đây là các khối u ác tính nhỏ: bán kính và diện tích gần trung vị lớp lành tính hơn là lớp ác tính; chỉ độ lõm, khoảng 0,14, nằm lưng chừng giữa hai lớp. Trên hình, ba ca này nằm lẫn giữa các khối u lành tính. Ba cách học hoàn toàn khác nhau mà cùng sai, nên giới hạn nằm ở dữ liệu chứ không ở thuật toán. Muốn giảm bỏ sót cần thêm thông tin, hoặc hạ ngưỡng và chấp nhận báo nhầm nhiều hơn.

**Chỉ vào:** ba ô vuông đánh dấu trên hình, rồi hai dòng trung vị trong bảng.

## Slide 28 · Cả ba xếp hạng rất tốt; khác nhau ở chỗ đặt ngưỡng (50 giây)

**Nói:** Accuracy chỉ nhìn ở ngưỡng 0,5, còn đường ROC nhìn mọi ngưỡng. Cả ba có AUC từ 0,979 đến 0,988: gần như mọi ca ác tính được chấm điểm cao hơn mọi ca lành tính. Vì vậy chênh lệch giữa các mô hình phần lớn nằm ở chỗ đặt ngưỡng. Vì bỏ sót nguy hiểm hơn báo nhầm, có thể hạ ngưỡng: ví dụ Naive Bayes bắt được 41 trên 42 ca ác tính nếu chấp nhận báo nhầm 9 trên 72. Nhưng ngưỡng phải chọn bằng kiểm định chéo trên train, không chọn trên test. Hình dưới: GMM và Naive Bayes đẩy gần hết mẫu về 0 hoặc 1, còn AdaBoost nén điểm quanh 0,5. Không mô hình nào cho xác suất đủ tin cậy để đọc trực tiếp.

**Chỉ vào:** góc trên bên trái của ROC (phóng to bên phải), rồi ba biểu đồ phân bố điểm.

## Slide 29 · Trả lời hai câu hỏi (50 giây)

**Nói:** Câu hỏi 1: không có nhãn, GMM vẫn tự tách được khoảng 93%, test 93,0%, kiểm định chéo 93,2%, và bỏ sót ít, vì lành và ác trùng với cấu trúc nổi bật nhất của dữ liệu. Nhưng cụm không phải lúc nào cũng là lớp. Câu hỏi 2: khi có nhãn, AdaBoost nhỉnh hơn Naive Bayes. AdaBoost cao nhất ở cả 5 fold, 98,0% so với 94,1%, bỏ sót 7 so với 17 trên 170 ca; nhưng trên test chưa khác biệt có ý nghĩa thống kê. Từ đó:
- dùng GMM khi chưa có nhãn và cần khám phá nhóm;
- dùng Naive Bayes khi cần nhanh, ít dữ liệu, dễ giải thích;
- dùng AdaBoost khi có nhãn và cần chính xác, ít báo nhầm.

Hạn chế của nhóm ghi ở dòng cuối: tập test chỉ 114 mẫu, kiểm định chéo của AdaBoost hơi lạc quan, BIC phụ thuộc cách khởi tạo, ngưỡng 0,5 chưa hiệu chỉnh xác suất, và mới thử trên một bộ dữ liệu.

## Slide 30 · Hỏi và đáp (15 giây)

**Nói:** Phần trình bày của nhóm em đến đây là hết. Notebook, kết quả và báo cáo đầy đủ ở đường dẫn GitHub trên màn hình. Em cảm ơn thầy và các bạn đã lắng nghe; nhóm em rất mong nhận được câu hỏi và góp ý.

---

# Câu hỏi thường gặp

Người phụ trách phần nào trả lời câu hỏi của phần đó; câu hỏi chung do Sơn trả lời. Kế hoạch nhóm dự kiến thầy có thể hỏi ba câu: vì sao GMM cần chuẩn hóa (câu 1), vì sao Naive Bayes vẫn tốt dù sai giả định (câu 11), AdaBoost khác Random Forest thế nào (câu 16). Ba câu này nên tập trả lời trước. Các câu trả lời lấy từ notebook, slide và mục "Câu hỏi thường gặp" trong `docs/hoc_thuat/`.

**Chung**

1. **Vì sao GMM dùng dữ liệu chuẩn hóa, còn hai mô hình kia dùng dữ liệu gốc?** GMM khởi tạo bằng K-Means, mà K-Means dựa trên khoảng cách. Trên dữ liệu gốc, hai cột diện tích `worst_area` và `mean_area` chiếm 99,2% tổng phương sai, nên K-Means gần như chỉ chia theo diện tích (ARI 0,475 so với 0,654 khi chuẩn hóa). Naive Bayes có μ, σ riêng cho từng cột, còn stump chỉ so một cột với một ngưỡng, nên không bị ảnh hưởng.
2. **Vì sao không bỏ ngoại lai?** Trong 171 ngoại lai theo IQR có 114 ca ác tính. Bỏ đi là bỏ chính các khối u ác tính to và điển hình.
3. **Tập test 114 mẫu có đủ không?** Không đủ để xếp hạng: McNemar không có cặp nào p < 0,05. Vì vậy nhóm bổ sung kiểm định chéo cùng 5 fold.
4. **Có nên hạ ngưỡng 0,5 không?** Có thể, vì bỏ sót nguy hiểm hơn báo nhầm. Nhưng hạ vừa phải thì chưa đủ: với 3 trong 4 ca Naive Bayes bỏ sót, xác suất ác tính gần bằng 0. Phải hạ rất thấp thì Naive Bayes mới bắt được 41/42 ca ác tính, đổi lại báo nhầm 9/72. Ngưỡng phải chọn bằng kiểm định chéo trên train, không chọn trên test.

**GMM (Sơn)**

5. **γ là gì, khác π thế nào?** γ là xác suất **một điểm** thuộc một cụm; mỗi hàng của bảng γ cộng lại bằng 1. Cộng γ theo cột ra Nₖ, số điểm "mềm" của cụm (ví dụ 4,566); chia cho N ra π, tỉ lệ của cả cụm.
6. **GMM là học không giám sát, sao lại tính được accuracy? Có phải gian lận không?** Không. Huấn luyện không dùng nhãn. Học xong, nhãn của tập train chỉ dùng cho đúng một việc là gọi cụm nào là "ác", cụm nào là "lành" (cụm 0: 269 lành / 13 ác; cụm 1: 157 ác / 16 lành). Sau đó mới tính accuracy trên tập test.
7. **EM có luôn tìm được nghiệm tốt nhất không?** Không. EM chỉ đảm bảo log-likelihood không giảm và hội tụ về một cực đại địa phương, nên phải chạy nhiều lần khởi tạo (`n_init` = 10).
8. **Log-likelihood của mô hình là 0,835, dương, có sai không?** Không. Đó là log-likelihood trung bình mỗi mẫu. Mật độ không phải xác suất nên có thể lớn hơn 1, và log của nó dương.
9. **Vì sao giữ 2 cụm khi BIC với khởi tạo kỹ lại ưa 3–4 cụm?** Mục tiêu là so với bài toán hai lớp. Kết luận chắc chắn là "full tốt hơn hẳn các kiểu khác"; còn "đúng 2 cụm" thì nhóm đã ghi là chưa vững.
10. **GMM liên quan gì đến Gaussian Naive Bayes?** Cả hai mô tả mỗi nhóm bằng hình chuông Gauss và dùng định lý Bayes để tính xác suất thuộc nhóm. Naive Bayes biết nhãn nên chỉ cần một bước M (tính trung bình, phương sai từng lớp); GMM không biết nhãn nên phải lặp E–M. Naive Bayes tương đương một GMM kiểu `diag` mà mỗi cụm được gán sẵn theo nhãn.

**Naive Bayes (Khoa)**

11. **Giả định độc lập sai như vậy sao vẫn đúng gần 94%?** Phân loại chỉ cần lớp đúng có posterior lớn nhất. Đếm trùng bằng chứng làm xác suất lệch về 0 hoặc 1, nhưng thường đẩy cả hai lớp theo cùng hướng, nên thứ tự ít bị đảo. Vi phạm giả định hại **xác suất** nhiều hơn hại **quyết định phân loại**.
12. **Vì sao bỏ cột tương quan lại làm mô hình kém đi?** Các cột bị bỏ như `worst_perimeter`, `worst_radius`, `worst_area` là những cột tách lớp tốt nhất. Mỗi lần chỉ dùng một cột: các cột bị bỏ đúng trung bình 86,5%, các cột giữ lại chỉ 72,3%. Thuật toán lọc giữ cột xuất hiện trước (`mean_radius`) và bỏ các cột sau dù chúng mạnh hơn.
13. **Naive Bayes sai mà tự tin là sao?** Các cột trùng thông tin (bán kính, chu vi, diện tích) bị nhân như những bằng chứng độc lập, nên posterior bị đẩy về gần 0 hoặc 1. AUC vẫn cao nhất, nên dùng để xếp hạng được.
14. **Vì sao Naive Bayes thua AdaBoost?** AdaBoost không giả định phân phối, và ranh giới ghép từ nhiều ngưỡng nên linh hoạt hơn (kiểm định chéo 98,0% so với 94,1%). Không nên trả lời "vì vi phạm giả định độc lập": bỏ cột tương quan không làm Naive Bayes tốt lên. Trên tập test, chênh lệch chưa có ý nghĩa thống kê (McNemar p = 0,625).

**AdaBoost (Phúc)**

15. **AdaBoost có overfit không?** Đúng 100% trên train nhưng 95,6% trên test, thấp hơn kiểm định chéo khoảng 2,4 điểm, tương đương khoảng 3 mẫu. Kiểm định chéo hơi lạc quan vì tham số được chọn trên chính các fold đó. Tăng lên 200 hay 400 stump thì kiểm định chéo giảm nhẹ, nên không phải càng nhiều stump càng tốt.
16. **AdaBoost khác Random Forest thế nào?** Random Forest (bagging) trồng nhiều cây sâu, độc lập, song song, bỏ phiếu đều nhau, chủ yếu giảm phương sai. AdaBoost (boosting) trồng cây nông, thường là stump, nối tiếp nhau: cây sau sửa lỗi cây trước, bỏ phiếu theo α, chủ yếu giảm độ chệch. Vì nối tiếp nên AdaBoost không chạy song song được như Random Forest.
17. **Vì sao chỉ cần stump tốt hơn đoán bừa?** Mỗi vòng có ε < 0,5 thì α > 0 và Z < 1. Sai số trên train bị chặn bởi tích các Z, nên giảm theo hàm mũ khi số vòng tăng.
18. **AdaBoost có nhạy với ngoại lai không?** Ở dữ liệu này thì không: ngoại lai là khối u ác tính to và điển hình, đoán đúng ngay nên nhẹ dần (31% số mẫu, 26,1% trọng số). Quả cân dồn vào các mẫu sát ranh giới.
