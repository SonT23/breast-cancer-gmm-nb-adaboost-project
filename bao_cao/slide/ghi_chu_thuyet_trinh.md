# Ghi chú người trình bày

Lời nói gợi ý cho từng slide của file `slide.html` (cùng nội dung với bản PDF).
Phân công gợi ý: mở đầu, GMM, so sánh và kết luận: Trần Quang Sơn; Gaussian Naive Bayes: Đoàn Nguyễn Đăng Khoa; AdaBoost: Huỳnh Hoàn Phúc.

## 1. So sánh GMM, Gaussian Naive Bayes và AdaBoost

Người trình bày phần mở đầu (đề xuất: Sơn). Chào thầy và các bạn. Nhóm em trình bày đề tài so sánh ba thuật toán: GMM thuộc học không giám sát, Gaussian Naive Bayes và AdaBoost thuộc học có giám sát, trên cùng bộ dữ liệu ung thư vú Wisconsin. Bài gồm 5 phần: bài toán và dữ liệu, ba thuật toán (mỗi bạn phụ trách một thuật toán sẽ trình bày phần của mình), so sánh, và kết luận.

## 2. Bỏ sót một khối u ác tính nguy hiểm hơn nhiều so với báo nhầm một khối u lành tính.

Ung thư vú là ung thư phổ biến nhất ở nữ giới. Hai loại lỗi có hậu quả rất khác nhau: bỏ sót một ca ác tính thì người bệnh bị chậm điều trị, còn báo nhầm một ca lành tính chủ yếu dẫn tới xét nghiệm thêm. Dữ liệu có 37% ca ác tính, nên một mô hình luôn đoán "lành tính" đã đạt accuracy khoảng 63%. Vì vậy ở mọi slide kết quả, nhóm báo cáo kèm recall lớp ác tính và số ca bị bỏ sót.

## 3. Hai câu hỏi, ba thuật toán

Học phần có cả học có giám sát và không giám sát, nên nhóm đặt hai câu hỏi. Câu 1: nếu không có nhãn, máy tự tách được khối u lành và ác đến đâu; thuật toán trả lời là GMM. Câu 2: khi có nhãn, một mô hình xác suất đơn giản (Naive Bayes) hay một mô hình ghép nhiều quy tắc yếu (AdaBoost) chẩn đoán tốt hơn. GMM và Naive Bayes đều dùng phân phối Gauss, nên so sánh hai thuật toán này cho thấy vai trò của nhãn; AdaBoost là cách tiếp cận hoàn toàn khác.

## 4. Breast Cancer Wisconsin: 569 khối u, 30 đặc trưng

Mỗi khối u là một ảnh chụp tế bào lấy bằng kim nhỏ. Trên ảnh, đường viền từng nhân tế bào được đo 10 đại lượng như bán kính, kết cấu, chu vi, diện tích, độ lõm. Mỗi đại lượng tóm tắt 3 cách: trung bình (mean), sai số chuẩn (error) và trung bình 3 giá trị lớn nhất (worst), thành 30 đặc trưng. Nhãn 0 là ác tính, 1 là lành tính. Ở hình, khối u ác tính có nhân to hơn và lõm nhiều hơn. Hai điều cần nhớ cho phần sau: nhiều đặc trưng lệch phải, nên giả định Gauss chỉ đúng gần đúng; và các đặc trưng tương quan rất mạnh, nên giả định độc lập của Naive Bayes bị vi phạm rõ.

## 5. Một quy trình dùng chung cho cả ba thuật toán

Trước khi xử lý, nhóm kiểm tra dữ liệu: không có giá trị thiếu, không có dòng trùng, và 13 khối u có độ lõm bằng 0 đều là lành tính, tức đường viền trơn, là số đo thật. Theo quy tắc IQR có 171 mẫu ngoại lai, nhưng 114 mẫu là ác tính, chiếm 54% số ca ác tính; bỏ chúng đi là bỏ chính thông tin cần học, nên nhóm giữ toàn bộ. Dữ liệu được chia đúng một lần, có phân tầng, nên cả ba thuật toán được đánh giá trên cùng 114 mẫu test. Tham số được chọn bằng kiểm định chéo 5 fold trên tập train; tập test chỉ dùng một lần ở bước cuối. GMM dùng dữ liệu chuẩn hóa vì bước khởi tạo bằng K-Means phụ thuộc thang đo.

## 6. GMM: tự chia nhóm khi không có nhãn, và chia “mềm”

Người trình bày phần GMM (đề xuất: Sơn). Mục đích của GMM: khi không có nhãn, tự tìm các nhóm ẩn trong dữ liệu, và không chỉ nói mỗi khối u thuộc nhóm nào mà còn nói thuộc với xác suất bao nhiêu. Bên trong có hai phần: mô hình, coi mỗi nhóm là một hình chuông Gauss có tỉ lệ, tâm và hình dạng riêng; và cách học là thuật toán EM, lặp giữa đoán nhóm và tính lại tham số. Thuật toán gần nhất là K-Means. K-Means gán cứng: mỗi điểm thuộc đúng một cụm, cụm có tâm gần nhất. GMM gán mềm: ở hình, cùng hai tâm 3 và 6, K-Means chỉ nói điểm 5,5 thuộc cụm 2, còn GMM nói 32% thuộc cụm 1 và 68% thuộc cụm 2, nên biết được điểm nào đang lưỡng lự. Ngoài ra cụm của K-Means là hình cầu, của GMM là elip với hình dạng riêng; K-Means làm nhỏ tổng bình phương khoảng cách tới tâm, GMM làm lớn log-likelihood; và số cụm của GMM chọn được bằng BIC. Có thể xem K-Means là trường hợp riêng của GMM, khi mọi cụm là hình cầu cùng cỡ và độ rộng tiến về 0. Trong bài, GMM còn dùng kết quả K-Means làm điểm xuất phát.

## 7. Dữ liệu là hỗn hợp của nhiều phân phối Gauss

GMM giả định dữ liệu sinh ra từ K nhóm ẩn, mỗi nhóm là một phân phối Gauss. Công thức bên phải là một hình chuông: μ là vị trí đỉnh, σ là độ rộng, còn hệ số 1 chia căn 2π nhân σ giữ diện tích dưới chuông bằng 1, nên chuông càng rộng thì càng thấp. Ở 30 chiều, σ được thay bằng ma trận hiệp phương sai Σ, và hình chuông thành một elip. Mật độ của một điểm là tổng có trọng số của K hình chuông, trọng số π là tỉ lệ của cụm. Hình bên trái là ví dụ 10 điểm nhóm dùng để tính tay. Hình bên phải là dữ liệu thật: chỉ với đặc trưng worst_concave_points, phân bố đã có hai "ngọn đồi" chồng lên nhau, và GMM tìm được hai cụm với tỉ lệ 0,62 và 0,38, rất gần tỉ lệ lành và ác thật, dù không nhìn thấy nhãn.

## 8. Thuật toán EM: đoán nhóm, rồi cập nhật tham số

Không có nhãn nên không tính trực tiếp được trung bình của từng nhóm. EM giải bằng cách lặp hai bước. Bước E: với tham số đang có, tính xác suất gamma để mỗi điểm thuộc mỗi cụm, đây là định lý Bayes. Bước M: coi gamma là "phần" của điểm thuộc cụm, rồi tính lại tỉ lệ, tâm và hiệp phương sai bằng trung bình có trọng số. Hình là ví dụ 10 điểm: từ khởi tạo, sau một vòng hai hình chuông đã dịch về hai nhóm điểm, vài vòng sau thì hội tụ. Ví dụ tự viết này cho kết quả trùng với scikit-learn. Lưu ý: EM chỉ đảm bảo tới cực đại địa phương, nên phải chạy nhiều lần khởi tạo.

## 9. Chọn kiểu hiệp phương sai và số cụm

Tham số covariance_type quyết định hình dạng cụm. Spherical là hình cầu, diag là elip nằm dọc theo trục, tied là elip xoay nhưng mọi cụm cùng hình dạng, full là mỗi cụm một elip xoay riêng. Kích thước và độ lõm tương quan mạnh nên mỗi lớp có dạng elip nghiêng: cụm càng linh hoạt thì càng khớp nhãn, ARI tăng từ 0,573 lên 0,760, còn K-Means chỉ 0,654. ARI chỉ dùng nhãn để đánh giá sau. Để chọn mà không cần nhãn, nhóm dùng BIC: full có BIC thấp nhất. Khi tăng từ 1 lên 2 cụm, phần khớp dữ liệu giảm 7 063 trong khi phạt chỉ tăng 3 035. Nhưng nếu chạy EM kỹ hơn với 20 khởi tạo ngẫu nhiên thì 3 và 4 cụm lại có BIC thấp hơn, nên nhóm giữ 2 cụm vì mục tiêu là so sánh với bài toán hai lớp. Hình bên phải: elip ác tính rộng, elip lành tính gọn.

## 10. Không dùng nhãn mà vẫn đúng 93%

Sau khi huấn luyện, mỗi cụm được đặt tên theo nhãn chiếm đa số trong cụm trên tập train; nhãn chỉ dùng cho đúng việc đặt tên này. GMM đạt accuracy 93% và chỉ bỏ sót 3 trên 42 ca ác tính, vì ranh giới lành – ác trùng với cấu trúc nổi bật nhất của dữ liệu: khối u to, lõm nhiều so với khối u nhỏ, trơn. Nhưng có hai điểm cần cẩn thận. Một, cụm không phải là lớp: GMM tối ưu mức khớp với dữ liệu chứ không tối ưu mức khớp với nhãn; ở hình, nghiệm có log-likelihood cao nhất lại khớp nhãn kém hơn nghiệm nhóm dùng. Hai, xác suất ở 30 chiều quá tự tin vì mật độ là tích của nhiều thừa số, nên không đọc trực tiếp xác suất này được.

## 11. Định lý Bayes: prior quan trọng không kém bằng chứng

Người trình bày phần Naive Bayes (đề xuất: Khoa). Định lý Bayes cho phép tính xác suất của lớp khi đã thấy dữ liệu, từ những thứ dễ ước lượng hơn: tỉ lệ của lớp và khả năng thấy dữ liệu đó nếu mẫu thuộc lớp. Ví dụ xét nghiệm cho thấy trực giác dễ sai: nhiều người đoán 90%, nhưng đáp án chỉ 9,2% vì bệnh rất hiếm. Bài học: xác suất ban đầu quan trọng không kém bằng chứng. Trong bài toán của nhóm, prior là tỉ lệ ác tính 37,4% trên tập train.

## 12. Mỗi lớp: tính trung bình μ, độ lệch chuẩn σ, rồi vẽ chuông

Slide này cho thấy huấn luyện Gaussian Naive Bayes thật ra chỉ là tính trung bình và độ lệch chuẩn của từng lớp. Bảng bên trái là 10 khối u lấy làm ví dụ: 5 ác tính và 5 lành tính đầu tiên trong tập train, với đặc trưng mean_concave_points. Với lớp ác tính, trung bình là tổng năm giá trị chia 5: 0,4456 chia 5 bằng 0,0891. Độ lệch chuẩn là căn bậc hai của trung bình các bình phương khoảng cách tới trung bình, bằng 0,0229. Lớp lành tính có trung bình 0,0215 và độ lệch chuẩn 0,0170. GaussianNB chia cho N chứ không phải N trừ 1. Hai số này được đặt vào hàm Gauss: μ là vị trí đỉnh chuông, σ là độ rộng; σ càng lớn thì chuông càng rộng và càng thấp. Hình bên phải là mô hình thật, làm đúng như vậy nhưng trên cả tập train: lớp lành tính có 285 khối u, tâm 0,025, độ lệch chuẩn 0,015, nên chuông hẹp và cao; lớp ác tính có 170 khối u, tâm 0,088, độ lệch chuẩn 0,034, nên chuông rộng và thấp. Các số này được dùng lại ở slide tính tay. Với 30 đặc trưng, việc này lặp lại cho từng cột trong từng lớp, tổng cộng 120 con số. So với GMM: cũng là các hình chuông, nhưng đã biết nhãn nên tính thẳng trung bình và phương sai của từng lớp, không cần EM.

## 13. Giả định “ngây thơ”: các đặc trưng độc lập khi đã biết lớp

Bộ phân loại Bayes chọn lớp có xác suất hậu nghiệm lớn nhất. Khó khăn là x có 30 chiều: ước lượng trực tiếp một phân phối 30 chiều cho mỗi lớp cần rất nhiều dữ liệu. Naive Bayes giả định các đặc trưng độc lập khi đã biết lớp, nên chỉ cần nhân 30 xác suất một chiều. Bản Gaussian giả định thêm mỗi xác suất một chiều là một hình chuông. Trong thực tế nhóm tính trên logarit để tránh nhân nhiều số rất nhỏ. Vì mỗi lớp có phương sai riêng nên ranh giới là đường cong, như ở hình. Và vì không có hiệp phương sai, các elip mô tả mỗi lớp luôn nằm dọc theo trục.

## 14. Tính tay trên mẫu test số 11 (thật là ác tính)

Để thấy mô hình làm gì, nhóm tính tay trên một mẫu thật, chỉ với hai đặc trưng. Bước 1: prior là tỉ lệ mỗi lớp trên tập train. Bước 2: với mỗi đặc trưng, lấy trung bình và phương sai của lớp, rồi tính mật độ Gauss tại giá trị của mẫu. Bán kính 14,45 nằm giữa hai lớp nên hai mật độ gần bằng nhau. Độ lõm 0,0598 gần lớp ác hơn nhiều, mật độ gấp 4,2 lần. Bước 3: nhân prior với các mật độ, rồi chia cho tổng để ra posterior: 0,690 cho ác tính. Mẫu này thật sự là ác tính nên mô hình đoán đúng. Lưu ý mật độ có thể lớn hơn 1, ví dụ 8,359, vì đó là mật độ chứ không phải xác suất.

## 15. Giả định bị vi phạm, nhưng “sửa” không giúp nhiều

Nhóm kiểm tra ba câu hỏi bằng kiểm định chéo trên tập train. Một, giả định Gauss: lấy log1p làm phân phối cân đối hơn, accuracy tăng từ 94,1 lên 95,2%, nhưng mức tăng nhỏ hơn độ dao động giữa các fold, và trên test cho cùng dự đoán, nên mô hình cuối không dùng log1p. Hai, giả định độc lập: bỏ 9 cột để không còn cặp nào tương quan trên 0,9 thì accuracy lại giảm xuống 91,4%, vì các cột bị bỏ như worst_perimeter, worst_radius, worst_area là những cột tách lớp tốt nhất. Đây đúng là kết luận của Domingos và Pazzani: Naive Bayes vẫn phân loại tốt dù giả định sai. Hệ quả rõ nhất của vi phạm là xác suất bị đẩy về gần 0 hoặc 1. Ba, bỏ ngoại lai: recall ác tính tăng từ 90,0 lên 97,1% nhưng recall lành tính giảm từ 96,5 xuống 91,9%.

## 16. 122 tham số, giả định sai rõ ràng, vẫn đúng gần 94%

Mô hình cuối dùng GaussianNB với tham số mặc định trên 30 cột gốc, cùng dữ liệu với GMM và AdaBoost. Trên test: đúng 93,9%, bỏ sót 4 trên 42 ca ác tính, báo nhầm 3 trên 72 ca lành tính. Điểm CV gần điểm test nên mô hình không overfit, đúng như dự đoán với chỉ 122 tham số. Điểm đáng chú ý là cách mô hình sai: ba trong bốn ca bị bỏ sót được gán xác suất ác tính gần bằng 0. Lý do là các đặc trưng trùng thông tin như bán kính, chu vi, diện tích được nhân vào như những bằng chứng riêng biệt, nên posterior bị đẩy về 0 hoặc 1. Dù vậy AUC 0,988 là cao nhất trong ba mô hình: xác suất dùng để xếp hạng được, nhưng không nên đọc như xác suất thật.

## 17. Nhiều câu hỏi đơn giản, câu sau sửa lỗi câu trước

Người trình bày phần AdaBoost (đề xuất: Phúc). Khác hai mô hình trước, AdaBoost không giả định dữ liệu có dạng phân phối nào. Nó ghép nhiều bộ phân loại rất yếu, ở đây là stump, tức cây quyết định chỉ hỏi đúng một câu: đặc trưng này có nhỏ hơn ngưỡng không. Hình bên phải là stump tốt nhất khi chỉ được hỏi một câu: bán kính lớn nhất có nhỏ hơn hoặc bằng 16,795 không. Câu hỏi này đã đúng khoảng 90%, nhưng bỏ sót 27 ca ác tính có kích thước nhỏ. Ý tưởng của AdaBoost: gắn cho mỗi khối u một quả cân. Khối u bị đoán sai thì quả cân nặng lên, nên câu hỏi tiếp theo buộc phải chú ý đến chúng. Cuối cùng mọi câu hỏi cùng bỏ phiếu, câu nào chính xác hơn thì phiếu to hơn.

## 18. Bốn bước, lặp lại 100 lần, rồi bỏ phiếu

Bước 1: mọi khối u có quả cân bằng nhau, 1 chia N. Bước 2: thử mọi đặc trưng và mọi ngưỡng, chọn stump có tổng quả cân của các mẫu bị đoán sai nhỏ nhất; tổng đó là sai số epsilon. Bước 3: tính độ to phiếu alpha. Nếu epsilon bằng 0,5, tức đoán bừa, thì alpha bằng 0. Epsilon càng nhỏ thì alpha càng lớn. Bước 4: đổi quả cân. Vì nhãn y và câu trả lời h đều mã hóa thành trừ 1 và cộng 1, tích y nhân h bằng cộng 1 khi đoán đúng và trừ 1 khi đoán sai. Nên mẫu đúng được nhân với e mũ trừ alpha, nhẹ đi; mẫu sai được nhân với e mũ alpha, nặng lên; rồi chia cho Z để tổng quả cân lại bằng 1. Quay lại bước 2, lặp 100 lần. Cuối cùng 100 stump bỏ phiếu, mỗi phiếu nhân với alpha của nó. scikit-learn dùng alpha gấp đôi công thức này nhưng kết quả phân loại không đổi.

## 19. Tính tay một vòng trên 10 khối u

Nhóm lấy 10 khối u từ tập train để tính tay một vòng. Ban đầu mỗi khối nặng 0,1. Stump tốt nhất hỏi bán kính lớn nhất có nhỏ hơn hoặc bằng 15,01 không, và sai 2 khối: một ca ác tính nhỏ và một ca lành tính lớn. Không ngưỡng nào tách hoàn hảo vì hai mẫu này nằm ở vùng chồng lấn. Sai số epsilon là tổng quả cân của 2 khối sai, bằng 0,2. Độ to phiếu alpha bằng ln 2, khoảng 0,69. Khi đổi quả cân, khối đúng nhân e mũ trừ alpha, tức 0,5; khối sai nhân e mũ alpha, tức 2; rồi chia cho tổng Z bằng 0,8. Kết quả: khối sai nặng gấp 4 lần khối đúng, và tổng quả cân của nhóm sai đúng bằng một nửa. Tức là với quả cân mới, stump cũ chỉ còn như đoán bừa, nên vòng sau phải tìm câu hỏi khác. Stump của scikit-learn trên đúng 10 mẫu này chọn cùng ngưỡng.

## 20. Một câu hỏi sai, cả hội đồng vẫn đúng

Đây là cách mô hình đã huấn luyện ra quyết định cho một mẫu thật trong tập test: khối u số 2, thật là ác tính. Bán kính lớn nhất 16,01, hơi nhỏ so với ca ác tính điển hình, nên câu hỏi đầu tiên, câu có phiếu to nhất, bầu lành tính và sai. Nhưng câu 2 hỏi về độ lõm và câu 3 hỏi về kết cấu đều bầu ác tính; chỉ riêng hai câu này đã cộng được 1,77, lớn hơn 1,24 của câu 1. Cộng đủ 100 câu, phía ác tính được 24,79, phía lành tính 12,64, nên mô hình đoán ác tính, đúng. Đây là ý chính của AdaBoost: mỗi câu hỏi yếu, nhưng chúng sửa lỗi cho nhau.

## 21. Chọn tham số bằng kiểm định chéo trên train

AdaBoost có hai tham số chính: số stump và learning_rate, tức hệ số nhân vào alpha của mỗi stump. Nhóm thử 8 mức số stump và 3 mức learning_rate, mỗi cặp đánh giá bằng kiểm định chéo 5 fold trên tập train. Accuracy tăng nhanh nhất trong khoảng 1 đến 25 stump, đạt đỉnh ở khoảng 100. Với learning_rate nhỏ, mỗi stump đóng góp ít nên cần nhiều stump hơn mới đạt cùng mức. Cặp tốt nhất là 100 stump với learning_rate 1,0. Vài cặp đứng sau chỉ kém 0,2 đến 0,7 điểm, nhỏ hơn độ dao động giữa các fold, nên thật ra các cặp tốt nhất gần như ngang nhau. Quan trọng: tham số được chọn hoàn toàn trên tập train; tập test chỉ dùng một lần ở cuối.

## 22. 100 stump: báo nhầm ít nhất trong ba mô hình

Mô hình cuối: 100 stump, learning_rate 1,0. Trên tập test đúng 95,6%, cao nhất trong ba mô hình; bỏ sót 4 trên 42 ca ác tính, bằng Naive Bayes, nhưng chỉ báo nhầm 1 trên 72 ca lành tính. So với chỉ 1 stump, ghép 100 stump giảm bỏ sót từ 6 xuống 4 và báo nhầm từ 3 xuống 1. Hai lưu ý. Một, mô hình đúng 100% trên tập train nhưng 95,6% trên test, nên accuracy trên train không dùng để đánh giá. Test thấp hơn CV 2,4 điểm, tương đương khoảng 3 mẫu; CV hơi lạc quan vì tham số được chọn trên chính các fold đó. Hai, nhóm tự viết lại thuật toán theo đúng 4 bước, và kết quả trùng 100% dự đoán với thư viện; alpha của scikit-learn gấp đôi công thức nhưng kết quả phân loại không đổi.

## 23. Chọn đặc trưng bổ sung, dồn quả cân vào ca giáp ranh

Mở mô hình ra xem: 100 stump dùng 19 trên 30 đặc trưng. Đặc trưng quan trọng nhất là worst_concave_points, giống kết quả EDA. Nhưng chỉ 3 trên 10 đặc trưng trùng với top 10 của EDA. Lý do: sau khi đã hỏi một câu về kích thước, các đặc trưng kích thước khác tương quan trên 0,9 nên không mang thêm thông tin; quả cân đẩy mô hình sang các đặc trưng bổ sung như kết cấu, area_error, độ trơn. Về quả cân: người ta hay lo AdaBoost nhạy với ngoại lai. Ở bộ dữ liệu này thì không: ngoại lai chủ yếu là khối u ác tính rất to và rất điển hình, được đoán đúng ngay từ đầu nên nhẹ dần. Quả cân dồn vào các mẫu sát ranh giới giữa hai lớp. Đây cũng là lý do giữ nguyên ngoại lai là đúng với AdaBoost.

## 24. Trên tập test: AdaBoost cao nhất, nhưng chưa chắc hơn

Người trình bày phần so sánh (đề xuất: Sơn). Cả ba mô hình dùng cùng tập test 114 mẫu. AdaBoost cao nhất về accuracy, specificity và precision. GMM bỏ sót ít nhất, 3 ca, đổi lại báo nhầm nhiều nhất, 5 ca. Naive Bayes có AUC cao nhất. Mỗi mô hình đứng ở một điểm cân bằng khác nhau giữa bỏ sót và báo nhầm. Nhưng khoảng tin cậy 95% của accuracy chồng lên nhau gần hết. Kiểm định McNemar so sánh hai mô hình trên đúng những mẫu mà chúng bất đồng; ví dụ AdaBoost và GMM chỉ bất đồng ở 7 mẫu. Không cặp nào có p dưới 0,05. Vì vậy nhóm nói "AdaBoost cao nhất trên tập test", không nói "AdaBoost tốt hơn hẳn". Slide sau bổ sung bằng kiểm định chéo.

## 25. Kiểm định chéo: AdaBoost thắng ở cả 5 fold

Vì tập test quá nhỏ, nhóm bổ sung bằng kiểm định chéo 5 fold trên 455 mẫu train, dùng cùng 5 fold cho cả ba mô hình. AdaBoost cao nhất ở cả 5 fold, trung bình 98,0%, và ít lỗi nhất ở cả hai loại: chỉ bỏ sót 7 trên 170 ca ác tính và báo nhầm 2 trên 285 ca lành tính. Vì thắng ở mọi fold, khoảng cách này có vẻ là thật, dù điểm CV của AdaBoost hơi lạc quan vì tham số được chọn trên chính các fold này. GMM và Naive Bayes ngang nhau về accuracy: Naive Bayes hơn ở 2 fold, GMM hơn ở 1 fold, hòa 2 fold. Nhưng GMM bắt ca ác tính tốt hơn: bỏ sót 11 so với 17, đổi lại báo nhầm gấp đôi. Một mô hình không dùng nhãn lại bỏ sót ít hơn mô hình có nhãn, vì cụm ác tính của GMM rất rộng nên ôm thêm các ca giáp ranh.

## 26. Mỗi mô hình đánh đổi bỏ sót và báo nhầm khác nhau

Ma trận nhầm lẫn cho thấy cùng một bức tranh: mỗi mô hình đứng ở một điểm cân bằng khác nhau. GMM bỏ sót ít nhất, chỉ 3 ca, nhưng báo nhầm 5 ca lành tính. AdaBoost gần như không báo nhầm, chỉ 1 ca. Mẫu 84 là một khối u ác tính bị Naive Bayes và AdaBoost bỏ sót nhưng GMM bắt được; đó là lý do GMM bỏ sót ít hơn 1 ca. Nhóm thử ghép ba mô hình bằng bỏ phiếu đa số: được 94,7%, bỏ sót 4, báo nhầm 2, không hơn AdaBoost một mình. Lý do là các lỗi bỏ sót trùng nhau: có 3 ca mà cả ba mô hình đều sai, như slide sau.

## 27. Ba ca ác tính mà cả ba mô hình đều bỏ sót

Trong 114 mẫu test, 11 mẫu bị ít nhất một mô hình làm sai, và 3 ca ác tính, mẫu 35, 53 và 65, bị cả ba mô hình bỏ sót. Đây là các khối u ác tính nhỏ: bán kính và diện tích gần trung vị của lớp lành tính hơn là của lớp ác tính. Chỉ có độ lõm, khoảng 0,14, nằm lưng chừng giữa hai lớp. Trên hình, ba ca này nằm lẫn giữa các khối u lành tính. Ba thuật toán học theo ba cách hoàn toàn khác nhau mà cùng sai, nghĩa là với 30 đặc trưng này, các ca đó thật sự trông giống lành tính. Muốn giảm bỏ sót cần thêm thông tin, ví dụ đặc trưng khác hoặc ảnh gốc, hoặc hạ ngưỡng và chấp nhận báo nhầm nhiều hơn.

## 28. Cả ba xếp hạng rất tốt; khác nhau ở chỗ đặt ngưỡng

Accuracy chỉ nhìn ở ngưỡng 0,5. Đường ROC nhìn mọi ngưỡng. Cả ba mô hình có AUC từ 0,979 đến 0,988, tức gần như mọi ca ác tính được chấm điểm cao hơn mọi ca lành tính. Naive Bayes có AUC cao nhất dù accuracy ở ngưỡng 0,5 thấp hơn AdaBoost, nên chênh lệch giữa các mô hình phần lớn nằm ở chỗ đặt ngưỡng. Trong chẩn đoán, bỏ sót nguy hiểm hơn báo nhầm, nên ngưỡng thấp hơn 0,5 có thể hợp lý: ví dụ Naive Bayes bắt được 41 trên 42 ca ác tính nếu chấp nhận báo nhầm 9 trên 72. Nhưng ngưỡng phải chọn bằng kiểm định chéo trên train, không chọn trên test. Hình dưới: GMM và Naive Bayes đẩy gần như mọi mẫu về 0 hoặc 1; AdaBoost thì nén điểm quanh 0,5. Vì vậy không mô hình nào cho xác suất đủ tin cậy để đọc trực tiếp; nếu dùng thật cần hiệu chỉnh xác suất.

## 29. Trả lời hai câu hỏi

Câu hỏi 1: không có nhãn, GMM vẫn tự tách được khoảng 93%, ngang Naive Bayes về accuracy và bỏ sót ít hơn, vì ranh giới lành và ác trùng với cấu trúc nổi bật nhất của dữ liệu: khối u to, lõm nhiều so với khối u nhỏ, trơn. Nhưng điều này không phải lúc nào cũng đúng: cách chia khớp dữ liệu nhất không nhất thiết là cách chia theo lớp. Câu hỏi 2: khi có nhãn, AdaBoost nhỉnh hơn Naive Bayes trong kiểm định chéo, cao nhất ở cả 5 fold. Trên tập test chưa đủ bằng chứng thống kê. AdaBoost không cần giả định phân phối và ranh giới ghép từ nhiều ngưỡng nên linh hoạt hơn. Lưu ý: bỏ cột tương quan không giúp Naive Bayes, nên không thể nói vi phạm giả định độc lập là nguyên nhân chính khiến Naive Bayes kém hơn; hệ quả rõ nhất của vi phạm đó là xác suất quá tự tin. Cuối cùng, ba ca ác tính nhỏ bị cả ba mô hình bỏ sót: giới hạn nằm ở dữ liệu nhiều hơn ở thuật toán. Hạn chế của nghiên cứu ghi ở dòng cuối.

## 30. Hỏi và đáp

Cảm ơn thầy và các bạn đã lắng nghe. Một số câu hỏi có thể gặp và ý trả lời ngắn. Vì sao GMM dùng dữ liệu chuẩn hóa còn hai mô hình kia dùng dữ liệu gốc: GMM khởi tạo bằng K-Means, mà K-Means dựa trên khoảng cách: trên dữ liệu gốc, hai cột diện tích worst_area và mean_area chiếm 99,2% tổng phương sai nên K-Means gần như chỉ chia theo diện tích; Naive Bayes có trung bình, phương sai riêng cho từng cột, còn stump chỉ so một cột với ngưỡng, nên không bị ảnh hưởng. Vì sao không bỏ ngoại lai: phần lớn ngoại lai là khối u ác tính to thật, bỏ đi là bỏ hơn một nửa số ca ác tính. Có nên hạ ngưỡng không: có thể, vì bỏ sót nguy hiểm hơn báo nhầm, nhưng ngưỡng phải chọn bằng kiểm định chéo trên train. Con số trên các nhãn là accuracy trên tập test.
