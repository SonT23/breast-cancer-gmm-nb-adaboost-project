# Mục lục các notebook

Mục lục của 6 notebook trong project, lấy đúng theo tiêu đề trong từng notebook. Notebook chỉ gồm đề mục và code (kèm kết quả chạy); lý thuyết, nhận xét và kết luận nằm trong báo cáo.

Mục có ghi *(ô code)* là mục con không có tiêu đề markdown riêng: tiêu đề của nó là dòng chú thích `#` ở đầu ô code, nên không hiện trong khung Outline của VS Code hay Jupyter. Muốn tìm thì dùng Ctrl+F với số mục, ví dụ `# 6.1.`.

| Notebook | Nội dung | Số ô |
|---|---|---|
| [00 · Xử lý dữ liệu](#nb00) | Xử lý dữ liệu: nạp, làm sạch, khám phá, chia train/test dùng chung | 53 |
| [01 · GMM](#nb01) | Gaussian Mixture Model (không giám sát) | 28 |
| [02 · Gaussian Naive Bayes](#nb02) | Gaussian Naive Bayes (có giám sát) | 20 |
| [03 · AdaBoost](#nb03) | AdaBoost (có giám sát) | 22 |
| [04 · So sánh](#nb04) | So sánh 3 thuật toán: tập test, kiểm định McNemar, cross-validation cùng fold, ca khó, ROC | 18 |
| [Notebook chung](#nbchung) | Ghép 5 notebook trên thành một file | 142 |

---

<a id="nb00"></a>

## 00 – Xử lý dữ liệu: Breast Cancer Wisconsin

File: [00_xu_ly_du_lieu/00_xu_ly_du_lieu.ipynb](../00_xu_ly_du_lieu/00_xu_ly_du_lieu.ipynb) · 53 ô

- **0. Import thư viện**
- **1. Nạp và kiểm tra dữ liệu**
  - 1.1. Nạp dữ liệu
  - 1.2. Ý nghĩa các cột
  - 1.3. Kiểu dữ liệu và kích thước
  - 1.4. Miền giá trị hợp lệ
  - 1.5. Kiểm tra logic: `worst_` phải lớn hơn hoặc bằng `mean_`
  - 1.6. Kiểm tra công thức hình học
- **2. Làm sạch dữ liệu**
  - 2.1. Giá trị thiếu
  - 2.2. Dữ liệu trùng lặp
  - 2.3. Phân bố các lớp
- **3. Phát hiện ngoại lai (IQR)**
  - 3.1. Đếm ngoại lai IQR của từng đặc trưng
  - 3.2. Boxplot 4 đặc trưng nhiều ngoại lai nhất, tách theo lớp
  - 3.3. So sánh các cách phát hiện ngoại lai
  - 3.4. Kiểm tra nguyên nhân: vì sao IQR bắt nhiều ca ác tính
  - 3.5. Mỗi mẫu có bao nhiêu cột là ngoại lai?
- **4. Khám phá dữ liệu (EDA)**
  - 4.1. Thang đo các đặc trưng
  - 4.2. Phân bố đặc trưng theo lớp
  - 4.3. Ma trận tương quan
- **5. Chia train/test và chuẩn hóa**
  - 5.1. Chia train/test
  - 5.2. Chuẩn hóa
  - 5.3. Kiểm tra sau khi chia
- **6. Xuất dữ liệu cho các notebook thuật toán**

---

<a id="nb01"></a>

## 01 – Gaussian Mixture Model (GMM)

File: [01_gmm/01_gmm.ipynb](../01_gmm/01_gmm.ipynb) · 28 ô

- **0. Import và nạp dữ liệu**
- **1. Lý thuyết (báo cáo, mục 2.2.1) và Hình 2.1**
  - 1.1. Hình 2.1 của báo cáo *(ô code)*
- **2. Ví dụ tính tay thuật toán EM (1 chiều)**
- **3. Huấn luyện GMM 2 cụm**
- **4. So sánh 4 kiểu ma trận hiệp phương sai và K-Means**
- **5. Chọn số cụm bằng BIC**
- **6. Đối chiếu cụm với nhãn thật**
  - 6.1. Mỗi cụm chứa bao nhiêu ca ác tính / lành tính? *(ô code)*
  - 6.2. Xác suất thuộc cụm (gán "mềm") *(ô code)*
  - 6.3. Cụm "mềm" nhìn rõ hơn khi chỉ dùng 2 đặc trưng
- **7. Thí nghiệm: thang đo và điểm khởi tạo**
  - 7.1. Cùng GMM 2 cụm trên 3 cách biến đổi dữ liệu *(ô code)*
  - 7.2. Vì sao kiểu full cho kết quả khác nhau? *(ô code)*
  - 7.3. EM chỉ tìm cực đại địa phương *(ô code)*
  - 7.4. BIC ở mục 5 cũng phụ thuộc khởi tạo *(ô code)*
- **Xuất kết quả cho phần so sánh**

---

<a id="nb02"></a>

## 02 – Gaussian Naive Bayes

File: [02_gaussian_naive_bayes/02_gaussian_naive_bayes.ipynb](../02_gaussian_naive_bayes/02_gaussian_naive_bayes.ipynb) · 20 ô

- **0. Import và nạp dữ liệu**
- **1. Lý thuyết (báo cáo, mục 2.2.2), Hình 2.3 và Hình 2.4**
  - 1.1. Hình 2.3 của báo cáo *(ô code)*
  - 1.2. Hình 2.4 của báo cáo *(ô code)*
- **2. Ví dụ tính tay**
- **3. Huấn luyện và đánh giá**
- **4. Kiểm tra giả định Gaussian**
- **5. Kiểm tra giả định độc lập**
- **6. Ngoại lai ảnh hưởng Naive Bayes thế nào?**
- **Xuất kết quả cho phần so sánh**

---

<a id="nb03"></a>

## 03 – AdaBoost

File: [03_adaboost/03_adaboost.ipynb](../03_adaboost/03_adaboost.ipynb) · 22 ô

- **0. Import và nạp dữ liệu**
- **1. Lý thuyết (báo cáo, mục 2.2.3)**
- **2. Ví dụ tính tay một vòng**
- **3. Mô hình nền: một stump**
- **4. AdaBoost và chọn tham số**
- **5. Đánh giá trên tập test**
- **6. Đặc trưng quan trọng**
- **7. Tự cài AdaBoost và xem trọng số mẫu dồn vào đâu**
- **Xuất kết quả cho phần so sánh**

---

<a id="nb04"></a>

## 04 – So sánh 3 thuật toán: GMM · Gaussian Naive Bayes · AdaBoost

File: [04_so_sanh/04_so_sanh.ipynb](../04_so_sanh/04_so_sanh.ipynb) · 18 ô

- **0. Nạp kết quả và tái tạo 3 mô hình cuối**
- **1. Kết quả trên tập test**
- **2. Chênh lệch có thật không? Kiểm định McNemar**
- **3. Cross-validation trên cùng 5 fold của tập train**
- **4. Các ca khó: mô hình nào sai ở đâu?**
  - 4.1. Bảng các mẫu test bị ít nhất một mô hình làm sai *(ô code)*
  - 4.2. Các ca ác tính mà CẢ 3 mô hình đều bỏ sót *(ô code)*
  - 4.3. Vị trí các ca bị bỏ sót trên 2 đặc trưng tách lớp tốt nhất *(ô code)*
- **5. Xếp hạng và ngưỡng quyết định: ROC và AUC**
- **6. So sánh tổng hợp**

---

<a id="nbchung"></a>

## Notebook chung: Phân loại khối u vú lành tính / ác tính: GMM · Gaussian Naive Bayes · AdaBoost

File: [04_notebook_chung/notebook_chung.ipynb](../04_notebook_chung/notebook_chung.ipynb) · 142 ô

File này được tạo tự động bằng `tools/ghep_notebook.py`: ghép 5 notebook trên theo đúng thứ tự, nên mục lục bên trong mỗi phần giống hệt notebook gốc. Không sửa trực tiếp file này; sửa notebook của từng phần rồi chạy lại script.

- **Phần 0: Xử lý dữ liệu: nạp, làm sạch, khám phá, chia train/test dùng chung** → xem [mục lục 00 · Xử lý dữ liệu](#nb00)
- **Phần 1: Gaussian Mixture Model (không giám sát)** → xem [mục lục 01 · GMM](#nb01)
- **Phần 2: Gaussian Naive Bayes (có giám sát)** → xem [mục lục 02 · Gaussian Naive Bayes](#nb02)
- **Phần 3: AdaBoost (có giám sát)** → xem [mục lục 03 · AdaBoost](#nb03)
- **Phần 4: So sánh 3 thuật toán: tập test, kiểm định McNemar, cross-validation cùng fold, ca khó, ROC** → xem [mục lục 04 · So sánh](#nb04)
