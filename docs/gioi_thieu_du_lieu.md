# Bộ dữ liệu Breast Cancer Wisconsin (Diagnostic): đo như thế nào và có ý nghĩa gì

> **Tóm tắt:** 569 khối u vú. Mỗi khối u được lấy một ít tế bào bằng kim nhỏ, chụp ảnh qua kính hiển vi,
> rồi đo hình dạng các **nhân tế bào** trên ảnh. Có 10 phép đo, mỗi phép đo tóm tắt bằng 3 con số → **30 cột số**.
> Nhãn cho biết khối u **ác tính** (ung thư) hay **lành tính**.

## 1. Nguồn gốc

- Thu thập tại **Đại học Wisconsin** (Mỹ) bởi bác sĩ William H. Wolberg cùng hai nhà khoa học máy tính W. Nick Street và Olvi L. Mangasarian; công bố năm **1995**.
- Có trên UCI Machine Learning Repository và có sẵn trong scikit-learn (`sklearn.datasets.load_breast_cancer`), nên không cần tải file.
- Mục đích ban đầu của các tác giả chính là bài toán của nhóm mình: dùng máy học để **phân biệt khối u lành và ác từ ảnh tế bào**.

## 2. Dữ liệu được đo như thế nào

```
Khối u ở vú ──► Chọc hút bằng kim nhỏ ──► Chụp ảnh tế bào ──► Khoanh đường viền ──► Đo 10 đặc trưng ──► Tóm tắt 3 cách
                (FNA)                     qua kính hiển vi    từng nhân tế bào       cho mỗi nhân          → 30 cột / khối u
```

1. **Chọc hút bằng kim nhỏ (FNA – fine needle aspiration):** bác sĩ dùng một cây kim nhỏ hút một ít tế bào từ khối u. Cách này nhẹ nhàng hơn nhiều so với phẫu thuật lấy mô.
2. **Chụp ảnh:** tế bào được đặt lên lam kính, nhuộm màu và chụp qua kính hiển vi thành ảnh số.
3. **Khoanh đường viền nhân tế bào:** người thao tác khoanh sơ bộ quanh các nhân tế bào trên ảnh, sau đó phần mềm dùng kỹ thuật
   *đường viền chủ động* ("snake") để tự khớp chính xác đường viền của từng nhân.
4. **Đo 10 đặc trưng** từ đường viền và màu sắc bên trong mỗi nhân (mục 3).
5. **Tóm tắt cho cả ảnh:** một ảnh có nhiều nhân, nên mỗi đặc trưng được tóm tắt bằng 3 con số (mục 4).

Vì sao đo **nhân tế bào**? Khi soi tế bào, bác sĩ giải phẫu bệnh nhận ra ung thư chủ yếu qua nhân: nhân **to hơn, méo mó hơn,
đường viền lồi lõm hơn** so với tế bào bình thường. Bộ dữ liệu biến những quan sát bằng mắt đó thành con số.

## 3. Mười đặc trưng của nhân tế bào

Cột cuối so sánh **trung vị** của bản `mean_` ở hai lớp, tính từ chính bộ dữ liệu.

| Đặc trưng | Đo cái gì | Cách đo | Ác tính so với lành tính |
|---|---|---|---|
| `radius` | Bán kính | Trung bình khoảng cách từ tâm đến các điểm trên đường viền | 17,3 / 12,2 → **to hơn 1,4 lần** |
| `perimeter` | Chu vi | Tổng độ dài đường viền | 114,2 / 78,2 → **lớn hơn 1,5 lần** |
| `area` | Diện tích | Số điểm ảnh nằm trong đường viền | 932 / 458 → **lớn hơn 2 lần** |
| `texture` | Kết cấu | Độ lệch chuẩn của mức xám bên trong nhân: màu đều hay loang lổ | 21,5 / 17,4 → loang lổ hơn |
| `smoothness` | Độ trơn | Độ dài mỗi bán kính chênh bao nhiêu so với hai bán kính kề bên: viền trơn hay lởm chởm | 0,102 / 0,091 → hơi lởm chởm hơn |
| `compactness` | Độ "kém tròn" | Dựa trên chu vi² / diện tích; hình tròn hoàn hảo cho giá trị nhỏ nhất (≈ 0) | 0,132 / 0,075 → méo hơn 1,8 lần |
| `concavity` | Độ lõm | Các chỗ lõm vào trên đường viền sâu đến mức nào | 0,151 / 0,037 → **lõm sâu hơn 4 lần** |
| `concave_points` | Số chỗ lõm | Có bao nhiêu chỗ lõm trên đường viền (giá trị đã được chuẩn hóa nên là số thập phân) | 0,086 / 0,023 → **nhiều hơn 3,7 lần** |
| `symmetry` | Độ đối xứng | Kẻ trục dài nhất qua nhân, so độ dài hai bên trục; càng lớn càng **kém** đối xứng | 0,190 / 0,171 → hơi lệch hơn |
| `fractal_dimension` | Độ gồ ghề | Đo chu vi bằng các "thước" dài dần; viền càng phức tạp thì giá trị càng lớn | 0,0616 / 0,0615 → **gần như không khác** |

**Đọc bảng:** khối u ác tính khác rõ nhất ở **độ lõm** (gấp 4 lần) và **kích thước** (diện tích gấp đôi).
Độ gồ ghề (`fractal_dimension`) gần như không giúp phân biệt.

## 4. Ba cách tóm tắt → 30 cột

Một ảnh có nhiều nhân tế bào, mỗi nhân có một giá trị cho từng đặc trưng. Ba con số tóm tắt cho cả ảnh:

| Cột | Cách tính | Ý nghĩa |
|---|---|---|
| `mean_...` | Trung bình của **tất cả** nhân | Tế bào "điển hình" của khối u |
| `..._error` | Sai số chuẩn (standard error) | Các nhân **chênh nhau** nhiều hay ít |
| `worst_...` | Trung bình của **3 giá trị lớn nhất** | Các tế bào **bất thường nhất** |

**Ví dụ:** một ảnh có 10 nhân với bán kính 11, 12, 12, 13, 13, 14, 15, 18, 20, 22:
`mean_radius` = 150 / 10 = **15**; `worst_radius` = (22 + 20 + 18) / 3 = **20**.

Cột `worst_` quan trọng vì ung thư có thể chỉ lộ ra ở **một vài** tế bào: lấy trung bình cả ảnh sẽ "pha loãng" chúng,
còn `worst_` giữ lại đúng các tế bào đáng ngờ. Trong dữ liệu, các cột tách hai lớp rõ nhất phần lớn là cột `worst_`
(`worst_concave_points`, `worst_perimeter`, `worst_radius`).

10 đặc trưng × 3 cách tính = **30 cột**. Trong repo, dấu cách trong tên cột được đổi thành `_` (ví dụ `worst concave points` → `worst_concave_points`).

## 5. Nhãn

| `target` | Ý nghĩa | Số mẫu |
|---|---|---|
| `0` | **Ác tính** (malignant, ung thư) | 212 (37,3%) |
| `1` | **Lành tính** (benign) | 357 (62,7%) |

⚠️ Dễ nhầm: trong scikit-learn, **0 là ác tính**. Khi tính recall cho lớp ác tính phải ghi `pos_label=0`.

## 6. Những điều cần nhớ khi làm project

Chi tiết và biểu đồ ở notebook [`00_xu_ly_du_lieu`](../00_xu_ly_du_lieu/00_xu_ly_du_lieu.ipynb).

- **Dữ liệu sạch:** toàn số, không có ô trống, không có dòng trùng, không có giá trị âm. 13 khối u có các cột độ lõm bằng 0:
  đều là khối u lành tính có đường viền trơn, tức số đo thật (mục 1.4).
- **Thang đo chênh lệch rất lớn:** `worst_area` lên tới 4254, `fractal_dimension_error` chỉ tới 0,03 → GMM dùng dữ liệu đã chuẩn hóa (mục 4.1).
- **Nhiều cột trùng thông tin:** bán kính, chu vi, diện tích gần như tính được từ nhau (chu vi ≈ 2πr, diện tích ≈ πr²), và bản `mean_` đi cùng bản `worst_`.
  Có 21 cặp cột tương quan trên 0,9 → giả định "độc lập" của Naive Bayes bị vi phạm (mục 1.6, 4.3).
- **Ngoại lai là ca ung thư thật:** 114/171 khối u có giá trị ngoại lai là ác tính, nên giữ lại toàn bộ (mục 3).

## 7. Giới hạn

- **Nhỏ:** chỉ 569 khối u, từ một nơi, thu thập đầu những năm 1990.
- **Gián tiếp:** đây là số đo trên ảnh tế bào, không phải chẩn đoán từ ảnh chụp X-quang hay mô học đầy đủ.
- Vì vậy kết quả của project chỉ có giá trị **học tập**, không dùng để chẩn đoán thật.

## Tài liệu tham khảo

- W. N. Street, W. H. Wolberg, O. L. Mangasarian. *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE International Symposium on Electronic Imaging, vol. 1905, pp. 861–870, 1993.
- W. H. Wolberg, W. N. Street, O. L. Mangasarian. *Machine learning techniques to diagnose breast cancer from fine-needle aspirates.* Cancer Letters 77 (1994), 163–171.
- O. L. Mangasarian, W. N. Street, W. H. Wolberg. *Breast cancer diagnosis and prognosis via linear programming.* Operations Research 43(4) (1995), 570–577.
- Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
