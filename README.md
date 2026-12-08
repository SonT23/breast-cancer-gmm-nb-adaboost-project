# breast-cancer-gmm-nb-adaboost-project

Project nhóm môn **Intro to Data Science**: so sánh học **không giám sát** (Gaussian Mixture Model) và học **có giám sát**
(Gaussian Naive Bayes, AdaBoost) trong việc phân loại khối u vú **lành tính / ác tính** trên bộ dữ liệu
Breast Cancer Wisconsin (Diagnostic).

**Deadline nộp và trình bày: thứ Năm 10/12/2026.**

## Câu hỏi của project

> Nếu **không có nhãn**, máy tự tách được khối u lành và ác đến mức nào (GMM)?
> Khi **có nhãn**, mô hình xác suất đơn giản (Naive Bayes) và cách ghép nhiều cây yếu (AdaBoost) thì cách nào chẩn đoán tốt hơn, và vì sao?

Chỉ số quan trọng nhất là **số ca ác tính bị bỏ sót** (đoán nhầm ung thư thành lành tính).

## Cấu trúc thư mục

```
├── 00_xu_ly_du_lieu/
│   └── 00_xu_ly_du_lieu.ipynb        # nạp, làm sạch, khám phá, chia train/test, xuất dữ liệu
├── 01_gmm/
│   └── 01_gmm.ipynb                  # Gaussian Mixture Model (không giám sát)
├── 02_gaussian_naive_bayes/
│   └── 02_gaussian_naive_bayes.ipynb # Gaussian Naive Bayes (có giám sát)
├── 03_adaboost/
│   └── 03_adaboost.ipynb             # AdaBoost (có giám sát)
├── 04_so_sanh/
│   └── 04_so_sanh.ipynb              # so sánh 3 thuật toán: tập test, McNemar, cross-validation cùng fold, ca khó, ROC
├── 04_notebook_chung/
│   └── notebook_chung.ipynb          # notebook ghép phần 0-4 (tạo tự động, không sửa tay)
├── tools/
│   └── ghep_notebook.py              # script ghép notebook
├── data/processed/                   # dữ liệu đã xử lý, do notebook 00 tạo ra
├── results/                          # dự đoán trên tập test của từng thuật toán (cho phần so sánh)
├── bao_cao/
│   ├── Bao_cao_GMM_NaiveBayes_AdaBoost.docx  # báo cáo Word theo mẫu UMT (bản nháp chờ nhóm duyệt)
│   ├── Slide_GMM_NaiveBayes_AdaBoost.pdf     # 28 slide thuyết trình, bản PDF
│   └── slide/
│       ├── slide.html                # trình chiếu trong trình duyệt (mũi tên trái/phải, F: toàn màn hình)
│       ├── hinh/                     # hình dùng trong slide
│       └── ghi_chu_thuyet_trinh.md   # lời nói gợi ý cho từng slide
├── docs/
│   ├── gioi_thieu_du_lieu.md         # dữ liệu được đo như thế nào, ý nghĩa từng cột
│   ├── hoc_thuat/                    # bài tìm hiểu từng thuật toán từ căn bản (nguồn cho Chương 2 báo cáo)
│   └── Ke_hoach_Project_Nhom.xlsx    # bảng kế hoạch và phân công
├── requirements.txt
└── README.md
```

## Luồng dữ liệu

```
00_xu_ly_du_lieu ──► data/processed/train_raw.csv, test_raw.csv ───────► 02_gaussian_naive_bayes ─┐
                 │                                                  └──► 03_adaboost ─────────────┤──► results/*.csv ──► phần so sánh
                 └─► data/processed/train_scaled.csv, test_scaled.csv ──► 01_gmm ─────────────────┘
```

- Notebook 00 chia train/test **một lần duy nhất** (80/20, `stratify`, `random_state=42`), nên cả 3 thuật toán được đánh giá trên **cùng 114 mẫu test**.
- GMM dùng dữ liệu **đã chuẩn hóa**; Naive Bayes và AdaBoost dùng dữ liệu **gốc**.
- Mỗi notebook thuật toán lưu dự đoán trên tập test vào `results/<ten>_test_pred.csv` bằng hàm `luu_ket_qua` có sẵn.

## Phân công

| Notebook | Nội dung | Phụ trách |
|---|---|---|
| `00_xu_ly_du_lieu` | Nạp, làm sạch, ngoại lai, khám phá dữ liệu, chia train/test, xuất dữ liệu | Cả nhóm |
| `01_gmm` | Lý thuyết EM, so sánh kiểu covariance và K-Means, chọn số cụm bằng BIC | Trần Quang Sơn |
| `02_gaussian_naive_bayes` | Định lý Bayes, kiểm tra giả định Gaussian và giả định độc lập | Đoàn Nguyễn Đăng Khoa |
| `03_adaboost` | Stump, cập nhật trọng số, chọn tham số bằng cross-validation | Huỳnh Hoàn Phúc |
| `04_so_sanh` | So sánh 3 thuật toán: tập test (Wilson, McNemar), CV cùng 5 fold, phân tích ca khó | Trần Quang Sơn |

Lịch chi tiết từng ngày: [docs/Ke_hoach_Project_Nhom.xlsx](docs/Ke_hoach_Project_Nhom.xlsx).

## Cài đặt và chạy

```bash
git clone git@github.com:SonT23/breast-cancer-gmm-nb-adaboost-project.git
cd breast-cancer-gmm-nb-adaboost-project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Mở notebook trong VS Code (hoặc Jupyter) **từ đúng thư mục của nó**, vì đường dẫn dữ liệu là đường dẫn tương đối (`../data/processed`).

Dữ liệu đã xử lý có sẵn trong `data/processed/`, nên có thể mở notebook thuật toán và chạy ngay, không cần chạy lại notebook 00.

## Ghép notebook chung

Notebook chung `04_notebook_chung/notebook_chung.ipynb` được **tạo tự động** từ 5 notebook con (00 đến 03 và `04_so_sanh`). **Không sửa tay** file này: sửa notebook con, `git pull`, rồi ghép lại.

```bash
python tools/ghep_notebook.py          # ghép, giữ nguyên output có sẵn của từng notebook
python tools/ghep_notebook.py --chay   # ghép rồi chạy lại từ đầu đến cuối để kiểm tra không lỗi (cần pip install nbclient)
```

## Ký hiệu các khung trong notebook

| Ký hiệu | Ý nghĩa |
|---|---|
| `[CÓ SẴN]` | Code đã viết sẵn và chạy được. **Không đổi** tên file, tên cột, `RANDOM_STATE`. |
| `[TODO]` | Khung để trống cho người phụ trách tự viết, có ghi **Mục đích** và **Gợi ý**. |
| `[THỬ THAY ĐỔI]` | Ô tương tác: đổi giá trị ở dòng đầu (tên cột, vị trí dòng, …) rồi chạy lại ô để xem dữ liệu theo góc khác. Không ảnh hưởng tới file xuất ra. |
| `[NHẬN XÉT]` | Ô markdown để viết nhận xét; viết kỹ ở đây thì lúc làm báo cáo chỉ cần chép sang. |

## Quy tắc làm việc nhóm

1. **Mỗi người chỉ sửa notebook trong thư mục của mình.** Notebook không gộp (merge) được như code thường, hai người cùng sửa một file sẽ bị xung đột.
2. **`git pull` trước khi bắt đầu làm**, `git push` ngay khi xong một phần:
   ```bash
   git pull
   git add 01_gmm/                      # thư mục của mình
   git commit -m "GMM: thêm mục 4 so sánh covariance"
   git push
   ```
3. Chỉ người phụ trách notebook 00 được sửa `data/processed/`. Nếu đổi cách xử lý dữ liệu: chạy lại toàn bộ notebook 00, commit cả 4 file CSV và **báo cả nhóm**.
4. **Nhãn:** `target = 0` là **ác tính**, `target = 1` là **lành tính**. Recall lớp ác tính phải ghi `pos_label=0`.
5. **Không dùng tập test để chọn tham số.** Chọn bằng cross-validation trên tập train; tập test chỉ dùng ở bước đánh giá cuối.
6. Tên biến thống nhất: `x_train`, `x_test`, `y_train`, `y_test`.
