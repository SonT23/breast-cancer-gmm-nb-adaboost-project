# Tài liệu học thuật

Mỗi bài giải thích một thuật toán **từ căn bản**: kiến thức nền, thuật toán, ví dụ tính tay, vì sao nó hoạt động, rồi kết quả trên bộ Breast Cancer Wisconsin.
Đây là nguồn để viết **Chương 2 (Cơ sở lý thuyết)** của báo cáo và phần lý thuyết của slide. Mọi con số lấy từ output đã chạy của notebook tương ứng.

| Bài | Thuật toán | Loại học | Notebook nguồn |
|---|---|---|---|
| [01_gmm.md](01_gmm.md) | Gaussian Mixture Model, thuật toán EM | Không giám sát | [`01_gmm`](../../01_gmm/01_gmm.ipynb) |
| [02_gaussian_naive_bayes.md](02_gaussian_naive_bayes.md) | Gaussian Naive Bayes, định lý Bayes | Có giám sát | [`02_gaussian_naive_bayes`](../../02_gaussian_naive_bayes/02_gaussian_naive_bayes.ipynb) |
| [03_adaboost.md](03_adaboost.md) | AdaBoost, boosting với stump | Có giám sát | [`03_adaboost`](../../03_adaboost/03_adaboost.ipynb) |

So sánh 3 thuật toán: notebook [`04_so_sanh`](../../04_so_sanh/04_so_sanh.ipynb).

## Thư mục

```
hoc_thuat/
├── 01_gmm.md
├── 02_gaussian_naive_bayes.md
├── 03_adaboost.md
├── hinh/                              # hình của bài GMM (gmm_*) và Naive Bayes (nb_*)
└── 03_adaboost/
    ├── NOI_DUNG_SLIDE_ADABOOST.md     # kịch bản 12 slide AdaBoost (Phúc): chữ trên slide, hình, lời nói
    └── hinh/                          # hình minh họa AdaBoost, dùng chung cho bài 03 và slide
```

## Cấu trúc chung của mỗi bài

1. Bài toán và ý tưởng
2. Kiến thức nền cần có
3. Thuật toán
4. Ví dụ tính tay bằng số thật
5. Vì sao thuật toán hoạt động, giả định và điểm yếu
6. Kết quả trên bộ dữ liệu
7. Ưu điểm, hạn chế, khi nào dùng
8. Câu hỏi thường gặp (để chuẩn bị trả lời khi thuyết trình)
9. Thuật ngữ Việt – Anh, tài liệu tham khảo

## Lưu ý khi chép sang báo cáo

- Báo cáo viết văn xuôi, đánh số hình và bảng theo chương; phần "Câu hỏi thường gặp" không đưa vào báo cáo.
- Không viết "Naive Bayes thua AdaBoost vì vi phạm giả định độc lập": bỏ cột tương quan làm Naive Bayes **kém đi** (bài 02, mục 6).
- Trên tập test, chênh lệch giữa 3 thuật toán **chưa có ý nghĩa thống kê** (McNemar p ≥ 0,45); kết luận "AdaBoost tốt hơn" dựa trên cross-validation.
