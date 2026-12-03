"""Ghép 4 notebook (00 xử lý dữ liệu, 01 GMM, 02 Naive Bayes, 03 AdaBoost) thành một notebook chung
và thêm phần so sánh 3 thuật toán ở cuối.

Cách dùng (chạy từ thư mục gốc của repo):
    python tools/ghep_notebook.py           # chỉ ghép, giữ nguyên output có sẵn trong từng notebook
    python tools/ghep_notebook.py --chay    # ghép rồi chạy lại từ đầu đến cuối (Run All) để kiểm tra không lỗi

Kết quả: 04_notebook_chung/notebook_chung.ipynb
Notebook chung nằm trong thư mục con riêng nên mọi đường dẫn tương đối (../data/processed, ../results)
của các notebook con vẫn đúng. KHÔNG sửa trực tiếp notebook chung: sửa notebook con rồi chạy lại script này.
"""
import argparse
import copy
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "04_notebook_chung"
OUT = OUT_DIR / "notebook_chung.ipynb"

PHAN = [
    ("Phần 0", "00_xu_ly_du_lieu/00_xu_ly_du_lieu.ipynb"),
    ("Phần 1", "01_gmm/01_gmm.ipynb"),
    ("Phần 2", "02_gaussian_naive_bayes/02_gaussian_naive_bayes.ipynb"),
    ("Phần 3", "03_adaboost/03_adaboost.ipynb"),
]


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": _lines(text)}


def code(text):
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {},
            "execution_count": None, "outputs": [], "source": _lines(text)}


def _lines(text):
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


GIOI_THIEU = """
# Phân loại khối u vú lành tính / ác tính: GMM · Gaussian Naive Bayes · AdaBoost

> ⚠️ **File này được tạo tự động** bằng `python tools/ghep_notebook.py`. Không sửa trực tiếp ở đây:
> sửa notebook của từng phần rồi chạy lại script.

**Câu hỏi của project**
- Nếu **không có nhãn**, máy tự tách được khối u lành và ác đến mức nào (**GMM**)?
- Khi **có nhãn**, mô hình xác suất đơn giản (**Gaussian Naive Bayes**) và cách ghép nhiều cây yếu (**AdaBoost**) thì cách nào chẩn đoán tốt hơn, và vì sao?

Chỉ số quan trọng nhất là **số ca ác tính bị bỏ sót** (đoán nhầm ung thư thành lành tính). Nhãn: `target = 0` là ác tính, `target = 1` là lành tính.

| Phần | Nội dung |
|---|---|
| Phần 0 | Xử lý dữ liệu: nạp, làm sạch, khám phá, chia train/test dùng chung |
| Phần 1 | Gaussian Mixture Model (không giám sát) |
| Phần 2 | Gaussian Naive Bayes (có giám sát) |
| Phần 3 | AdaBoost (có giám sát) |
| Phần 4 | So sánh 3 thuật toán trên cùng 114 mẫu test |

Mỗi phần tự nạp lại dữ liệu ở ô đầu tiên của nó (GMM dùng dữ liệu đã chuẩn hóa, hai phần còn lại dùng dữ liệu gốc),
nên các biến `x_train`, `x_test`, … được gán lại khi sang phần mới.
"""

SO_SANH_MD = """
# Phần 4 – So sánh 3 thuật toán

> **Mục đích:** đặt kết quả của 3 thuật toán cạnh nhau trên **cùng 114 mẫu test**. Dữ liệu lấy từ các file
> `results/<ten>_test_pred.csv` do mỗi phần lưu bằng hàm `luu_ket_qua`. Phần nào chưa lưu kết quả sẽ được bỏ qua.
>
> Lưu ý: GMM không dùng nhãn khi huấn luyện, nhãn chỉ dùng để đổi cụm thành lớp; Naive Bayes và AdaBoost học trực tiếp từ nhãn.
"""

SO_SANH_CODE = """
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

RESULTS_DIR = Path("..") / "results"
MO_HINH = {"gmm": "GMM (không giám sát)",
           "gaussian_nb": "Gaussian Naive Bayes",
           "adaboost": "AdaBoost"}

ket_qua, thieu = {}, []
for ten, nhan in MO_HINH.items():
    f = RESULTS_DIR / f"{ten}_test_pred.csv"
    if f.exists():
        ket_qua[nhan] = pd.read_csv(f)
    else:
        thieu.append(str(f))
if thieu:
    print("Chưa có kết quả (bỏ qua):", *thieu, sep="\\n  ")

bang = pd.DataFrame({
    nhan: {
        "Accuracy": accuracy_score(r.y_true, r.y_pred),
        "F1 (ác tính)": f1_score(r.y_true, r.y_pred, pos_label=0),
        "Recall (ác tính)": recall_score(r.y_true, r.y_pred, pos_label=0),
        "Số ca ác tính bị bỏ sót": int(((r.y_true == 0) & (r.y_pred == 1)).sum()),
        "Số ca lành tính bị báo nhầm": int(((r.y_true == 1) & (r.y_pred == 0)).sum()),
    }
    for nhan, r in ket_qua.items()
}).T
if len(bang):
    cot_dem = ["Số ca ác tính bị bỏ sót", "Số ca lành tính bị báo nhầm"]
    bang[cot_dem] = bang[cot_dem].astype(int)
bang.round(3)
"""

SO_SANH_CM = """
# Confusion matrix của từng mô hình (hàng: nhãn thật, cột: dự đoán)
if ket_qua:
    fig, axes = plt.subplots(1, len(ket_qua), figsize=(5 * len(ket_qua), 4), squeeze=False)
    for ax, (nhan, r) in zip(axes[0], ket_qua.items()):
        cm = confusion_matrix(r.y_true, r.y_pred, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Ác tính", "Lành tính"], yticklabels=["Ác tính", "Lành tính"])
        ax.set_title(nhan)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thật")
    plt.tight_layout()
    plt.show()
"""

SO_SANH_NX = """
## Nhận xét so sánh `[NHẬN XÉT]`

- *Mô hình nào bỏ sót ít ca ác tính nhất? Accuracy chênh nhau bao nhiêu?*
- *GMM không có nhãn mà đạt được bao nhiêu so với hai mô hình có nhãn?*
- *Giả định về dữ liệu (Gaussian, độc lập) giúp ích hay gây hại cho GMM và Naive Bayes?*
"""


def ghep(giu_output=True):
    cells = [md(GIOI_THIEU)]
    meta = None
    for ten_phan, duong_dan in PHAN:
        nb = json.loads((ROOT / duong_dan).read_text(encoding="utf-8"))
        meta = meta or nb.get("metadata", {})
        cells.append(md(f"---\n*{ten_phan} – nguồn: `{duong_dan}`*"))
        for c in nb["cells"]:
            c = copy.deepcopy(c)
            c["id"] = uuid.uuid4().hex[:8]       # tránh trùng id giữa các notebook
            if c["cell_type"] == "code" and not giu_output:
                c["outputs"], c["execution_count"] = [], None
            cells.append(c)
    cells += [md("---"), md(SO_SANH_MD), code(SO_SANH_CODE), code(SO_SANH_CM), md(SO_SANH_NX)]
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chay", action="store_true", help="chạy lại toàn bộ notebook chung sau khi ghép")
    args = ap.parse_args()

    nb = ghep(giu_output=not args.chay)
    OUT_DIR.mkdir(exist_ok=True)

    if args.chay:
        import nbformat
        from nbclient import NotebookClient
        nb = nbformat.reads(json.dumps(nb), as_version=4)
        NotebookClient(nb, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT_DIR)}}).execute()
        nbformat.write(nb, OUT)
        print(f"Đã ghép và chạy xong không lỗi: {OUT.relative_to(ROOT)}")
    else:
        OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Đã ghép: {OUT.relative_to(ROOT)} ({len(nb['cells'])} ô)")


if __name__ == "__main__":
    main()
