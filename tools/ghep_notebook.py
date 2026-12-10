"""Ghép 5 notebook (00 xử lý dữ liệu, 01 GMM, 02 Naive Bayes, 03 AdaBoost, 04 so sánh) thành một notebook chung.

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
    ("Phần 4", "04_so_sanh/04_so_sanh.ipynb"),
]


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": _lines(text)}


def code(text):
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {},
            "execution_count": None, "outputs": [], "source": _lines(text)}


def _lines(text):
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


GIOI_THIEU = "# Phân loại khối u vú lành tính / ác tính: GMM · Gaussian Naive Bayes · AdaBoost"


def ghep(giu_output=True):
    cells = [md(GIOI_THIEU)]
    meta = None
    for _, duong_dan in PHAN:           # mỗi phần bắt đầu bằng tiêu đề "# 0x – ..." của notebook con
        nb = json.loads((ROOT / duong_dan).read_text(encoding="utf-8"))
        meta = meta or nb.get("metadata", {})
        for c in nb["cells"]:
            c = copy.deepcopy(c)
            c["id"] = uuid.uuid4().hex[:8]       # tránh trùng id giữa các notebook
            if c["cell_type"] == "code" and not giu_output:
                c["outputs"], c["execution_count"] = [], None
            cells.append(c)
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
