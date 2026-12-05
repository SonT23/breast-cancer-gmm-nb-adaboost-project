"""Vẽ hình minh họa ngoại lai cho mục 3 notebook 00: docs/minh_hoa_ngoai_lai.png.

Chạy từ thư mục gốc của repo:  python tools/ve_minh_hoa_ngoai_lai.py
Trái: vì sao IQR bắt oan ca ác tính (ngưỡng tính trên cả bộ bị lớp lành tính kéo về phía nó).
Phải: tỉ lệ ca ác tính / lành tính bị đánh dấu theo từng cách phát hiện ngoại lai.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

GOC = Path(__file__).resolve().parents[1]
MAU_AC, MAU_LANH = "tab:red", "tab:blue"   # cùng màu với notebook 00
MAU_CHU, MAU_PHU = "#222222", "#666666"

data = load_breast_cancer(as_frame=True)
df = data.frame.copy()
df.columns = [c.replace(" ", "_") for c in df.columns]
features = [c for c in df.columns if c != "target"]
la_ac_tinh = df["target"] == 0


def outliers_iqr(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    return (s < q1 - k * (q3 - q1)) | (s > q3 + k * (q3 - q1))


x_log = np.log1p(df[features])
lof = LocalOutlierFactor(n_neighbors=20).fit(StandardScaler().fit_transform(x_log))
cach = {
    "IQR k=1,5": df[features].apply(outliers_iqr, k=1.5).any(axis=1),
    "IQR k=3": df[features].apply(outliers_iqr, k=3).any(axis=1),
    "log1p + IQR k=1,5": x_log.apply(outliers_iqr, k=1.5).any(axis=1),
    "log1p + IQR k=3": x_log.apply(outliers_iqr, k=3).any(axis=1),
    "log1p + LOF > 1,5": pd.Series(-lof.negative_outlier_factor_ > 1.5, index=df.index),
}

plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#BBBBBB", "axes.labelcolor": MAU_CHU,
                     "xtick.color": MAU_PHU, "ytick.color": MAU_PHU})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.1, 1]})

# ---- Trái: area_error theo lớp và ngưỡng IQR -------------------------------------------------
cot = "area_error"
q1, q3 = df[cot].quantile([0.25, 0.75])
nguong = q3 + 1.5 * (q3 - q1)
bins = np.arange(0, 255, 5)   # cắt ở 250 cho dễ nhìn; ghi chú số điểm bị cắt
for nhan, mau, ten in [(1, MAU_LANH, "Lành tính"), (0, MAU_AC, "Ác tính")]:
    gt = df.loc[df["target"] == nhan, cot]
    ax1.hist(gt.clip(upper=249), bins=bins, color=mau, alpha=0.55, edgecolor="white", linewidth=1,
             label=f"{ten} (TB ≈ {gt.mean():.0f})")
    ax1.axvline(gt.mean(), color=mau, lw=1.5, ls=":")
ax1.axvline(nguong, color=MAU_CHU, lw=2, ls="--")
ax1.axvspan(nguong, 250, color="#999999", alpha=0.12)
n_ac = int((outliers_iqr(df[cot]) & la_ac_tinh).sum())
n_lanh = int((outliers_iqr(df[cot]) & ~la_ac_tinh).sum())
ymax = ax1.get_ylim()[1]
ax1.text(nguong + 4, ymax * 0.93, f"Ngưỡng trên IQR ≈ {nguong:.0f}\n(tính trên cả bộ, 63% lành tính)",
         color=MAU_CHU, va="top", fontsize=10.5)
ax1.text(nguong + 4, ymax * 0.70, f"Vùng \"ngoại lai\":\n{n_ac} ác tính / {n_lanh} lành tính",
         color=MAU_CHU, va="top", fontsize=10.5, fontweight="bold")
so_cat = int((df[cot] >= 250).sum())
ax1.text(248, ymax * 0.06, f"{so_cat} điểm > 250 (≈ 526, 542)\ngộp vào cột cuối", ha="right", color=MAU_PHU, fontsize=9)
ax1.set_xlim(0, 250)
ax1.set_xlabel("area_error (sai số chuẩn của diện tích nhân)")
ax1.set_ylabel("Số khối u")
ax1.set_title("Ngưỡng IQR bị lớp lành tính kéo về phía nó,\nnên mọi ngoại lai của area_error đều là ca ác tính",
              loc="left", color=MAU_CHU)
ax1.legend(frameon=False, loc="center right")
ax1.grid(axis="y", color="#E5E5E5")
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# ---- Phải: % mỗi lớp bị đánh dấu theo từng cách ------------------------------------------------
ten_cach = list(cach)[::-1]
y = np.arange(len(ten_cach))
h = 0.36
pct_ac = [(cach[t] & la_ac_tinh).sum() / la_ac_tinh.sum() * 100 for t in ten_cach]
pct_lanh = [(cach[t] & ~la_ac_tinh).sum() / (~la_ac_tinh).sum() * 100 for t in ten_cach]
so_ac = [int((cach[t] & la_ac_tinh).sum()) for t in ten_cach]
so_lanh = [int((cach[t] & ~la_ac_tinh).sum()) for t in ten_cach]
ax2.barh(y + h / 2, pct_ac, height=h - 0.04, color=MAU_AC, label="Ác tính (/212)")
ax2.barh(y - h / 2, pct_lanh, height=h - 0.04, color=MAU_LANH, label="Lành tính (/357)")
for yi, p, n in zip(y, pct_ac, so_ac):
    ax2.text(p + 0.8, yi + h / 2, f"{p:.0f}% ({n})", va="center", color=MAU_CHU, fontsize=10)
for yi, p, n in zip(y, pct_lanh, so_lanh):
    ax2.text(p + 0.8, yi - h / 2, f"{p:.0f}% ({n})", va="center", color=MAU_PHU, fontsize=10)
ax2.set_yticks(y, ten_cach)
ax2.set_xlim(0, 65)
ax2.set_xlabel("% số ca của lớp bị đánh dấu là ngoại lai")
ax2.set_title("IQR k=1,5 đánh dấu 54% ca ác tính;\nlog1p + IQR k=3 và LOF bắt số ca ác / lành gần ngang nhau",
              loc="left", color=MAU_CHU)
ax2.legend(frameon=False, loc="lower right")
ax2.grid(axis="x", color="#E5E5E5")
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

plt.tight_layout()
duong_dan = GOC / "docs" / "minh_hoa_ngoai_lai.png"
fig.savefig(duong_dan, dpi=150, bbox_inches="tight", facecolor="white")
print("Đã lưu", duong_dan.relative_to(GOC))
