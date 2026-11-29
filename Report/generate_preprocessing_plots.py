"""
Generate publication-quality preprocessing documentation figures in Report/images/.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE = r"c:\Users\golla\OneDrive\Documents\CAREER\CRRao Internship\Major -Project\Dataset"
RAW_PATH = os.path.join(BASE, "diabetic_data.csv")
PREP_PATH = os.path.join(BASE, "eda-version-2", "diabetic_preprocessed.csv")
MV_PATH = os.path.join(BASE, "eda-version-2", "EDA_Statistics", "04_missing_values.csv")
IMG_DIR = os.path.join(BASE, "Report", "images")
os.makedirs(IMG_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "DejaVu Sans",
})

def save(fig, name):
    out = os.path.join(IMG_DIR, name)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")

# Load datasets for exact counts
raw_df = pd.read_csv(RAW_PATH, usecols=["readmitted"])
prep_df = pd.read_csv(PREP_PATH)
mv_df = pd.read_csv(MV_PATH)
mv_df.columns = ["Feature", "Missing Count", "Missing %"]

# -----------------------------------------------------------------------------
# FIGURE 1: Sample Attrition Funnel & Feature Dimensionality Evolution
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
fig.suptitle("Figure 1 — Data Attrition Funnel & Feature Space Evolution",
             fontsize=15, fontweight="bold", y=1.02)

stages = [
    "1. Raw Dataset\n(All Encounters)",
    "2. Exclude Deceased /\nHospice (−2,423)",
    "3. Deduplicate to 1st\nEncounter (−29,353)"
]
counts = [101766, 99343, 69990]
colors_f = ["#34495E", "#2980B9", "#27AE60"]

y_pos = np.arange(len(stages))[::-1]
bars = ax1.barh(y_pos, counts, color=colors_f, height=0.55, edgecolor="white", linewidth=1.5)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(stages, fontsize=10, fontweight="bold")
ax1.set_xlabel("Number of Records (Rows)")
ax1.set_title("Record Retention Pipeline", fontweight="bold", pad=10)
ax1.set_xlim(0, 122000)
ax1.grid(axis="x", linestyle="--", alpha=0.35)

for bar, cnt in zip(bars, counts):
    pct = cnt / 101766 * 100
    ax1.text(cnt + 1500, bar.get_y() + bar.get_height()/2,
             f"{cnt:,} ({pct:.1f}%)", va="center", fontsize=10, fontweight="bold", color="#222222")

# Right: Feature dimensionality evolution
feat_stages = [
    "Raw Features",
    "After Dropping\n7 Sparse/ID Cols",
    "After ICD-9 & Med\nConsolidation",
    "After One-Hot &\nTarget Encoding"
]
feat_counts = [50, 43, 25, 100]
feat_colors = ["#7F8C8D", "#E67E22", "#8E44AD", "#16A085"]

x_pos = np.arange(len(feat_stages))
bars2 = ax2.bar(x_pos, feat_counts, color=feat_colors, width=0.55, edgecolor="white", linewidth=1.5)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(feat_stages, fontsize=9.5, fontweight="bold")
ax2.set_ylabel("Number of Columns")
ax2.set_title("Feature Space Transformation", fontweight="bold", pad=10)
ax2.set_ylim(0, 118)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

for bar, cnt in zip(bars2, feat_counts):
    ax2.text(bar.get_x() + bar.get_width()/2, cnt + 2.5,
             f"{cnt} cols", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#222222")

plt.tight_layout()
save(fig, "fig1_data_attrition_funnel.png")

# -----------------------------------------------------------------------------
# FIGURE 2: Missing Value Profile & Treatment Strategy
# -----------------------------------------------------------------------------
strategy_map = {
    "weight": ("Dropped (>95% missing)", "#C0392B"),
    "max_glu_serum": ("Encoded as 'None' (Not Tested)", "#2980B9"),
    "A1Cresult": ("Encoded as 'None' (Not Tested)", "#2980B9"),
    "medical_specialty": ("Dropped (~49% missing)", "#C0392B"),
    "payer_code": ("Dropped (~40% missing)", "#C0392B"),
    "race": ("Mode Imputed ('Caucasian')", "#27AE60"),
    "diag_3": ("Grouped as 'Unknown' in ICD-9", "#8E44AD"),
    "diag_2": ("Grouped as 'Unknown' in ICD-9", "#8E44AD"),
    "diag_1": ("Grouped as 'Unknown' in ICD-9", "#8E44AD"),
}

mv_plot = mv_df.sort_values("Missing %", ascending=True).copy()
bar_colors = [strategy_map[f][1] for f in mv_plot["Feature"]]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(mv_plot["Feature"], mv_plot["Missing %"], color=bar_colors, height=0.6, edgecolor="white")
ax.set_xlabel("Missing Percentage (%) in Raw Dataset (n = 101,766)")
ax.set_title("Figure 2 — Missing Value Profile & Preprocessing Action Matrix",
             fontsize=14, fontweight="bold", pad=12)
ax.set_xlim(0, 115)
ax.grid(axis="x", linestyle="--", alpha=0.35)

for bar, (_, row) in zip(bars, mv_plot.iterrows()):
    pct = row["Missing %"]
    cnt = int(row["Missing Count"])
    ax.text(pct + 1.2, bar.get_y() + bar.get_height()/2,
            f"{pct:.2f}% ({cnt:,})", va="center", fontsize=9.5, fontweight="bold")

legend_handles = [
    mpatches.Patch(color="#C0392B", label="Dropped (unrecoverable / non-clinical sparsity)"),
    mpatches.Patch(color="#2980B9", label="Domain-encoded as 'None' (test not ordered)"),
    mpatches.Patch(color="#27AE60", label="Mode-imputed ('Caucasian')"),
    mpatches.Patch(color="#8E44AD", label="Preserved as 'Unknown' ICD-9 group"),
]
ax.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.95, fontsize=9.5)
plt.tight_layout()
save(fig, "fig2_missing_value_strategy.png")

# -----------------------------------------------------------------------------
# FIGURE 3: ICD-9 Diagnosis Consolidation & Target Shift (Before vs After)
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Figure 3 — Clinical Feature Consolidation & Target Distribution Shift",
             fontsize=15, fontweight="bold", y=1.02)

# Left: Primary Diagnosis (diag_group_1) counts
dx_cols = [c for c in prep_df.columns if c.startswith("diag_group_1_")]
dx_counts = prep_df[dx_cols].sum().sort_values(ascending=True)
dx_counts.index = [c.replace("diag_group_1_", "") for c in dx_counts.index]
top_dx = dx_counts.tail(12)

cmap_dx = plt.cm.Blues(np.linspace(0.35, 0.9, len(top_dx)))
bars_dx = ax1.barh(top_dx.index, top_dx.values, color=cmap_dx, height=0.65, edgecolor="white")
ax1.set_title("Primary Diagnosis (ICD-9 → Top 12 Clinical Groups)", fontweight="bold")
ax1.set_xlabel("Patient Count (n = 69,990)")
ax1.set_xlim(0, max(top_dx.values) * 1.18)
ax1.grid(axis="x", linestyle="--", alpha=0.35)
for bar, val in zip(bars_dx, top_dx.values):
    ax1.text(val + 300, bar.get_y() + bar.get_height()/2,
             f"{val:,} ({val/len(prep_df)*100:.1f}%)", va="center", fontsize=8.5, fontweight="bold")

# Right: Target distribution before vs after preprocessing
cats = ["NO", ">30", "<30"]
raw_pct = [(raw_df["readmitted"] == c).mean() * 100 for c in cats]
prep_pct = [(prep_df["readmitted"] == c).mean() * 100 for c in cats]

x = np.arange(len(cats))
w = 0.34
b1 = ax2.bar(x - w/2, raw_pct, width=w, label="Raw (n = 101,766)", color="#95A5A6", edgecolor="white")
b2 = ax2.bar(x + w/2, prep_pct, width=w, label="Preprocessed (n = 69,990)", color="#2C3E50", edgecolor="white")

ax2.set_xticks(x)
ax2.set_xticklabels(["NO\n(Not Readmitted)", ">30\n(Late Readmission)", "<30\n(Early Readmission)"], fontweight="bold")
ax2.set_ylabel("Percentage of Dataset (%)")
ax2.set_title("Target Class Proportions: Raw vs. Preprocessed", fontweight="bold")
ax2.set_ylim(0, 70)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(fontsize=10)

for bar in b1:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9, color="#555555", fontweight="bold")
for bar in b2:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9, color="#1A252F", fontweight="bold")

plt.tight_layout()
save(fig, "fig3_feature_engineering_impact.png")

# -----------------------------------------------------------------------------
# FIGURE 4: Final Target Formulations (Multiclass vs Binary Early Readmission)
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Figure 4 — Final Target Variable Formulations (n = 69,990)",
             fontsize=14, fontweight="bold", y=1.02)

multi_counts = [int((prep_df["readmitted"] == c).sum()) for c in ["NO", ">30", "<30"]]
multi_labels = ["0: NO\n(Not Readmitted)", "1: >30 days\n(Late)", "2: <30 days\n(Early)"]
multi_colors = ["#27AE60", "#E67E22", "#C0392B"]

bars_m = ax1.bar(multi_labels, multi_counts, color=multi_colors, width=0.5, edgecolor="white")
ax1.set_title("3-Class Ordinal Target (readmitted_code)", fontweight="bold")
ax1.set_ylabel("Patient Count")
ax1.set_ylim(0, max(multi_counts) * 1.18)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
for bar, val in zip(bars_m, multi_counts):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 700,
             f"{val:,}\n({val/len(prep_df)*100:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

bin_counts = [int((prep_df["early_readmission"] == 0).sum()), int((prep_df["early_readmission"] == 1).sum())]
bin_labels = ["0: Not Early\n(NO or >30 days)", "1: Early Readmission\n(<30 days)"]
bin_colors = ["#3498DB", "#C0392B"]

bars_b = ax2.bar(bin_labels, bin_counts, color=bin_colors, width=0.45, edgecolor="white")
ax2.set_title("Binary Target (early_readmission)", fontweight="bold")
ax2.set_ylabel("Patient Count")
ax2.set_ylim(0, max(bin_counts) * 1.18)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
for bar, val in zip(bars_b, bin_counts):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 1000,
             f"{val:,}\n({val/len(prep_df)*100:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

plt.tight_layout()
save(fig, "fig4_target_formulations.png")
print("All 4 preprocessing report figures generated successfully.")
