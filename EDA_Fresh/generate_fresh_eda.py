"""
=============================================================================
  FRESH TYPICAL EDA PLOTS — Diabetes 130-US Hospitals (Preprocessed)
  Rule: 1 plot per image (or 2 side-by-side when meaningfully paired)
  Output: Dataset/EDA_Fresh/
=============================================================================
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
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = r"c:\Users\golla\OneDrive\Documents\CAREER\CRRao Internship\Major -Project\Dataset"
DATA = os.path.join(BASE, "eda-version-2", "diabetic_preprocessed.csv")
OUT  = os.path.join(BASE, "EDA_Fresh")
os.makedirs(OUT, exist_ok=True)

TARGET = "readmitted"
CATS   = ["<30", ">30", "NO"]
PAL    = {"<30": "#C0392B", ">30": "#E67E22", "NO": "#27AE60"}
PAL3   = [PAL[c] for c in CATS]

sns.set_theme(style="white", font_scale=1.08)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.titlesize": 13.5,
    "axes.labelsize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "font.family": "DejaVu Sans",
})

def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {name}")

def get_ohe_label(df, prefix):
    cols = [c for c in df.columns if c.startswith(prefix)]
    return df[cols].idxmax(axis=1).str.replace(prefix, "", regex=False)

print("Loading preprocessed data...")
df = pd.read_csv(DATA)
print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")

df["_primary_dx"] = get_ohe_label(df, "diag_group_1_")
df["_discharge"]  = get_ohe_label(df, "discharge_disposition_")

age_bracket_map = {
    5: "[0-10)", 15: "[10-20)", 25: "[20-30)", 35: "[30-40)",
    45: "[40-50)", 55: "[50-60)", 65: "[60-70)", 75: "[70-80)",
    85: "[80-90)", 95: "[90-100)"
}
age_order = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
             "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
df["age_bracket"] = df["age"].map(age_bracket_map)

counts = df[TARGET].value_counts()

# ── 01. Target Distribution (Bar + Donut side-by-side) ───────────────────────
vals = [counts.get(c, 0) for c in CATS]
labels_nice = ["<30 days\n(Early)", ">30 days\n(Late)", "NO\n(Not Readmitted)"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Target Variable Distribution — Hospital Readmission (n = 69,990)",
             fontsize=14.5, fontweight="bold", y=1.02)

bars = ax1.bar(labels_nice, vals, color=PAL3, width=0.55, edgecolor="white", linewidth=1.2)
ax1.set_title("Encounter Count per Class", fontweight="bold")
ax1.set_ylabel("Number of Patients")
ax1.set_ylim(0, max(vals) * 1.18)
for bar, v in zip(bars, vals):
    ax1.text(bar.get_x() + bar.get_width()/2, v + 700,
             f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center", va="bottom",
             fontsize=10, fontweight="bold")

wedges, texts, autos = ax2.pie(
    vals, labels=labels_nice, colors=PAL3, autopct="%1.1f%%", startangle=90,
    wedgeprops=dict(width=0.52, edgecolor="white", linewidth=2),
    pctdistance=0.74, labeldistance=1.12
)
for a in autos:
    a.set_fontweight("bold")
    a.set_fontsize(10)
ax2.set_title("Proportional Class Share", fontweight="bold")
ax2.text(0, 0, f"n = {len(df):,}", ha="center", va="center", fontsize=11, fontweight="bold", color="#333333")

plt.tight_layout()
save(fig, "01_target_distribution.png")

# ── 02. Age Distribution (Counts + Early Readmission Rate side-by-side) ──────
ct_age = pd.crosstab(df["age_bracket"], df[TARGET]).reindex(age_order, fill_value=0)[CATS]
early_rate_age = df.groupby("age_bracket").apply(lambda g: (g[TARGET] == "<30").mean() * 100).reindex(age_order)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
fig.suptitle("Patient Age Distribution & Early Readmission (<30d) Rate",
             fontsize=14.5, fontweight="bold", y=1.02)

ct_age.plot(kind="bar", stacked=True, ax=ax1, color=PAL3, edgecolor="white", linewidth=0.5, width=0.75)
ax1.set_title("Patient Count by Age Bracket", fontweight="bold")
ax1.set_xlabel("Age Bracket (years)")
ax1.set_ylabel("Patient Count")
ax1.tick_params(axis="x", rotation=40)
ax1.legend(title="Readmitted", fontsize=9)

bar_colors = plt.cm.Reds(np.linspace(0.3, 0.85, len(age_order)))
bars_a = ax2.bar(age_order, early_rate_age, color=bar_colors, edgecolor="white", width=0.7)
ax2.set_title("Early Readmission (<30d) Rate by Age", fontweight="bold")
ax2.set_xlabel("Age Bracket (years)")
ax2.set_ylabel("Early Readmission Rate (%)")
ax2.tick_params(axis="x", rotation=40)
ax2.set_ylim(0, max(early_rate_age.dropna()) * 1.2)
for i, v in enumerate(early_rate_age):
    if not np.isnan(v):
        ax2.text(i, v + 0.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

plt.tight_layout()
save(fig, "02_age_distribution.png")

# ── 03. Time in Hospital Distribution (Single Plot) ──────────────────────────
fig, ax = plt.subplots(figsize=(10, 5.5))
for cat in CATS:
    sub = df[df[TARGET] == cat]["time_in_hospital"].dropna()
    sns.kdeplot(sub, ax=ax, color=PAL[cat], label=f"{cat} (mean={sub.mean():.2f}d)",
                linewidth=2.4, fill=True, alpha=0.18)
ax.set_title("Length of Stay (Time in Hospital) by Readmission Status", fontweight="bold")
ax.set_xlabel("Time in Hospital (days)")
ax.set_ylabel("Density")
ax.set_xlim(1, 14)
ax.legend(title="Readmitted", fontsize=10)
plt.tight_layout()
save(fig, "03_time_in_hospital_kde.png")

# ── 04. Number of Lab Procedures Distribution (Single Plot) ──────────────────
fig, ax = plt.subplots(figsize=(10, 5.5))
for cat in CATS:
    sub = df[df[TARGET] == cat]["num_lab_procedures"].dropna()
    sns.kdeplot(sub, ax=ax, color=PAL[cat], label=f"{cat} (mean={sub.mean():.1f})",
                linewidth=2.4, fill=True, alpha=0.18)
ax.set_title("Number of Lab Procedures by Readmission Status", fontweight="bold")
ax.set_xlabel("Number of Lab Procedures")
ax.set_ylabel("Density")
ax.legend(title="Readmitted", fontsize=10)
plt.tight_layout()
save(fig, "04_num_lab_procedures_kde.png")

# ── 05. Number of Medications Distribution (Single Plot) ─────────────────────
fig, ax = plt.subplots(figsize=(10, 5.5))
for cat in CATS:
    sub = df[df[TARGET] == cat]["num_medications"].dropna()
    sns.kdeplot(sub, ax=ax, color=PAL[cat], label=f"{cat} (mean={sub.mean():.1f})",
                linewidth=2.4, fill=True, alpha=0.18)
ax.set_title("Number of Medications Administered by Readmission Status", fontweight="bold")
ax.set_xlabel("Number of Medications")
ax.set_ylabel("Density")
ax.legend(title="Readmitted", fontsize=10)
plt.tight_layout()
save(fig, "05_num_medications_kde.png")

# ── 06. Boxplots: Time in Hospital & Medications (2 side-by-side) ────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
fig.suptitle("Spread & Outliers of Key Numeric Features by Readmission",
             fontsize=14.5, fontweight="bold", y=1.02)

for ax, col, ylabel in [
    (ax1, "time_in_hospital", "Time in Hospital (days)"),
    (ax2, "num_medications", "Number of Medications")
]:
    sns.boxplot(data=df, x=TARGET, y=col, order=CATS, palette=PAL, ax=ax,
                width=0.5, fliersize=2, flierprops=dict(alpha=0.25))
    ax.set_title(ylabel, fontweight="bold")
    ax.set_xlabel("Readmission Status")
    ax.set_ylabel(ylabel)
    ax.set_xticklabels(["<30 days", ">30 days", "Not Readmitted"])

plt.tight_layout()
save(fig, "06_numeric_boxplots.png")

# ── 07. Prior Inpatient Visits vs Readmission Risk (Single Plot) ─────────────
df["inpatient_bin"] = pd.cut(df["number_inpatient"], bins=[-1, 0, 1, 2, 100],
                             labels=["0 visits", "1 visit", "2 visits", "3+ visits"])
ip_ct = pd.crosstab(df["inpatient_bin"], df[TARGET])[CATS]
ip_pct = ip_ct.div(ip_ct.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(10, 5.5))
ip_pct.plot(kind="bar", ax=ax, color=PAL3, edgecolor="white", width=0.65, rot=0)
ax.set_title("Readmission Risk by Prior Inpatient Visits (Strongest Predictor)", fontweight="bold")
ax.set_xlabel("Prior Inpatient Visits (Preceding Year)")
ax.set_ylabel("Percentage (%)")
ax.set_ylim(0, 75)
ax.legend(title="Readmitted", fontsize=10)
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", fontsize=8.5, padding=2)
plt.tight_layout()
save(fig, "07_prior_inpatient_risk.png")

# ── 08. Primary Diagnosis (Top 10 ICD-9 Groups) vs Readmission (Single Plot) ─
top_dx = df["_primary_dx"].value_counts().head(10).index
dx_ct = pd.crosstab(df["_primary_dx"], df[TARGET]).reindex(top_dx)[CATS]
dx_pct = dx_ct.div(dx_ct.sum(axis=1), axis=0) * 100
dx_pct = dx_pct.sort_values("<30", ascending=True)

fig, ax = plt.subplots(figsize=(11, 6.5))
dx_pct.plot(kind="barh", stacked=True, ax=ax, color=PAL3, edgecolor="white", width=0.7)
ax.set_title("Readmission Breakdown Across Top 10 Primary Diagnosis Groups (ICD-9)", fontweight="bold")
ax.set_xlabel("Percentage (%)")
ax.set_ylabel("")
ax.set_xlim(0, 100)
ax.legend(title="Readmitted", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9.5)
for i, (idx_name, row) in enumerate(dx_pct.iterrows()):
    ax.text(row["<30"] / 2, i, f"{row['<30']:.1f}%", va="center", ha="center",
            color="white", fontsize=8.5, fontweight="bold")
plt.tight_layout()
save(fig, "08_primary_diagnosis_vs_readmission.png")

# ── 09. Discharge Disposition vs Readmission (Single Plot) ───────────────────
top_dis = df["_discharge"].value_counts().head(8).index
dis_ct = pd.crosstab(df["_discharge"], df[TARGET]).reindex(top_dis)[CATS]
dis_pct = dis_ct.div(dis_ct.sum(axis=1), axis=0) * 100
dis_pct = dis_pct.sort_values("<30", ascending=True)

fig, ax = plt.subplots(figsize=(11, 6))
dis_pct.plot(kind="barh", stacked=True, ax=ax, color=PAL3, edgecolor="white", width=0.68)
ax.set_title("Readmission Breakdown by Discharge Disposition (Top 8)", fontweight="bold")
ax.set_xlabel("Percentage (%)")
ax.set_ylabel("")
ax.set_xlim(0, 100)
ax.legend(title="Readmitted", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9.5)
for i, (_, row) in enumerate(dis_pct.iterrows()):
    ax.text(row["<30"] / 2, i, f"{row['<30']:.1f}%", va="center", ha="center",
            color="white", fontsize=8.5, fontweight="bold")
plt.tight_layout()
save(fig, "09_discharge_disposition_vs_readmission.png")

# ── 10. Clinical Lab Tests: Glucose & HbA1c (2 side-by-side) ─────────────────
glu_map = {0: "Not Tested", 1: "Normal", 2: ">200", 3: ">300"}
a1c_map = {0: "Not Tested", 1: "Normal", 2: ">7%", 3: ">8%"}

df["_glu_lbl"] = df["max_glu_serum"].map(glu_map)
df["_a1c_lbl"] = df["A1Cresult"].map(a1c_map)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle("Clinical Lab Results vs Readmission Status", fontsize=14.5, fontweight="bold", y=1.02)

for ax, col, order, title in [
    (ax1, "_glu_lbl", ["Not Tested", "Normal", ">200", ">300"], "Max Glucose Serum Test"),
    (ax2, "_a1c_lbl", ["Not Tested", "Normal", ">7%", ">8%"], "HbA1c (A1C) Test Result")
]:
    ct = pd.crosstab(df[col], df[TARGET]).reindex(order)[CATS]
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    ct_pct.plot(kind="bar", ax=ax, color=PAL3, edgecolor="white", width=0.68, rot=0)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 75)
    ax.legend(title="Readmitted", fontsize=8.5)

plt.tight_layout()
save(fig, "10_clinical_labs_vs_readmission.png")

# ── 11. Medication Change & Insulin Pattern (2 side-by-side) ─────────────────
df["_chg_lbl"] = df["change"].map({0: "No Change", 1: "Changed"})
df["_ins_lbl"] = df["insulin_change"].map({0: "Not Prescribed", 1: "Steady", 2: "Up / Down"})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle("Medication Adjustment & Insulin Pattern vs Readmission",
             fontsize=14.5, fontweight="bold", y=1.02)

for ax, col, order, title in [
    (ax1, "_chg_lbl", ["No Change", "Changed"], "Any Diabetes Med Dosage Change"),
    (ax2, "_ins_lbl", ["Not Prescribed", "Steady", "Up / Down"], "Insulin Regimen")
]:
    ct = pd.crosstab(df[col], df[TARGET]).reindex(order)[CATS]
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    ct_pct.plot(kind="bar", ax=ax, color=PAL3, edgecolor="white", width=0.6, rot=0)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 75)
    ax.legend(title="Readmitted", fontsize=8.5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=8, padding=2)

plt.tight_layout()
save(fig, "11_medication_and_insulin.png")

# ── 12. Correlation Heatmap (Single Plot) ────────────────────────────────────
corr_cols = [
    "age", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses", "num_meds_prescribed",
    "num_meds_changed", "max_glu_serum", "A1Cresult",
    "change", "diabetesMed", "insulin_change", "readmitted_code"
]
corr_lbl = [
    "Age", "Hosp. Days", "Lab Procs", "Procedures",
    "Medications", "Outpatient", "Emergency",
    "Inpatient", "Diagnoses", "Meds Rx'd",
    "Meds Changed", "Glucose", "A1C",
    "Med Change", "Diabetic Med", "Insulin", "Readmitted"
]
corr_m = df[corr_cols].corr()
corr_m.index = corr_lbl
corr_m.columns = corr_lbl

mask = np.triu(np.ones_like(corr_m, dtype=bool))
fig, ax = plt.subplots(figsize=(13, 10))
sns.heatmap(corr_m, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-0.6, vmax=0.6, linewidths=0.4, linecolor="#eeeeee",
            annot_kws={"size": 8}, cbar_kws={"shrink": 0.75, "label": "Pearson r"}, ax=ax)
ax.set_title("Feature Correlation Heatmap (Numeric & Ordinal Features)", fontweight="bold", pad=12)
ax.tick_params(axis="x", rotation=45, labelsize=9.5)
ax.tick_params(axis="y", rotation=0, labelsize=9.5)
plt.tight_layout()
save(fig, "12_correlation_heatmap.png")

# ── 13. Statistical Feature Importance (Kruskal-Wallis H, Single Plot) ───────
kw_feats = [
    ("number_inpatient", "Prior Inpatient Visits"),
    ("number_diagnoses", "Number of Diagnoses"),
    ("number_emergency", "Prior Emergency Visits"),
    ("number_outpatient", "Prior Outpatient Visits"),
    ("time_in_hospital", "Time in Hospital"),
    ("age", "Patient Age"),
    ("num_medications", "Number of Medications"),
    ("num_lab_procedures", "Lab Procedures"),
    ("num_meds_prescribed", "Diabetes Meds Prescribed"),
    ("num_procedures", "Non-Lab Procedures"),
]
kw_rows = []
for col, lbl in kw_feats:
    groups = [df[df[TARGET] == c][col].dropna().values for c in CATS]
    H, p = stats.kruskal(*groups)
    kw_rows.append({"Feature": lbl, "H": H, "p": p})
kw_df = pd.DataFrame(kw_rows).sort_values("H", ascending=True)

fig, ax = plt.subplots(figsize=(10.5, 6))
colors_h = plt.cm.Reds(np.linspace(0.35, 0.9, len(kw_df)))
bars_h = ax.barh(kw_df["Feature"], kw_df["H"], color=colors_h, height=0.65, edgecolor="white")
ax.set_title("Statistical Feature Importance (Kruskal-Wallis H Statistic vs. Readmission)",
             fontweight="bold")
ax.set_xlabel("Kruskal-Wallis H Statistic (Higher = Stronger Class Separation)")
ax.set_xlim(0, kw_df["H"].max() * 1.18)
for bar, h_val in zip(bars_h, kw_df["H"]):
    ax.text(h_val + 20, bar.get_y() + bar.get_height()/2,
            f"H = {h_val:.1f} (p < 0.001)", va="center", fontsize=9, fontweight="bold")
plt.tight_layout()
save(fig, "13_feature_importance_kruskal.png")

# ── 14. PCA Projection & Scree Plot (2 side-by-side) ─────────────────────────
pca_cols = [
    "age", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses", "num_meds_prescribed",
    "num_meds_changed", "max_glu_serum", "A1Cresult", "change",
    "diabetesMed", "insulin_change"
]
X_scaled = StandardScaler().fit_transform(df[pca_cols].values)
pca_full = PCA(random_state=42).fit(X_scaled)
X_pca = pca_full.transform(X_scaled)[:, :2]
evr = pca_full.explained_variance_ratio_
cumev = np.cumsum(evr)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle("PCA Dimensionality Reduction & Explained Variance",
             fontsize=14.5, fontweight="bold", y=1.02)

for cat in CATS:
    m = (df[TARGET] == cat).values
    ax1.scatter(X_pca[m, 0], X_pca[m, 1], c=PAL[cat], alpha=0.25, s=8, edgecolors="none", label=cat)
ax1.set_title(f"2D PCA Projection (PC1={evr[0]*100:.1f}%, PC2={evr[1]*100:.1f}%)", fontweight="bold")
ax1.set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
ax1.set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
ax1.legend(title="Readmitted", markerscale=3, fontsize=9)

n_show = 12
ax2.bar(range(1, n_show + 1), evr[:n_show] * 100, color="#3498DB", alpha=0.85, edgecolor="white")
ax2_t = ax2.twinx()
ax2_t.plot(range(1, n_show + 1), cumev[:n_show] * 100, color="#C0392B", marker="o", linewidth=2)
ax2_t.axhline(80, color="gray", linestyle="--", linewidth=1.2)
ax2_t.text(n_show - 0.5, 81.5, "80% threshold", fontsize=8.5, color="gray", ha="right")
ax2.set_title("PCA Scree Plot", fontweight="bold")
ax2.set_xlabel("Principal Component")
ax2.set_ylabel("Explained Variance (%)")
ax2_t.set_ylabel("Cumulative Variance (%)", color="#C0392B")
ax2.set_xticks(range(1, n_show + 1))

plt.tight_layout()
save(fig, "14_pca_analysis.png")

# ── 15. t-SNE 2D Projection (Single Plot) ────────────────────────────────────
rng = np.random.default_rng(42)
idx = rng.choice(len(X_scaled), size=8000, replace=False)
tsne = TSNE(n_components=2, perplexity=40, max_iter=1200, learning_rate="auto",
            init="pca", random_state=42, n_jobs=-1)
X_tsne = tsne.fit_transform(X_scaled[idx])
y_tsne = df[TARGET].values[idx]

fig, ax = plt.subplots(figsize=(10, 7))
for cat in CATS:
    m = y_tsne == cat
    ax.scatter(X_tsne[m, 0], X_tsne[m, 1], c=PAL[cat], alpha=0.4, s=12, edgecolors="none",
               label=f"{cat} (n={m.sum():,})")
ax.set_title("t-SNE 2D Embedding by Readmission Status (n = 8,000 Sample)", fontweight="bold")
ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.legend(title="Readmitted", markerscale=2.5, fontsize=10, framealpha=0.9)
ax.annotate(f"perplexity=40 | iter=1,200 | KL-divergence={tsne.kl_divergence_:.3f}",
            xy=(0.01, 0.01), xycoords="axes fraction", fontsize=8.5, color="gray",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
plt.tight_layout()
save(fig, "15_tsne_clustering.png")

print(f"\nDone! Generated {len(os.listdir(OUT)) - 1} plots in {OUT}")
