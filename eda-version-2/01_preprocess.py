"""
=============================================================================
  PREPROCESSING PIPELINE — Diabetes 130-US Hospitals Dataset (1999–2008)
  UCI ML Repository — 101,766 encounters × 50 features
=============================================================================
  Steps:
    1.  Load raw data & replace '?' with NaN
    2.  Remove deceased / hospice patients (non-predictive leakage)
    3.  Deduplicate: keep first encounter per patient
    4.  Drop near-useless columns (ID columns, >90% missing)
    5.  Map IDS integer codes to human-readable labels
    6.  Fill / impute remaining missing values
    7.  Group ICD-9 diagnosis codes into clinical categories
    8.  Engineer medication features (prescribed count, change count)
    9.  Encode categorical columns (ordinal + one-hot)
   10.  Save clean CSV
=============================================================================
"""

import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
RAW        = r"c:\Users\golla\OneDrive\Documents\CAREER\CRRao Internship\Major -Project\Dataset\diabetic_data.csv"
IDS_PATH   = r"c:\Users\golla\OneDrive\Documents\CAREER\CRRao Internship\Major -Project\Dataset\IDS_mapping.csv"
OUT_DIR    = r"c:\Users\golla\OneDrive\Documents\CAREER\CRRao Internship\Major -Project\Dataset\eda-version-2"
OUT_CSV    = os.path.join(OUT_DIR, "diabetic_preprocessed.csv")
LOG_DIR    = os.path.join(OUT_DIR, "EDA_Statistics")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

def banner(msg):
    print(f"\n{'='*70}\n{msg}\n{'='*70}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load & initial clean
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 1 — LOAD & INITIAL CLEAN")
df = pd.read_csv(RAW)
df.replace("?", np.nan, inplace=True)
print(f"Raw shape: {df.shape[0]:,} rows × {df.shape[1]} cols")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Remove deceased / hospice patients (leakage — they can't be readmitted)
# discharge_disposition_id: 11=Expired, 13=Hospice/home, 14=Hospice/facility,
#                            19=Expired at home (Medicaid), 20=Expired in facility, 21=Expired unknown
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 2 — REMOVE DECEASED / HOSPICE PATIENTS")
deceased_ids = {11, 13, 14, 19, 20, 21}
df["discharge_disposition_id"] = pd.to_numeric(df["discharge_disposition_id"], errors="coerce")
mask_alive = ~df["discharge_disposition_id"].isin(deceased_ids)
removed_deceased = (~mask_alive).sum()
df = df[mask_alive].copy()
print(f"  Removed {removed_deceased:,} deceased/hospice records → {df.shape[0]:,} remain")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Deduplicate: keep FIRST encounter per patient
# (many patients have multiple visits; we avoid data leakage across encounters)
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 3 — DEDUPLICATE (FIRST ENCOUNTER PER PATIENT)")
n_before = len(df)
df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")
print(f"  Removed {n_before - len(df):,} duplicate encounters → {len(df):,} unique patients remain")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Drop columns
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 4 — DROP COLUMNS")

drop_cols = [
    "encounter_id",           # unique ID — not a feature
    "patient_nbr",            # unique ID — not a feature
    "weight",                 # 97% missing — unrecoverable
    "payer_code",             # 40% missing, indirect proxy
    "medical_specialty",      # 49% missing — too sparse for reliable encoding
    "examide",                # only 1 unique value ('No') in entire dataset
    "citoglipton",            # only 1 unique value ('No') in entire dataset
]

# Also drop diag columns AFTER we extract ICD groups (done in step 7)
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
print(f"  Dropped {len(drop_cols)} columns → {df.shape[1]} columns remain")
print(f"  Dropped: {drop_cols}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Map IDS integer codes to labels
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 5 — MAP IDS CODES TO LABELS")

ids_raw = pd.read_csv(IDS_PATH)

def parse_ids_mapping(ids_raw):
    section = "admit" if str(ids_raw.columns[0]) == "admission_type_id" else None
    admit_map, discharge_map, source_map = {}, {}, {}
    for _, row in ids_raw.iterrows():
        key, val = row.iloc[0], row.iloc[1]
        if str(key) == "admission_type_id":        section = "admit";    continue
        elif str(key) == "discharge_disposition_id": section = "discharge"; continue
        elif str(key) == "admission_source_id":      section = "source";    continue
        try:
            k = int(float(key))
            if section == "admit"    and pd.notna(val): admit_map[k]    = str(val)
            if section == "discharge" and pd.notna(val): discharge_map[k] = str(val)
            if section == "source"   and pd.notna(val): source_map[k]   = str(val)
        except (ValueError, TypeError):
            pass
    return admit_map, discharge_map, source_map

admit_map, discharge_map, source_map = parse_ids_mapping(ids_raw)

for col_id, mapping, new_col in [
    ("admission_type_id",       admit_map,    "admission_type"),
    ("discharge_disposition_id", discharge_map, "discharge_disposition"),
    ("admission_source_id",     source_map,   "admission_source"),
]:
    df[col_id] = pd.to_numeric(df[col_id], errors="coerce")
    df[new_col] = df[col_id].map(lambda x: mapping.get(int(x), "Other") if pd.notna(x) else "Unknown")
    df.drop(columns=[col_id], inplace=True)

# Simplify admission_type into 4 broad categories
def simplify_admission(label):
    label = str(label).lower()
    if "emergency"    in label: return "Emergency"
    if "urgent"       in label: return "Urgent"
    if "elective"     in label: return "Elective"
    if "newborn"      in label: return "Newborn"
    return "Other"

# Simplify discharge_disposition into key groups
def simplify_discharge(label):
    label = str(label).lower()
    if "home" in label and "health" not in label: return "Home"
    if "home health"  in label: return "Home Health"
    if "snf" in label or "skilled nursing" in label: return "SNF"
    if "transfer"     in label: return "Transfer"
    if "left ama"     in label: return "Left AMA"
    if "inpatient"    in label: return "Inpatient"
    if "outpatient"   in label: return "Outpatient Services"
    if "rehab"        in label: return "Rehab"
    if "long term"    in label: return "Long Term Care"
    return "Other"

# Simplify admission source
def simplify_source(label):
    label = str(label).lower()
    if "emergency"    in label: return "Emergency Room"
    if "physician"    in label: return "Physician Referral"
    if "clinic"       in label: return "Clinic Referral"
    if "transfer"     in label: return "Transfer"
    if "hmo"          in label: return "HMO Referral"
    return "Other"

df["admission_type"]       = df["admission_type"].apply(simplify_admission)
df["discharge_disposition"] = df["discharge_disposition"].apply(simplify_discharge)
df["admission_source"]     = df["admission_source"].apply(simplify_source)

print("  Mapped and simplified: admission_type, discharge_disposition, admission_source")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Age bracket → ordinal midpoint
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 6 — AGE ENCODING & MISSING VALUE HANDLING")

age_map = {
    "[0-10)": 5,  "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
    "[80-90)": 85, "[90-100)": 95
}
df["age"] = df["age"].map(age_map)
print(f"  Age converted to midpoint values: {sorted(df['age'].unique())}")

# Gender — keep Male/Female, map Unknown/Invalid → NaN then mode-fill
df["gender"] = df["gender"].replace("Unknown/Invalid", np.nan)
df["gender"].fillna(df["gender"].mode()[0], inplace=True)

# Race — fill NaN with mode
df["race"].fillna(df["race"].mode()[0], inplace=True)
print(f"  Race missing filled with mode: '{df['race'].mode()[0]}'")

# max_glu_serum & A1Cresult — NaN means "Not tested" → fill as category "None"
df["max_glu_serum"] = df["max_glu_serum"].fillna("None")
df["A1Cresult"]     = df["A1Cresult"].fillna("None")
print("  max_glu_serum & A1Cresult NaN → 'None' (not tested)")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — ICD-9 Diagnosis Code Grouping
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 7 — ICD-9 DIAGNOSIS CODE GROUPING")

def icd9_to_group(code):
    """Map an ICD-9 code string to a broad clinical category."""
    if pd.isna(code) or str(code).strip() == "":
        return "Unknown"
    code = str(code).strip().upper()
    if code.startswith("V"): return "Supplementary/External"
    if code.startswith("E"): return "Supplementary/External"
    try:
        c = float(code)
    except ValueError:
        return "Other"
    if 390  <= c <= 459  or c == 785: return "Circulatory"
    if 460  <= c <= 519  or c == 786: return "Respiratory"
    if 520  <= c <= 579  or c == 787: return "Digestive"
    if 250  <= c < 251:               return "Diabetes"
    if 800  <= c <= 999:              return "Injury/Poisoning"
    if 710  <= c <= 739:              return "Musculoskeletal"
    if 580  <= c <= 629  or c == 788: return "Genitourinary"
    if 140  <= c <= 239:              return "Neoplasms"
    if 240  <= c <= 279:              return "Endocrine/Metabolic"
    if 680  <= c <= 709  or c == 782: return "Skin"
    if 1    <= c <= 139:              return "Infectious/Parasitic"
    if 290  <= c <= 319:              return "Mental Disorders"
    if 320  <= c <= 389:              return "Nervous System"
    if 630  <= c <= 679:              return "Pregnancy/Childbirth"
    return "Other"

for d in ["diag_1", "diag_2", "diag_3"]:
    df[d.replace("diag_", "diag_group_")] = df[d].apply(icd9_to_group)

# Drop raw diag codes (too many unique values, not directly usable)
df.drop(columns=["diag_1", "diag_2", "diag_3"], inplace=True)
print("  ICD-9 codes grouped → diag_group_1, diag_group_2, diag_group_3")
print(f"  Primary diagnosis (diag_group_1) distribution:\n{df['diag_group_1'].value_counts().to_string()}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — Medication Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 8 — MEDICATION FEATURE ENGINEERING")

MED_COLS = [
    "metformin","repaglinide","nateglinide","chlorpropamide","glimepiride",
    "acetohexamide","glipizide","glyburide","tolbutamide","pioglitazone",
    "rosiglitazone","acarbose","miglitol","troglitazone","tolazamide",
    "insulin","glyburide-metformin","glipizide-metformin",
    "glimepiride-pioglitazone","metformin-rosiglitazone","metformin-pioglitazone"
]

# Aggregate: total prescribed count and total changed count
df["num_meds_prescribed"] = df[MED_COLS].apply(
    lambda row: (row != "No").sum(), axis=1)
df["num_meds_changed"]    = df[MED_COLS].apply(
    lambda row: row.isin(["Up","Down"]).sum(), axis=1)

# Keep only high-use meds as binary (prescribed=1 / not=0)
# Top 5 by prescription rate
top_meds_keep = ["insulin","metformin","glipizide","glyburide","pioglitazone"]
for m in top_meds_keep:
    df[f"med_{m}"] = (df[m] != "No").astype(int)

# Insulin specifically: encode ordinal dosage change
insulin_map = {"No": 0, "Steady": 1, "Up": 2, "Down": 2}
df["insulin_change"] = df["insulin"].map(lambda x: insulin_map.get(str(x), 0))

# Drop raw medication columns (replaced by aggregates + top-meds binary)
df.drop(columns=MED_COLS, inplace=True)
print(f"  Created: num_meds_prescribed, num_meds_changed, med_[5 top drugs], insulin_change")
print(f"  Avg meds prescribed: {df['num_meds_prescribed'].mean():.2f}")
print(f"  Avg meds changed   : {df['num_meds_changed'].mean():.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — Encode remaining categoricals
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 9 — ENCODE CATEGORICAL COLUMNS")

# Binary encodings
df["change"]      = (df["change"]      == "Ch").astype(int)
df["diabetesMed"] = (df["diabetesMed"] == "Yes").astype(int)
df["gender"]      = (df["gender"]      == "Male").astype(int)   # 1=Male, 0=Female

# Ordinal: max_glu_serum
glu_map = {"None": 0, "Norm": 1, ">200": 2, ">300": 3}
df["max_glu_serum"] = df["max_glu_serum"].map(glu_map).fillna(0).astype(int)

# Ordinal: A1Cresult
a1c_map = {"None": 0, "Norm": 1, ">7": 2, ">8": 3}
df["A1Cresult"] = df["A1Cresult"].map(a1c_map).fillna(0).astype(int)

# One-hot encode nominal categoricals
ohe_cols = ["race","admission_type","discharge_disposition",
            "admission_source",
            "diag_group_1","diag_group_2","diag_group_3"]

df = pd.get_dummies(df, columns=ohe_cols, drop_first=False, dtype=int)
print(f"  One-hot encoded: {ohe_cols}")
print(f"  Shape after encoding: {df.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 10 — Encode target variable & final checks
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 10 — TARGET ENCODING & FINAL CHECKS")

# Keep original string labels (useful for EDA)
# Also add numeric encoding: NO=0, >30=1, <30=2  (ordinal severity)
target_map = {"NO": 0, ">30": 1, "<30": 2}
df["readmitted_code"] = df["readmitted"].map(target_map)

# Binary target: early readmission (<30) vs not
df["early_readmission"] = (df["readmitted"] == "<30").astype(int)

# Ensure all numeric columns are correct dtype
for col in df.select_dtypes(include="bool").columns:
    df[col] = df[col].astype(int)

# Final missing check
remaining_missing = df.isnull().sum().sum()
print(f"  Remaining missing values: {remaining_missing}")
print(f"  Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\n  Target distribution:")
print(df["readmitted"].value_counts().to_string())
print(f"\n  Early readmission rate: {df['early_readmission'].mean()*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 11 — Save
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 11 — SAVE PREPROCESSED DATA")
df.to_csv(OUT_CSV, index=False)
print(f"  ✅ Saved: {OUT_CSV}")

# Save a preprocessing log
log = {
    "original_rows"         : 101766,
    "after_remove_deceased" : "~98k",
    "after_dedup"           : len(df),
    "dropped_columns"       : ", ".join(["encounter_id","patient_nbr","weight",
                                          "payer_code","medical_specialty",
                                          "examide","citoglipton"]),
    "age_encoding"          : "midpoint of bracket",
    "missing_race"          : "mode-filled",
    "missing_glu_a1c"       : "NaN → 'None' (not tested)",
    "diag_codes"            : "ICD-9 → 14 clinical categories",
    "medication_encoding"   : "aggregated to num_prescribed, num_changed, top-5 binary, insulin ordinal",
    "ohe_columns"           : str(ohe_cols),
    "target_original"       : "readmitted (<30 / >30 / NO)",
    "target_code"           : "readmitted_code (0/1/2)",
    "target_binary"         : "early_readmission (0/1)",
    "final_shape"           : f"{df.shape[0]} × {df.shape[1]}"
}
pd.Series(log).to_csv(os.path.join(LOG_DIR, "00_preprocessing_log.csv"), header=False)
print(f"  ✅ Preprocessing log saved.")

banner("✅  PREPROCESSING COMPLETE")
print(f"\n  Clean dataset → {OUT_CSV}")
print(f"  Columns: {df.shape[1]}")
print(f"\n  Column list:")
for i, c in enumerate(df.columns, 1):
    print(f"    {i:3d}. {c}")
