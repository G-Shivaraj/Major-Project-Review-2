# Data Preprocessing Documentation — Diabetes 130-US Hospitals Dataset (1999–2008)

> **Dataset Source:** UCI Machine Learning Repository — *Diabetes 130-US Hospitals for Years 1999–2008*  
> **Raw Input:** `diabetic_data.csv` (`101,766` encounters × `50` attributes) + `IDS_mapping.csv`  
> **Preprocessed Output:** `eda-version-2/diabetic_preprocessed.csv` (`69,990` unique patients × `100` features, `0` missing values)  
> **Pipeline Script:** `eda-version-2/01_preprocess.py`

---

## 1. Executive Summary

Clinical Electronic Health Record (EHR) datasets contain structural artifacts—such as placeholder missing tokens (`?`), duplicate patient encounters, ungrouped ICD-9 diagnostic codes, deceased patient records that cannot experience readmission, and sparse administrative attributes—that introduce data leakage and degrade downstream machine learning models.

To establish a leakage-free, reproducible modeling baseline, the raw dataset of **101,766 hospital encounters** was transformed through a 10-stage preprocessing pipeline into a clean analytical cohort of **69,990 independent patients** and **100 features** (including 3-class and binary readmission targets) with **zero missing values**.

---

## 2. End-to-End Preprocessing Pipeline

```mermaid
flowchart TD
    A["Raw Data: diabetic_data.csv<br/>(101,766 rows × 50 cols)"] --> B["Step 1: Replace '?' with NaN"]
    B --> C["Step 2: Exclude Deceased & Hospice<br/>(−2,423 rows → 99,343)"]
    C --> D["Step 3: Deduplicate to 1st Encounter<br/>per patient_nbr (−29,353 rows → 69,990)"]
    D --> E["Step 4: Drop ID, Zero-Variance &<br/>Sparse Cols (−7 cols → 43 cols)"]
    E --> F["Step 5: Map & Consolidate IDS Codes<br/>(Admission Type, Source, Discharge)"]
    F --> G["Step 6: Age Midpoints &<br/>Missing Value Imputation"]
    G --> H["Step 7: Group ICD-9 Codes into<br/>17 Clinical Categories (diag_1/2/3)"]
    H --> I["Step 8: Aggregate 21 Medications into<br/>Summary Counts & Top-5 Indicators"]
    I --> J["Step 9: Binary, Ordinal &<br/>One-Hot Encoding (98 cols)"]
    J --> K["Step 10: Encode Targets<br/>(readmitted_code & early_readmission)<br/>Final: 69,990 × 100 | 0 Missing"]
```

---

## 3. Sample Attrition & Feature Space Evolution

### 3.1 Record Retention Audit

| Pipeline Stage | Operation | Rows Removed | Rows Remaining | Retention (%) | Rationale |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **0. Raw Load** | Load `diabetic_data.csv` | — | 101,766 | 100.0% | Full 10-year clinical extract across 130 US hospitals |
| **1. Leakage Removal** | Exclude `discharge_disposition_id` $\in \{11, 13, 14, 19, 20, 21\}$ | 2,423 | 99,343 | 97.6% | Deceased/hospice patients cannot be readmitted; prevents deterministic target leakage |
| **2. Patient Deduplication** | Sort by `encounter_id`, keep `first` per `patient_nbr` | 29,353 | **69,990** | **68.8%** | Enforces row independence; prevents patient-level leakage across train/test splits and frequent-flyer bias |

![Data Attrition Funnel and Feature Space Evolution](images/fig1_data_attrition_funnel.png)

> **Methodological Note on Deduplication:** Removing repeat encounters does **not** eliminate readmission patterns, because each index encounter's `readmitted` label (`<30`, `>30`, `NO`) already records the subsequent readmission outcome, while `number_inpatient`, `number_emergency`, and `number_outpatient` capture prior utilization in the preceding year. *(For longitudinal/sequence modeling across multiple visits, all 99,343 encounters can be retained provided `GroupKFold` / `GroupShuffleSplit` on `patient_nbr` is used.)*

---

## 4. Missing Value Audit & Treatment Strategy

In the raw dataset, missing values were encoded as `"?"` (or `NaN` for unperformed lab tests). Across 101,766 raw rows, **9 columns** contained missing entries:

| Column | Missing Count | Missing (%) | Treatment Applied | Justification |
| :--- | ---: | ---: | :--- | :--- |
| `weight` | 98,569 | 96.86% | **Dropped** | Nearly absent; imputation would introduce severe artificial bias |
| `max_glu_serum` | 96,420 | 94.75% | **Encoded as `"None"` (0)** | Missingness is clinically informative (*test not ordered*) |
| `A1Cresult` | 84,748 | 83.28% | **Encoded as `"None"` (0)** | Missingness is clinically informative (*HbA1c not measured*) |
| `medical_specialty` | 49,949 | 49.08% | **Dropped** | Nearly half missing across 70+ specialty strings |
| `payer_code` | 40,256 | 39.56% | **Dropped** | Administrative billing code; high sparsity, non-clinical |
| `race` | 2,273 | 2.23% | **Mode Imputed (`Caucasian`)** | Low missingness (<2.5%); preserves all patient records |
| `diag_3` | 1,423 | 1.40% | **Grouped as `"Unknown"`** | Mapped seamlessly during ICD-9 clinical categorization |
| `diag_2` | 358 | 0.35% | **Grouped as `"Unknown"`** | Mapped seamlessly during ICD-9 clinical categorization |
| `diag_1` | 21 | 0.02% | **Grouped as `"Unknown"`** | Mapped seamlessly during ICD-9 clinical categorization |

![Missing Value Profile and Preprocessing Action Matrix](images/fig2_missing_value_strategy.png)

---

## 5. Dropped Features Summary

Seven columns were removed prior to encoding (`50` $\rightarrow$ `43` columns):

| Dropped Column(s) | Category | Reason for Removal |
| :--- | :--- | :--- |
| `encounter_id`, `patient_nbr` | Identifiers | Unique keys used only for deduplication; non-predictive |
| `weight`, `medical_specialty`, `payer_code` | High Sparsity | 40%–97% missing values |
| `examide`, `citoglipton` | Zero Variance | Constant value (`"No"`) for 100% of records; zero information gain |

---

## 6. Feature Engineering & Domain Consolidation

### 6.1 Administrative ID Mapping (`IDS_mapping.csv`)
Raw integer codes for admission and discharge were decoded using `IDS_mapping.csv` and consolidated into clean, interpretable categories:
* **`admission_type_id` $\rightarrow$ `admission_type`:** `Emergency`, `Urgent`, `Elective`, `Newborn`, `Other`
* **`discharge_disposition_id` $\rightarrow$ `discharge_disposition`:** `Home`, `Home Health`, `SNF` (Skilled Nursing Facility), `Transfer`, `Left AMA`, `Inpatient`, `Outpatient Services`, `Rehab`, `Long Term Care`, `Other`
* **`admission_source_id` $\rightarrow$ `admission_source`:** `Emergency Room`, `Physician Referral`, `Clinic Referral`, `Transfer`, `HMO Referral`, `Other`

### 6.2 ICD-9 Diagnosis Code Grouping
The dataset records up to three ICD-9 diagnosis codes (`diag_1`, `diag_2`, `diag_3`), spanning **700+ distinct codes**. To prevent extreme high-cardinality sparsity, each code was mapped to **17 clinical categories** (`diag_group_1`, `diag_group_2`, `diag_group_3`):

| ICD-9 Code Range | Clinical Category | Primary Dx Count (`n = 69,990`) | Share (%) |
| :--- | :--- | ---: | ---: |
| `390–459`, `785` | Circulatory | 21,390 | 30.6% |
| `460–519`, `786` | Respiratory | 9,491 | 13.6% |
| `520–579`, `787` | Digestive | 6,488 | 9.3% |
| `250.xx` | Diabetes | 5,748 | 8.2% |
| `800–999` | Injury / Poisoning | 4,696 | 6.7% |
| `710–739` | Musculoskeletal | 4,064 | 5.8% |
| `580–629`, `788` | Genitourinary | 3,441 | 4.9% |
| `140–239` | Neoplasms | 2,538 | 3.6% |
| Other ranges / `V`/`E` codes | Endocrine, Skin, Infectious, Mental, Nervous, Pregnancy, Supplementary, Other, Unknown | 12,134 | 17.3% |

### 6.3 Medication Feature Engineering
Instead of retaining 21 sparse 4-level medication columns (`No`, `Steady`, `Up`, `Down`), drug therapy was distilled into **8 dense clinical features**:
* **`num_meds_prescribed`**: Total active diabetes medications per patient (mean = `1.19`).
* **`num_meds_changed`**: Total medications with dosage adjustments (`Up` or `Down`, mean = `0.26`).
* **Top-5 Binary Indicators (`1`/`0`):** `med_insulin`, `med_metformin`, `med_glipizide`, `med_glyburide`, `med_pioglitazone`.
* **`insulin_change`**: Ordinal intensity (`0 = No`, `1 = Steady`, `2 = Up/Down`).

![Clinical Feature Consolidation and Target Shift](images/fig3_feature_engineering_impact.png)

---

## 7. Encoding & Final Schema

### 7.1 Feature Encoding Specification

| Feature(s) | Encoding Type | Mapping / Output |
| :--- | :--- | :--- |
| `age` | Ordinal Midpoint | `[0-10)` $\rightarrow 5$, `[10-20)` $\rightarrow 15$, $\dots$, `[90-100)` $\rightarrow 95$ |
| `gender` | Binary | `Male = 1`, `Female = 0` (`Unknown/Invalid` mode-filled) |
| `change`, `diabetesMed` | Binary | `Ch / Yes = 1`, `No = 0` |
| `max_glu_serum` | Ordinal | `None = 0`, `Norm = 1`, `>200 = 2`, `>300 = 3` |
| `A1Cresult` | Ordinal | `None = 0`, `Norm = 1`, `>7 = 2`, `>8 = 3` |
| `race`, `admission_type`, `discharge_disposition`, `admission_source`, `diag_group_1/2/3` | One-Hot Encoding | Binary indicator columns (`0`/`1`) |

### 7.2 Target Variable Formulations
To support both multiclass and binary classification tasks, three synchronized target representations are preserved in [`diabetic_preprocessed.csv`](file:///c:/Users/golla/OneDrive/Documents/CAREER/CRRao%20Internship/Major%20-Project/Dataset/eda-version-2/diabetic_preprocessed.csv):

| Class Label | `readmitted_code` | `early_readmission` | Clean Cohort Count | Share (%) |
| :--- | :---: | :---: | ---: | ---: |
| `NO` (Not Readmitted) | `0` | `0` | 41,479 | 59.26% |
| `>30` (Readmitted > 30 days) | `1` | `0` | 22,226 | 31.76% |
| `<30` (Early Readmission < 30 days) | `2` | `1` | **6,285** | **8.98%** |

![Final Target Variable Formulations](images/fig4_target_formulations.png)

---

## 8. Reproducibility & Output Artifacts

* **Preprocessing Script:** [`eda-version-2/01_preprocess.py`](../eda-version-2/01_preprocess.py)
* **Preprocessed Dataset:** [`eda-version-2/diabetic_preprocessed.csv`](../eda-version-2/diabetic_preprocessed.csv) (`69,990 × 100`, `0` missing values)
* **Audit Log:** [`eda-version-2/EDA_Statistics/00_preprocessing_log.csv`](../eda-version-2/EDA_Statistics/00_preprocessing_log.csv)
* **Post-Preprocessing EDA Script & Plots:** [`eda-version-2/02_eda_enhanced.py`](../eda-version-2/02_eda_enhanced.py) and [`eda-version-2/EDA_Plots/`](../eda-version-2/EDA_Plots/)
