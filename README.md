# Credit Risk Prediction

Machine Learning and Computer Vision (T5) · Module 1 · Week 14 · Option A

## Business problem

A bank wants to identify loans at risk of default. Each row describes a historical loan and its borrower. The binary target is `loan_status`. A value of `0` means the borrower repaid, and `1` means the borrower defaulted. The project compares K-Nearest Neighbors (KNN) and a Decision Tree, then uses the two confusion matrices to weigh missed defaults against false alarms.

## Executive summary

The source dataset contains **32,581 loans and 12 columns**, and **21.8%** of the loans defaulted. The age histogram and boxplots revealed implausible ages and employment lengths. The missing-value analysis identified employment length and interest rate as the only incomplete columns. After removing **165 exact duplicates** and **7 implausible records**, **32,409 loans** remained. These findings motivated the stratified split, training-only balancing, and separate imputation choices for the two incomplete fields.

**Recommended model: Decision Tree with a maximum depth of 7.** It had a higher test F1 for defaults and flagged 406 fewer repaid loans, while missing five more defaults than KNN.

| Best configuration | Test accuracy | Default recall | Default F1 | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| KNN, 9 neighbors | 82.7% | 76.8% | 0.660 | 794 | 329 |
| Decision Tree, depth 7 | 88.9% | 76.4% | 0.750 | 388 | 334 |

An incorrectly flagged borrower may be denied credit, costing the bank interest income. An undetected default may cost unrecovered principal and collections expenses. We assume missed defaults cost more per case. The tree has the lower total error cost if the average cost of a missed default is less than **81.2 times** the cost of a false alarm (406 avoided false positives divided by 5 additional false negatives). The course CSV does not contain the financial inputs needed to estimate that ratio.

## Project files

| Path | Contents |
|---|---|
| [notebooks/credit_risk.ipynb](notebooks/credit_risk.ipynb) | Six phases with explanations, code, plots, and saved results |
| [data/credit_risk_dataset.csv](data/credit_risk_dataset.csv) | Original [course dataset](https://drive.google.com/file/d/1R4WCMc_56lv3fMaDalUBAz5jSxeZOcwI/view) for Option A |
| [requirements.txt](requirements.txt) | Python dependencies for the notebook |
| [.gitignore](.gitignore) | Rules for the local virtual environment, notebook checkpoints, and course files outside Option A |

## How to run

The notebook was verified with **Python 3.13**. The CSV is already in the repository. Run these commands in PowerShell.

```powershell
git clone https://github.com/renan-leme/credit-risk-SCTEC.git
cd credit-risk-SCTEC
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m notebook notebooks/credit_risk.ipynb
```

If you are already in the project folder and `.venv` exists, start with the activation command. If PowerShell blocks the activation script, use the virtual environment's interpreter directly.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook notebooks/credit_risk.ipynb
```

In Jupyter, use the **Python 3 (ipykernel)** kernel from the virtual environment. Read each Markdown cell and press **Shift+Enter** to run the next cell. The cells share variables and must run in order. To reproduce the saved outputs in one pass, choose **Restart Kernel and Run All Cells**. Keep the notebook and CSV in their respective folders so the data-loading cell can find the file.

## Data dictionary

| Column | Meaning and role |
|---|---|
| `person_age` | Borrower's age in years |
| `person_income` | Borrower's annual income in currency units |
| `person_home_ownership` | Housing status, such as rent, own, or mortgage |
| `person_emp_length` | Employment length in years. Missing values filled with the training median |
| `loan_intent` | Stated purpose of the loan |
| `loan_grade` | Assigned loan grade |
| `loan_amnt` | Loan principal in currency units |
| `loan_int_rate` | Loan interest rate in percent. Missing values filled with the training mean |
| `loan_status` | Target, where `0` means repaid and `1` means defaulted |
| `loan_percent_income` | Source loan-to-income ratio on the 0–1 scale. Excluded from the predictors because the calculated ratio carries essentially the same information |
| `cb_person_default_on_file` | Whether the borrower's credit history shows a prior default |
| `cb_person_cred_hist_length` | Length of the borrower's credit history in years |
| `income_commitment` | Calculated income commitment in percent, `(loan_amnt / person_income) * 100` |

## Notebook walkthrough

| Phase | What to look for |
|---|---|
| 1. Exploratory data analysis | Dataset dimensions, column types, descriptive statistics, a class-count chart, an age histogram, and a Pearson correlation heatmap |
| 2. Cleaning | Exact duplicate removal, missing-value counts, outlier boxplots, the rules for implausible records, and the reasons for each training-only fill value |
| 3. Feature engineering | The required income-commitment calculation, checks for finite values, and comparison with the supplied ratio |
| 4. Preparation | An 80/20 stratified split with seed 42, one-hot encoding, random undersampling only on training data, and standardization only for continuous measurements used by KNN |
| 5. Modeling | KNN with 3, 5, 7, and 9 neighbors, and Decision Trees with depths 3, 5, 7, and unlimited. Train and test metrics show how each setting generalizes |
| 6. Evaluation | Classification reports and confusion matrices for the best setting in each family, with an explanation of the costs of false positives and false negatives |

The scaler is fitted on the balanced training data. The Decision Tree receives unscaled data. Both models are scored on the original training split and the original test split so the comparison uses similar class proportions. This notebook uses test F1 for class 1 to select each family's best configuration. Those scores describe the comparison on the given split.

## Version history

Development is organized into separate branches by phase. The `main` branch contains the integrated submission.

- `phase/eda` covers setup and data exploration.
- `phase/data-prep` covers cleaning, feature engineering, encoding, balancing, and scaling.
- `phase/modeling` covers the hyperparameter comparison.
- `phase/evaluation` covers the final evaluation and documentation.
- `phase/review` covers the notebook explanations and model comparison charts.
- `phase/scaling` covers the display of scaled means in scientific notation.
