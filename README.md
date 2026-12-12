# Santander Customer Transaction Prediction

Binary classification on Kaggle's
[Santander Customer Transaction Prediction](https://www.kaggle.com/competitions/santander-customer-transaction-prediction)
competition: predict which customers will make a specific transaction in the
future, regardless of the amount of money involved.

> **Status:** modelling complete. Final model: rank blend of an augmented count-feature LightGBM and a per-feature
> neural network, **0.9243 out-of-fold AUC** (raw-feature baseline 0.8991). Not yet submitted to Kaggle.

### Course requirements: where each one is covered

| Requirement | Where |
|---|---|
| 1a. Data exploration and visualization | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) |
| 1b. Data preprocessing | [`notebooks/02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) |
| 1c. At least 3 models, each trained ≥3 times with different features/parameters | 4 model families, 19 runs: logistic regression ×4 and Gaussian Naive Bayes ×3 ([`05_model_comparison`](notebooks/05_model_comparison.ipynb)), LightGBM ×9 ([`03_baselines`](notebooks/03_baselines.ipynb), [`04_count_features`](notebooks/04_count_features.ipynb), [`06_augmentation`](notebooks/06_augmentation.ipynb)), per-feature neural network ×3 ([`07_per_feature_nn`](notebooks/07_per_feature_nn.ipynb)) |
| 2. Paper (Abstract → References) | [`paper/main.tex`](paper/main.tex), IEEE conference format |

**Run order:** `01` → `07`. Each notebook explains every step in markdown cells. Notebooks `05`–`07` reuse the
out-of-fold predictions that `03` and `04` save to `artifacts/`.

---

## 1. The problem

Santander's data science team wants to know **whether a customer will make a
particular transaction** (yes/no). The data has the same structure as the real data
they use for this, but every feature is anonymized, so nothing about the columns
says what they mean.

- **Task type:** supervised binary classification (tabular data)
- **Target:** `target` ∈ {0, 1}, where 1 means the customer made the transaction
- **Output:** for each customer in the test set, the **probability** that `target = 1`
- **Competition dates:** February to April 2019 (about 8,800 teams, $65,000 prize pool)

## 2. The dataset

| File | Rows | Columns | Contents |
|---|---|---|---|
| `train.csv` | 200,000 | 202 | `ID_code`, `target`, `var_0` … `var_199` |
| `test.csv` | 200,000 | 201 | `ID_code`, `var_0` … `var_199` (no target) |
| `sample_submission.csv` | 200,000 | 2 | `ID_code`, `target` (submission template) |

### What the columns are

- **`ID_code`**: a row identifier such as `train_0` or `test_0`. It is not a feature.
- **`var_0` … `var_199`**: 200 anonymized, continuous numeric features. Their names
  and meanings are hidden, so domain knowledge can't help. Anything useful has to
  come from the data itself.
- **`target`**: the binary label (training set only).

### Properties worth knowing before modelling

| Property | What it means for the project |
|---|---|
| **Class imbalance**: only about **10%** of the training rows are positive (~20k of 200k) | Accuracy is useless here (always predicting 0 scores ~90%). Use stratified CV and a ranking metric. |
| **No missing values** | No imputation needed. |
| **The features are almost uncorrelated** with each other | Each feature carries its own signal. Feature interactions matter less than in most tabular data, which is why even Naive Bayes is a strong baseline. |
| **Train and test distributions match closely** for each feature | Plain stratified K-fold CV should track the leaderboard well. |
| **About half of `test.csv` is synthetic**: public kernels showed that ~100k test rows contain no value that is unique in its column, so they were likely generated from real rows | Only real rows are scored. This matters if you build features from the combined train and test data (see §4). |
| **How often a value repeats inside its column is predictive**, not just the value itself | The "magic" behind the top solutions was count/frequency features per variable (see §4). |

## 3. Evaluation

Submissions are scored with **ROC AUC** (area under the ROC curve) between the
predicted probability and the true target.

- AUC only depends on **ranking**: it is the probability that a randomly chosen
  positive gets a higher score than a randomly chosen negative. You don't need
  calibrated probabilities, just a good ordering.
- 0.5 = random guessing, 1.0 = perfect ranking.
- AUC doesn't depend on the class threshold, which suits the 10% positive rate.

**Submission format:**

```csv
ID_code,target
test_0,0.0731
test_1,0.2210
...
```

## 4. Expected outcomes

### Score targets

These are the rough AUC levels the community reached with each approach. They are
the milestones this project will try to reproduce and explain.

| Milestone | Approach | Approx. AUC |
|---|---|---|
| 0 | Random / constant prediction | 0.500 |
| 1 | Logistic regression on standardized raw features | ~0.86 |
| 2 | Gaussian Naive Bayes | ~0.89 |
| 3 | Tuned gradient boosting (LightGBM/XGBoost) on raw features | ~0.90 |
| 4 | Add per-feature **value-count / frequency** features, computed on train plus the *real* test rows | ~0.91–0.92 |
| 5 | Treat each of the 200 features as independent (per-feature models or shared-weight NN), then ensemble | ~0.92+ |
| — | 1st place on the private leaderboard (reference) | ~0.926 |

The jump from milestone 3 to milestone 5 is the interesting part of this
competition. The best models didn't come from more tuning. They came from
understanding **how the data was generated**.

### Deliverables

1. **EDA notebook**: class balance, per-feature distributions (train vs test),
   correlation matrix, unique-value counts, identifying the synthetic test rows.
2. **Baselines**: logistic regression and Naive Bayes, scored with stratified 5-fold CV AUC.
3. **Gradient boosting model**: LightGBM with a reproducible CV setup and
   out-of-fold predictions.
4. **Feature engineering**: frequency/count features and a measured, cross-validated
   effect on AUC.
5. **Final model + Kaggle submission**, with public and private leaderboard scores
   recorded here.
6. **Write-up**: what worked, what didn't, and why. Includes ROC curves and feature
   importance plots in `reports/figures/`.

### Skills this project shows

- Working with a heavily imbalanced binary target
- Choosing and understanding a ranking metric (ROC AUC)
- A cross-validation setup that matches the leaderboard
- Gradient-boosted trees on tabular data
- Feature engineering based on how the data was generated, plus leakage awareness
  (synthetic test rows)

## EDA findings

The full analysis is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb). It follows Seltman's four types of
EDA (univariate and multivariate, each non-graphical and graphical), the NIST/SEMATECH e-Handbook (it opens
with ranked questions and uses the 4-plot, bihistograms and confirmatory tests), and the EDA module of the
Applied AI Course.

| Question | What the data says |
|---|---|
| Is it clean? | Yes: no missing values, duplicates or constant columns. All features are floats with 4 decimals |
| Target balance | 10.05% positive (20,098 of 200,000), so use ROC AUC with stratified K-fold |
| Feature shape | Symmetric but **lighter-tailed than Gaussian** (negative excess kurtosis in 199 of 200 features); very few outliers; some features have a floor where values pile up (e.g. `var_81` ≈ 9.2) |
| Row order / leakage | None: flat run-sequence plots, lag-1 autocorrelation at chance level |
| Signal per feature | Weak: best univariate AUC 0.567 (`var_81`), max Cohen's d ≈ 0.26. 155 of 200 features have AUC > 0.51 |
| Feature correlation | Practically none: max \|r\| = 0.0098 across all 19,900 pairs (Pearson and Spearman); PCA needs 179 of 200 components for 90% variance |
| Train vs test | Same distribution (median KS statistic 0.003) |
| Synthetic test rows | Exactly **100,000** of the 200,000 test rows have no value unique in its column, so they are synthetic |
| Value frequency | Rows holding a value that is unique in its column are more often positive (in 148 of 200 features) |

<p align="center">
  <img src="reports/figures/02_pdf_by_target.png" width="85%" alt="Class-conditional densities of the 12 strongest features"><br>
  <img src="reports/figures/06_four_plot_top_feature.png" width="70%" alt="NIST 4-plot for var_81">
</p>

How the 1st-place team used these findings: [docs/first_place_solution_analysis.md](docs/first_place_solution_analysis.md).

## 5. Results

All scores are out-of-fold ROC AUC from the same stratified 5-fold CV (seed 42). The full table of all 19 runs is in
[`05_model_comparison`](notebooks/05_model_comparison.ipynb) and in the paper. None has been submitted to Kaggle yet.

| Model | Features | CV AUC |
|---|---|---|
| Logistic regression (standardized) | 200 raw | 0.8595 |
| Gaussian Naive Bayes | 200 raw | 0.8884 |
| Per-feature neural network | 200 raw | 0.8982 |
| LightGBM, 3 leaves | 200 raw | 0.8991 |
| LightGBM, 3 leaves | raw + counts | 0.9093 |
| LightGBM, 3 leaves | raw + counts + not-unique | 0.9214 |
| LightGBM, 3 leaves + within-class shuffle augmentation | raw + counts + not-unique | 0.9227 |
| Per-feature neural network + in-batch shuffle | raw + uniqueness + not-unique | 0.9227 |
| **Blend: 50/50 rank average of the two above** | | **0.9243** |

Shallow trees beat deep trees on all 5 folds, which confirms that feature interactions carry no useful signal
here.

**Step 2, value-count features** ([`notebooks/04_count_features.ipynb`](notebooks/04_count_features.ipynb)):
+0.022 AUC over the baseline. Most of the gain comes from splitting each feature into "unique" vs "repeated" values.
The counts must be computed on **train + the real test rows only**. Counts from train alone score 0.008 lower.
Including the synthetic rows scores the same in CV but cuts the share of unique values in the real test rows from
18% to 7%, a train/test mismatch that CV cannot see.

<p align="center"><img src="reports/figures/17_count_feature_experiments.png" width="80%" alt="Count-feature experiments vs the baseline"></p>

<p align="center"><img src="reports/figures/16_baseline_roc_and_folds.png" width="85%" alt="Baseline ROC curves and per-fold AUC"></p>

## 6. Project structure

```
santander-transaction-prediction/
├── data/              # raw Kaggle CSVs (git-ignored, see below)
├── notebooks/         # 01_eda … 07_per_feature_nn, run in order
├── src/               # data loading, CV, features, augmentation, models, NN
├── tests/             # unit tests (pytest)
├── reports/           # result tables (CSV) and figures/
├── paper/             # IEEE LaTeX paper (main.tex, references.bib)
├── docs/              # analysis of the 1st-place solution
├── artifacts/         # saved out-of-fold/test predictions (git-ignored)
├── submissions/       # Kaggle submission files (git-ignored)
├── requirements.txt
└── README.md
```

## 7. Getting the data

The data can't be redistributed, so it isn't in this repo. To download it:

1. Accept the competition rules on the
   [Kaggle competition page](https://www.kaggle.com/competitions/santander-customer-transaction-prediction/rules).
2. Set up the Kaggle API (`pip install kaggle`, and put an API token in `~/.kaggle/`).
3. Run:

```bash
kaggle competitions download -c santander-customer-transaction-prediction -p data/
unzip data/santander-customer-transaction-prediction.zip -d data/
```

## 8. Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build of PyTorch
pip install -r requirements.txt
python -m pytest            # 22 unit tests
```

To compile the paper you need a LaTeX distribution with the IEEE template (`texlive-publishers` on Ubuntu), or
upload `paper/` to Overleaf:

```bash
cd paper && latexmk -pdf main.tex
```

## Acknowledgements

The dataset was provided by Banco Santander through Kaggle. It is used here under
the competition's rules for non-commercial, educational purposes.
