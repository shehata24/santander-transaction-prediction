# Analysis of the 1st-place solution

**Source:** fl2o & Silogram, *#1 Solution*, Santander Customer Transaction Prediction (Kaggle, May 2019).
<https://www.kaggle.com/competitions/santander-customer-transaction-prediction/writeups/wizardry-1-solution>

This is a summary in my own words, plus notes on how each idea connects to this repo's
[EDA notebook](../notebooks/01_eda.ipynb). Numbers marked "EDA" come from our own run on the full data.
Numbers marked "writeup" come from the source.

---

## 1. Scores (writeup)

| Model | Public LB | Private LB |
|---|---|---|
| LightGBM, 600 features + augmentation + pseudo-labels | 0.92522 | 0.92332 |
| Neural net, 600 features + augmentation | — | 0.92497 |
| Neural net + pseudo-labels | 0.92687 | 0.92546 |
| **Final blend (2.1 × NN + 1 × LGBM)** | **0.927** | *not stated in the writeup* |

How the LightGBM score got there:

| Step | LB |
|---|---|
| uniqueness categories from train only | .910 |
| + "not unique" numeric features | .914 |
| + uniqueness computed with the real test rows | .921 |

---

## 2. Feature engineering: 200 raw + 400 new = 600 features

### 2.1 "Has one" features: 200 categorical, one per raw feature

Within each column, every value gets one of five categories:

| Category | Meaning |
|---|---|
| 1 | the value appears in **other** training rows, all with target = 1 |
| 2 | the value appears in **other** training rows, all with target = 0 |
| 3 | the value appears in other training rows with both targets |
| 4 | the value is unique in train **but also appears in test**: Silogram's correction in the comments (the post's own wording was ambiguous) |
| 5 | the value is unique across train + **real** test rows |

### 2.2 "Not unique" features: 200 numeric

The raw value, except that values unique in train + real test are replaced by the feature's mean.

### 2.3 How this connects to our EDA

- **Unique values behave differently.** EDA §8.2 found that rows holding a value unique in its column have a
  higher target rate in **148 of 200** features (up to ~13% vs a 10.05% base rate).
  ![value frequency effect](../reports/figures/15_value_frequency_effect.png)
- **The raw value means more among repeated values.** EDA §8.2 found, for example, `var_139`: AUC 0.580 on
  repeated-value rows vs 0.542 on unique-value rows. The "not unique" feature is built for exactly this. Setting unique
  values to the mean turns them into noise, so the model reads the raw value only where it is informative.
- **Count on train + *real* test only.** EDA §8.1 found exactly **100,000** of the 200,000 test rows are
  synthetic (no value unique in its column), the same idea as YaG320's public kernel, which the writeup calls the key.
  Without it, their cross-validation went above 0.92 but the leaderboard did not.
  ![real vs synthetic test rows](../reports/figures/14_test_real_vs_synthetic.png)

### 2.4 ⚠️ Leakage trap

Categories 1–3 use the target, so they are a form of **target encoding**. The authors say they only use *other
rows'* targets. Commenters who rebuilt the feature naively got an AUC of 1.0 (a leak) or heavy overfitting.
If you build it, compute it **out of fold**, or leave the row itself out of every count.

---

## 3. Within-class shuffle augmentation

For each class separately, shuffle every column's values across rows. This creates new synthetic customers with the
same per-feature distributions.

- **LightGBM:** copies made once in advance, 16× for positives and 4× for negatives, which also rebalances the 1:9 classes.
- **Neural net:** shuffled on the fly in every batch.

**Why it is valid only here:** shuffling breaks every relationship *between* features. It works only because the features are
independent. EDA §5.3 found the largest |r| across all 19,900 pairs is **0.0098** (Pearson and Spearman), and PCA
needs 179 of 200 components for 90% of the variance. On typical tabular data this trick would destroy the signal.
![correlation](../reports/figures/11_correlation.png)

---

## 4. Pseudo-labeling

Predict the test set, then add the most confident predictions back as training labels:

| Model | labelled 1 | labelled 0 |
|---|---|---|
| LightGBM | top 2,700 | bottom 2,000 |
| Neural net | top 5,000 | bottom 3,000 |

For the NN, private AUC went from 0.92497 to 0.92546. The writeup does not say how the counts were chosen.
Wrong pseudo-labels reinforce themselves, so pick the counts with cross-validation.

---

## 5. The model that won it: a shared-weight, per-feature attention NN

1. For each of the 200 features, take its group of values (raw, "has one", "not unique").
2. **One small sub-network with the same weights for every feature** maps each group to an embedding.
3. A second network outputs **attention weights**, and the 200 embeddings are averaged with those weights.
4. A dense layer produces the prediction.

Training used fast.ai with batch norm, small dropouts, and a one-cycle schedule for 15 epochs at learning rate 0.01.

**Why it wins:** with independent features, the ideal model is *model each feature alone, then combine*.
That is a learned, more flexible version of **Naive Bayes**, which EDA §5.3 already pointed to.

- Shared weights are strong regularization: one function learned from 200 × 200k examples.
- The attention weights act as learned per-feature importances.
- Tree models keep searching for interactions that don't exist here.

Several other top teams said in the comments that missing such an NN is where they lost ground.

EDA support: every feature is weak alone (best univariate AUC **0.567**, `var_81`; Cohen's d ≤ **0.26**),
and the class-conditional densities differ in local, non-linear ways (shoulders and spikes), which a per-feature
non-linear model can capture.
![class-conditional densities](../reports/figures/02_pdf_by_target.png)

---

## 6. Validation and blend

- 10-fold stratified CV with several seeds.
- Blend weights: 2.1 (NN) : 1 (LGBM). The two model types make different mistakes, so the blend beats either alone.

---

## 7. How they found the "magic"

They trained LightGBM with **3-leaf trees** and read the splits (`model_to_string()`, `lgb.plot_tree`).
The trees were already using uniqueness, which pointed them to the count features. The lesson is that small,
readable models are an EDA tool too.

---

## 8. Caveats

- **The gain comes from a data artifact.** Going from ~0.90 to 0.92x depends on spotting fake test rows.
  Silogram himself notes this has little or no value to Santander. A portfolio write-up should label it as exploiting a
  data-generation leak, not as a genuine improvement in predicting customer behaviour.
- The post's definition of category 4 is ambiguous; use the corrected one (§2.1).
- Target-based categories leak unless built out of fold (§2.4).

---

## 9. Roadmap for this project

| Step | What | Expected LB (writeup / README milestones) |
|---|---|---|
| 1 | LightGBM on raw features | ~0.90 |
| 2 | Count / uniqueness features on train + real test, then "has one" (out of fold) and "not unique" | ~0.91–0.92 |
| 3 | Within-class shuffle augmentation | small gain |
| 4 | Shared-weight per-feature NN | biggest jump, the best CV-building piece |
| 5 | Pseudo-labels, then the NN + LGBM blend | last, each validated with CV |
