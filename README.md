# House-Pricing-Kaggle

A hands-on regression project that predicts house sale prices for the Kaggle competition
[Housing Prices Competition for Kaggle Learn Users](https://www.kaggle.com/competitions/home-data-for-ml-course)
(Ames, Iowa). It uses **scikit-learn Pipelines and ColumnTransformer**, compares **Linear Regression** with
**Ridge Regression** using cross-validation, and produces a `submission.csv` ready to upload to Kaggle.

**Kaggle score: 15,109.61548** (lower is better; the competition scores predictions in dollars using mean absolute
error).

The goal of the project is a clean, leak-free workflow in which every preprocessing decision is explained, rather than
only a good leaderboard position.

---

## Table of Contents

1. [Dataset](#dataset)
2. [Workflow](#workflow)
3. [Results](#results)
4. [Observations](#observations)
5. [Known Limitations and Next Steps](#known-limitations-and-next-steps)
6. [How to Run](#how-to-run)
7. [Repository Structure](#repository-structure)
8. [Data and Competition Rules](#data-and-competition-rules)
9. [Acknowledgements](#acknowledgements)

---

## Dataset

The data is the **Ames Housing dataset**, compiled by Dean De Cock for use in data science education. Each row is a
house sold in Ames, Iowa.

| File | Rows | Columns | Notes |
|---|---|---|---|
| `train.csv` | 1,460 | 81 | `Id` + 79 features + target `SalePrice` |
| `test.csv` | 1,459 | 80 | Same as train, without `SalePrice` |
| `sample_submission.csv` | 1,459 | 2 | Required format: `Id`, `SalePrice` |

The 79 features are a mix of **35 numeric** columns (lot area, living area, year built, ...) and **44 categorical**
columns (neighborhood, zoning, quality ratings, ...).

The test set contains no target values, so model quality is measured locally with a validation split and
cross-validation on `train.csv`, and finally with the score Kaggle returns for the uploaded submission.

---

## Workflow

The notebook is organized in the following sections:

| # | Section | What happens |
|---|---|---|
| 1 | Setup | Install and import libraries |
| 2 | Loading the Dataset | Read `train.csv` and `test.csv`, check shapes and missing values |
| 3 | Fixing Data | Build `X`, `y`, apply fixed cleaning rules |
| 4 | Train-Test Split | 80/20 split into training and validation sets |
| 5 | Splitting Columns | Separate numeric and categorical columns |
| 6 | Pipelines | One mini-pipeline for numeric and one for categorical columns |
| 7 | ColumnTransfer | Combine both with a `ColumnTransformer` |
| 8 | Regression | Linear Regression pipeline and its RMSE |
| 9 | Ridge and Cross-Validation | Ridge pipeline, 5-fold CV, model selection, final fit, submission |

### Fixed cleaning rules (before splitting)

These steps use no statistics learned from the data, so they cannot leak information from validation or test:

- **Missing does not always mean "unknown".** In 15 columns (`Alley`, `PoolQC`, `Fence`, `MiscFeature`,
  `FireplaceQu`, the `Garage*` and `Bsmt*` columns, `MasVnrType`) a missing value means the house simply has no such
  feature. These are filled with the category `"None"` instead of being imputed.
- **`MSSubClass` is converted to text.** It looks numeric, but it is a building-type code (60 is not "three times"
  20), so it is treated as categorical.
- **`Id` is removed** from the features and kept only to build the submission.

### Target transformation

The model is trained on `log1p(SalePrice)`. Prices are right-skewed, and the log transform makes the target closer to
symmetric and reduces the influence of a few very expensive houses. Predictions are converted back to dollars with
`expm1` before submission.

### Preprocessing and model (one Pipeline)

```
                       +--> numeric columns (35)
                       |      median imputation -> StandardScaler
 raw features -> ColumnTransformer
                       |
                       +--> categorical columns (44)
                              most-frequent imputation -> OneHotEncoder(handle_unknown="ignore")
                                         |
                                         v
                            LinearRegression  or  Ridge(alpha=10)
```

- **Imputers are applied to all columns**, not only to those with missing values in the training data. The test set has
  missing values in columns that are complete in train (for example `MSZoning`, `Functional`, `Utilities`), which would
  otherwise break prediction.
- **`handle_unknown="ignore"`** protects against categories that appear only in the test set.
- Because everything lives inside a `Pipeline`, imputers, scaler and encoder are **fitted only on training data**,
  including inside every cross-validation fold. This prevents data leakage.

### Model selection and submission

Both models are compared with 5-fold cross-validation on the full training data. The model with the lower RMSE is
retrained on **all** of `train.csv`, used to predict `test.csv`, and the predictions are converted back to dollars and
saved as `submission.csv`.

---

## Results

Validation and cross-validation errors are RMSE values on `log1p(SalePrice)` (lower is better):

| Model | Train RMSE | Validation RMSE | 5-fold CV RMSE |
|---|---|---|---|
| Linear Regression | 0.0919 | 0.1887 | 0.1585 ± 0.0297 |
| Ridge (alpha = 10) | 0.1024 | 0.1827 | **0.1387 ± 0.0243** |

Ridge had the lower cross-validation error and was used for the final submission.

| Kaggle score (competition metric, dollars) |
|---|
| **15,109.61548** |

The local RMSE values are on the log scale and the Kaggle score is in dollars, so the two numbers are not directly
comparable. In plain terms, the Kaggle score means the predictions on the unseen test houses are off by about
$15,110 on average.

Results use `random_state=72` for the split and may differ slightly with other library versions.

---

## Observations

- **Ridge beats plain Linear Regression.** After one-hot encoding there are hundreds of features but only about 1,170
  training rows. Linear Regression overfits: its training RMSE (0.0919) is about half of its validation RMSE (0.1887).
  Ridge's penalty shrinks the coefficients and gives a better validation score and a better cross-validation score.
- **A single split is not enough.** Validation RMSE and cross-validation RMSE differ noticeably, so models are compared
  using the 5-fold cross-validation average and its standard deviation.
- **The pipeline structure matters as much as the model.** Handling "missing means none" columns separately from truly
  missing values, and fitting every preprocessing step only on training data, are central to the workflow.

---

## Known Limitations and Next Steps

- [ ] Tune `alpha` (for example with `RidgeCV` or `GridSearchCV`) instead of using the fixed value 10
- [ ] Add MAE and R² on train and validation, and an actual-vs-predicted plot, to inspect the largest errors
- [ ] Investigate the houses with the largest errors (outliers, rare categories)
- [ ] Encode quality columns (`Ex > Gd > TA > Fa > Po`) as ordered numbers instead of one-hot
- [ ] Try Lasso to see which features it removes
- [ ] Add engineered features such as total square footage or house age at sale
- [ ] Compare with tree-based models (Random Forest, Gradient Boosting)

---

## How to Run

**Requirements:** Python 3.9 or newer and scikit-learn 1.2 or newer (the project was developed with Python 3.14).

1. Download `train.csv` and `test.csv` from the
   [competition's Data tab](https://www.kaggle.com/competitions/home-data-for-ml-course/data). You need to join the
   competition and accept its rules first.
2. Put both files in the same folder as the notebook.
3. Open `housing-prices-regression.ipynb` in Jupyter or VS Code and run all cells from top to bottom. The first cell
   installs the required libraries (`numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`).

Running the notebook prints the training, validation and cross-validation scores and writes `submission.csv` next to
the notebook. That file can be uploaded on the competition's "Submit Predictions" page.

---

## Repository Structure

```
House-Pricing-Kaggle
├── .gitattributes                    # Git attributes (text / line-ending handling)
├── .gitignore                        # keeps data files and local files out of the repository
├── README.md                         # project documentation
└── housing-prices-regression.ipynb   # full workflow: cleaning, pipelines, models, submission
```

`train.csv`, `test.csv` and `submission.csv` are not included in the repository.

---

## Data and Competition Rules

- The competition data is not redistributed here. It must be downloaded from Kaggle under the competition's rules.
- This repository is public, in line with the competition rule that code may be shared with all participants but not
  privately.
- All predictions are produced by the model. No test labels were filled in or edited by hand.

---

## Acknowledgements

- The Ames Housing dataset was compiled by Dean De Cock.
- Competition and data hosting by [Kaggle](https://www.kaggle.com).
