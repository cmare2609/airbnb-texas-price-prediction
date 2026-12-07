# What Should My Airbnb Cost? Price Prediction in Texas

Term project for **Advanced Deep Learning and Machine Learning** (MSBA, The University of Texas at Austin).

We predict the nightly price of Airbnb listings from their characteristics (location, size, amenities, host profile and reviews), test whether the cover photo adds information, and check whether a model trained in Austin still works in Dallas and Fort Worth without retraining.

## Questions and key results

| Question | Answer |
|---|---|
| **Q1. How well can we price listings from hosts the model has never seen?** | Tuned XGBoost was the best model: MAE of **$78.84 per night** and R² = 0.754 on the test set, roughly half the error of predicting the average ($153.84). A paired host bootstrap confirms it beats every alternative (95% CIs exclude zero). |
| **Q2. Does the cover photo help?** | No measurable gain. Adding 32 CLIP photo features lowered the MAE by only $0.31, with a 95% CI of [−$1.98, +$2.56] that includes zero. |
| **Q3. Does an Austin model transfer to other cities?** | Partly. Without retraining, log RMSE rose from 0.330 (Austin) to 0.408 (Dallas) and 0.404 (Fort Worth), about 23% worse, mainly because the model never saw those locations. |

## Data

- **Source:** [Inside Airbnb](https://insideairbnb.com/get-the-data/), September 2026 snapshots for Austin, Dallas and Fort Worth (CC BY 4.0). Raw files are not included; download `listings.csv.gz` for each city from the link above.
- **Austin** is used for training, tuning and testing; **Dallas and Fort Worth** are used only as transfer test sets.
- After cleaning: Austin 8,521, Dallas 5,466 and Fort Worth 1,720 listings (15,707 total).

## Repository structure

```
├── 01_data_cleaning.ipynb           Filters (nightly rentals, $20–$2,000), bathroom parsing, leakage columns, log price
├── 02_split.ipynb                   Train / validation / test split of Austin by host (GroupShuffleSplit)
├── 03_preprocessing.ipynb           Imputation, scaling, one-hot encoding and amenities, fit on training data only
├── 03b_photo_embeddings.ipynb       CLIP ViT-B/32 embeddings of each cover photo (pending upload)
├── 04_baseline.ipynb                Baselines: Linear, Ridge, Lasso, untuned XGBoost and MLP
├── 05_xgboost_mlp.ipynb             XGBoost tuning (GroupKFold by host), MLP fixes, final test comparison, paired bootstrap CIs
├── 06_photo.ipynb                   Same model with vs. without photo features on identical listings, with bootstrap CIs
├── 07_transfer_insights_eda.ipynb   Transfer to Dallas and Fort Worth, feature importance, error analysis and EDA figures
├── data/                            Cleaned data, Austin split and preprocessed matrices
├── photo_results/                   Photo pipeline outputs (coverage, manifest, duplicates, run settings)
└── results/                         Result tables and figures produced by notebooks 05–07
```

## How to run

1. Open the notebooks in **Google Colab** (or Jupyter) and run them **in numerical order**. Each notebook reads the files saved by the previous ones.
2. To skip the early steps, start from the files in `data/`: the cleaned city files, `austin_splits.csv`, `preprocessed_austin.npz` and `preprocessing_objects.joblib`.
3. Notebook `06_photo` needs `photo_embeddings.parquet` (41 MB), which is too large for GitHub. Generate it with `03b_photo_embeddings` or download it from the link below.

**Large file:** `photo_embeddings.parquet` is available here: [ADD GOOGLE DRIVE LINK]

## Main design choices

- **Target:** log of the nightly price (prices are heavily right-skewed). MAE is reported in dollars for interpretability.
- **Split by host:** with a random split, 55% of test listings would have a near-identical listing from the same host in training. Splitting by host means the test set only contains hosts the model never saw.
- **Tuning:** random search over 40 XGBoost configurations with 5-fold cross-validation grouped by host. The test set was used only once, at the end.
- **Uncertainty:** paired bootstrap by host (2,000 resamples) for every key comparison.
- **Photo experiment:** with and without photo features on the same listings and folds; hosts sharing identical photos were grouped together to avoid leakage.

## Requirements

Python 3 with `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `pyarrow` and `joblib`. The photo pipeline also uses `torch`, `torchvision`, `Pillow` and OpenAI's `clip` package, and ran on a Tesla T4 GPU (exact versions in `photo_results/runtime.json`).

## Reused models and code

- **CLIP** (Radford et al., 2021), pretrained ViT-B/32 weights from [github.com/openai/CLIP](https://github.com/openai/CLIP).
- **XGBoost** (Chen & Guestrin, 2016) and **scikit-learn** (Pedregosa et al., 2011).
- Data from Inside Airbnb under CC BY 4.0.

All other code was written for this project.
