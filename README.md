# Bahrain Houses Rent Competition

End-to-end documentation for the Bahrain Houses Rent prediction project, covering data cleaning and feature engineering (`01_Data_Cleaning-COMP_3.ipynb`) as well as the cross-validation, gradient boosting, and blending workflow used for modeling.

## Dataset & Exported Artifacts

| File | Rows | Columns | Details |
| :--- | :---: | :---: | :--- |
| `train.csv` | 27,763 | 37 | Raw training listings including target `rent` |
| `test.csv` | 6,941 | 36 | Raw test listings excluding `rent` |
| `train_model_Ready.csv` | 27,763 | 29 | Processed training set with `0` missing values |
| `test_model_Ready.csv` | 6,941 | 28 | Processed test set with `0` missing values |
| `submission.csv` | 6,941 | 2 | Final submission (`Property_id`, `rent`) |

## Data Cleaning & Feature Engineering

* **Column pruning**
  * Dropped 100%-missing columns: `price_per_sqm`, `down_payment`, `completion_status`, and `floor_plans` (`37` → `33` columns in train).
  * Dropped >70%-missing columns: `payment_methods`, `plot_size_sqm`, and `availability_date` (`33` → `30` columns in train).
  * Dropped before export: `URL`, `title`, `description`, `location_full`, `agent_id`, `broker_id`, `listing_date`, `amenities`, `area`, and `offer`.
* **Imputation**
  * Filled `bedrooms` and `bathrooms` in train with their medians; filled `bedrooms` in test with the training median (`bathrooms` had `0` nulls in test).
  * Filled status flags (`is_super_agent`, `is_featured`, `is_premium`, `is_verified`, `is_exclusive`) with `0`.
  * Added `coords_was_missing` and imputed `latitude`/`longitude` hierarchically via training medians (`city` → `location` → global).
  * Normalized whitespace and `"nan"`/`"None"` strings on categorical columns, then filled remaining non-ID text/object columns (excluding `Property_id`) with `"Unknown"`.
* **Duplicates & outliers**
  * Verified `0` exact full-row duplicates and `0` duplicate `Property_id` values in both train and test; retained `8,444` near-duplicates in train on `(property_type, bedrooms, bathrooms, area_sqm, city, area, rent)`.
  * Target (`rent`) in train: min `50.0`, median `450.0`, mean `583.99`, std `474.48`, 99th percentile `1,800.0`, max `25,000.0` (`16` rows `> 5,000`, `6` rows `> 10,000`).
  * Flagged `area_sqm < 15` in `area_bad` and imputed using training `property_type` medians (fallback: global training median), leaving `0` rows `< 15` in test (`13,742.0` max in the post-imputation summary).
* **Engineered features**
  * `listing_year`, `listing_month`, `desc_len`, `sea_view`, `amenities_count`, `bath_to_bed_ratio` (`bathrooms / (bedrooms + 1)`), and `sqm_per_room` (`area_sqm / (bedrooms + 1)`).

## Modeling, Validation & Blending

* **Target transformation:** Models are trained on `log1p(rent)` and inverted back with `expm1`, with predictions clipped at `0` before generating `submission.csv`.
* **Validation strategy:** 5-fold cross-validation (`KFold`) for out-of-fold (OOF) MAE evaluation and weight selection (avoiding overfitting blend weights to a single validation split).
* **Model baselines & results**

| Model | Recorded MAE | Notes |
| :--- | :---: | :--- |
| `RidgeCV` | ~132.50 | Linear baseline on raw `rent` |
| `XGBRegressor` | 102.61 | 5-fold OOF MAE |
| `LGBMRegressor` | 103.82 | 5-fold OOF MAE |
| `CatBoostRegressor` | 106.82 | 5-fold OOF MAE |
| Ensemble Blend (`0.65, 0.00, 0.35`) | 100.34 | Earlier single-split grid-search reference |

* **Caveats & leakage notes**
  * `coord_maps` and `area_sqm` group medians are computed on `train_clean` prior to CV splitting, so treat this export as a competition baseline rather than strictly fold-isolated.
  * Ensure test-set predictions are accumulated across all folds (`test_xgb`, `test_lgb`, `test_cb`) and verified for length, `Property_id` alignment, and absence of `NaN`/`inf` before saving `submission.csv`.
