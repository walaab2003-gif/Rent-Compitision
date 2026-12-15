# Rent Competition


## project Overview:

This repository documents the preparation stage of a machine learning regression project on Bahrain rental listings:
- Training set (`train.csv`): `27,763` rows × `37` columns (includes target `rent`)
- Test set (`test.csv`): `6,941` rows × `36` columns
- Target variable: `rent`


## Workflow Summary:

1. Reading and Inspecting Data:

- Loaded `train.csv` and `test.csv` using `pandas`.
  
- Verified dataset shapes (`(27763, 37)` for train and `(6941, 36)` for test) and confirmed that `rent` is the only column present in `train.csv` and absent from `test.csv`.
  
- Inspected column data types (`str` and `float64`) and checked missing value counts and percentages across both datasets.


2. Data Cleaning and Missing Value Handiling:

- Processed `train` (`train_clean`) and `test` (`test_clean`) consistently while avoiding target leakage:
  
1. **Dropped 100% missing columns:**  Removed `price_per_sqm`, `down_payment`, `completion_status`, and `floor_plans` (`37` → `33` columns).
   
2. **Dropped >70% missing columns:** Removed `payment_methods`, `plot_size_sqm`, and `availability_date` (`33` → `30` columns in train; `29` in test).
   
3.**Imputed numeric & coordinate features:**
  - Filled missing `bedrooms` and `bathrooms` using the median (`bedrooms` in test imputed using the training median).
  - Filled missing `latitude` and `longitude` using the median (using the training median for test).
    
4. **Imputed binary flag columns:** Filled missing values in `is_super_agent`, `is_featured`, `is_premium`, `is_verified`, and `is_exclusive` with `0`.
   
5. **Imputed text/categorical columns:** Filled remaining missing object/string columns (except `Property_id`) with `"Unknown"`.
   
6. **Standardized text formatting:** Stripped leading/trailing whitespace across categorical columns (`property_type`, `offer`, `governorate`, `city`, `location`, `furnished`, `include_w_e`, `period`) and inspected key distributions (`offer`, `area`, `area_sqm`, `property_type`).

3. Daplicate and Outlier Analysis:

- **Duplicates:**
  - Found `0` exact full-row duplicates and `0` duplicate `Property_id` values in both `train_clean` and `test_clean`.
  - Identified `8,444` rows in `train_clean` matching on key property specs and rent (`property_type`, `bedrooms`, `bathrooms`, `area_sqm`, `city`, `area`, `rent`), representing distinct listings/units rather than exact duplicates.
  - Kept duplicate-spec rows in `train_clean` and `test_clean` as-is during this stage (noting plans to handle/model repeated/duplicate-spec listings separately later).
    
- **Outliers:**
  - Inspected extreme low and high values for `area_sqm` and `rent` (`rent` ranges from `50.0` to `25,000.0`, with a median of `450.0` and 99th percentile of `1,800.0`; `area_sqm` ranges from `1.0` to `5,000.0` in train and up to `13,742.0` in test).
  - Filtered `train_clean` to `area_sqm >= 15`, reducing training rows from `27,763` to `27,553` (`210` rows removed), while keeping `test_clean` rows intact (`66` rows in `test_clean` have `area_sqm < 15`).


4. Feature Engineering and Exporting Model Ready Data :


Created engineered features on both `train_clean` and `test_clean`:
- `amenities.count`: Count of comma-separated amenities (`0` when `amenities == "Unknown"`, otherwise `str.count(",") + 1`).
- `bath_to_bed_ratio`: `bathrooms / (bedrooms + 1)`.
- `sqm_per_room`: `area_sqm / (bedrooms + 1)`.

Dropped unused/high-cardinality or text/ID columns (`URL`, `title`, `description`, `location_full`, `agent_id`, `broker_id`, `listing_date`, `amenities`, `area`, `offer`) to produce:
- `train_model_ready.csv`: `(27553, 23)`
- `test_model_ready.csv`: `(6941, 22)`

 
5. Exploratory Data Analysis (EDA):

- **Target & feature distributions:** `rent` ranges from `50.0` to `25,000.0` with a median of `450.0`, a 99th percentile of `1,800.0`, and high right-skewness (`14.5` raw vs. `0.46` after `log1p`).
  
- **Key relationships & patterns:** *(Add your findings from plots/correlations here—e.g., how `rent` varies by `governorate`/`city`, `property_type`, `furnished`, `include_w_e`, `area_sqm`, and engineered features).*


6. Modeling and Evaluation:
   
- **Train/Validation split:** Split `train_model_ready.csv` (`22` features, target `rent`) into `80%` training (`22,042` rows) and `20%` validation (`5,511` rows) using `train_test_split(..., test_size=0.2, random_state=42)`.
  
- **Target transformation:** Applied `log1p` to `rent` to stabilize variance and reduce skewness (`0.46`), converting predictions back with `expm1` when evaluating in original rent units.
  
- **Models & results:** *(Add your baseline, linear/regularized, or tree/boosting models and validation metrics—such as MAE, RMSE, or R²—once trained).*




