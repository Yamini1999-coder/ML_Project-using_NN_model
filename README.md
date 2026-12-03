# Forest Fires Burned Area Prediction

A deep learning regression project using **TensorFlow / Keras** on `forestfires.csv` to predict the burned area (`area`) of forest fires from weather/fire-danger indices, calendar indicators, and fire size category.

## Dataset Overview
- **Source:** `forestfires.csv`
- **Shape:** `517` records and `31` columns (`0` missing values across all columns)
- **Target Variable:** `area` (burned area of the forest fire, `float64`)
- **Features:**
  - **Meteorological & FWI Numerical Features:** `FFMC`, `DMC`, `DC`, `ISI`, `temp`, `RH`, `wind`, `rain`
  - **Binary / Categorical Features:** `size_category` (`small` -> `0`, `large` -> `1`), `month` and `day` (one-hot encoded into `month_*` and `day_*` columns alongside existing binary indicator columns, resulting in `47` input features in `X2`)

## Workflow & Key Steps
1. **Data Exploration & Validation:**
   - Inspected dataset shape (`.shape`), schema (`.info()`), summary statistics (`.describe()`), column names, data types, and missing values (`.isnull().sum()`).
2. **Preprocessing & Train-Test Split:**
   - Separated `area` as target `y` (reshaped to `(-1, 1)`) and remaining columns as features `X`.
   - Mapped `size_category` (`small`: `0`, `large`: `1`) and one-hot encoded `month` and `day` with `pd.get_dummies(..., dtype=int)` into `X2` (`47` features).
   - Scaled features with `StandardScaler` (`scaler.fit_transform(X2)`) and split data via `train_test_split(..., test_size=0.2, random_state=42)` (`80%` train / `20%` test).
3. **Neural Network Architecture & Training:**
   - Built a Keras `Sequential` regression model with `Dense` layers (`128` -> `64` -> `32` ReLU hidden units and a `1`-unit output layer).
   - Compiled with `optimizer="adam"`, `loss="mse"`, and `metrics=["mae"]`.
   - Trained for up to `50` epochs (`batch_size=64`, `validation_split=0.2`) on GPU (`/device:GPU:0`).
4. **Model Evaluation:**
   - Evaluated on the held-out test set using MSE loss, MAE, and $R^2$ score (`r2_score`).

## Results & Model Performance

### Test Set Performance (`test_size = 0.2`)
- **Test Loss (MSE):** `10039.6064` (`10039.6064453125`)
- **Test Mean Absolute Error (MAE):** `20.0136` (`20.01361083984375`)
- **Test $R^2$ Score:** `0.1483` (`0.14830257166389638`)

## Tech Stack
- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `tensorflow` / `keras`, `scikit-learn`
