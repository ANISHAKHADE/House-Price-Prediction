# House-Price-Prediction

An end-to-end housing price prediction web application built with Python, Scikit-Learn (Random Forest pipeline optimized via GridSearchCV), and Flask.

**Live demo:** https://house-price-prediction-three-psi.vercel.app

## 🚀 Features

* **Automated Preprocessing Pipeline:** Handled using Scikit-Learn `ColumnTransformer`.
* **GridSearchCV Tuning:** Optimized model performance to minimize MAE.
* **Robust Web UI:** Designed with complete front-end boundary protections to handle edge cases gracefully.

## Dataset

**Source:** the Ames Housing dataset (De Cock, 2011), file `AmesHousing.csv`. [Add the link you downloaded it from, for example the Kaggle page.]

**What it contains:** 2,930 residential property sales from Ames, Iowa (2006 to 2010) with 82 columns, taken from the Ames City Assessor's records. The target is `SalePrice` in US dollars (range about $12,800 to $755,000, median $160,000).

**Reference:** Dean De Cock, *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education, 2011.

The dataset file is not included in this repo (it is listed in `.gitignore`). Download it yourself if you want to retrain.

## Model

**Features used (9 of the 82 columns):**

| Type | Features |
|------|----------|
| Numeric (6) | Living area (`Gr Liv Area`), `Year Built`, `Overall Qual`, `Total Bsmt SF`, `Garage Cars`, and an engineered `Total_Baths` = full baths + 0.5 × half baths + basement full baths |
| Categorical (3) | `Neighborhood`, `Exter Qual`, `Kitchen Qual` |

**Pipeline:**
1. Numeric columns: missing values filled with the median.
2. Categorical columns: missing values filled with `"Missing"`, then one-hot encoded (unknown categories are ignored at prediction time).
3. `RandomForestRegressor`.
4. `GridSearchCV` over `n_estimators` [100, 150], `max_depth` [12, 15] and `min_samples_split` [2, 5]: 8 combinations × 3-fold cross-validation = 24 fits, scored on negative mean absolute error.

**Best settings found:** `n_estimators=150`, `max_depth=15`, `min_samples_split=2`.

**Split:** 80% train (2,344 houses) / 20% test (586 houses), `random_state=42`.

## Results (586-house held-out test set)

| Metric | Value |
|--------|-------|
| **MAE** (mean absolute error) | **$16,955** |
| **R²** | **0.902** |
| Baseline MAE (always predict the average training price) | $64,611 |

On average the model's estimate is about $17,000 away from the real sale price. That is roughly 10.6% of the median sale price, and about 74% lower error than the naive baseline.

## How to run

Tested on Python 3.12. The trained model (`house_price_model.pkl`) is included, so you can run the web app without downloading any data.

### Run the web app

```bash
git clone https://github.com/ANISHAKHADE/House-Price-Prediction.git
cd House-Price-Prediction

python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000, fill in the form (living area, year built, quality, bathrooms, basement size, garage size, neighborhood, exterior and kitchen quality) and press **Predict**.

### Retrain the model (optional)

1. Download `AmesHousing.csv` (see Dataset) and place it in the project folder.
2. In `train.py`, set the data path to `AmesHousing.csv` (the current line points to a folder on the author's computer).
3. Run:

```bash
python train.py
```

It prints the best parameters, MAE, R² and baseline MAE, and saves a new `house_price_model.pkl`. A model saved with one scikit-learn version should be loaded with the same version. [Run `pip freeze` and pin your exact scikit-learn, pandas, Flask and joblib versions in `requirements.txt`.]

## Project structure

```
House-Price-Prediction/
├── app.py                  # Flask app: serves the form, runs the model
├── train.py                # Trains and tunes the pipeline, prints MAE / R2
├── house_price_model.pkl   # Saved trained pipeline
├── requirements.txt
└── templates/
    └── index.html          # Web form
```

## Limitations and next steps

- The model is trained on Ames, Iowa sales from 2006 to 2010, so it will not give reliable prices for other cities or today's market.
- It uses only 9 features. Adding more (lot size, remodel year, garage area) could improve accuracy.
- The input limits in the form (for example living area 100 to 20,000 sq ft) are enforced in the browser only. Server-side validation in `app.py` is a planned improvement.
- Planned: compare against gradient boosting and report feature importances.
