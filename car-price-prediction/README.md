# 🚗 Car Price Prediction — Data Science Internship Project

A complete end-to-end machine learning project that predicts the resale
price of a used car, trained on **real used-car listing data** (CarDekho
dataset, from Kaggle). Built for a 45-day data science internship / college
presentation.

## Problem Statement

Used-car pricing is inconsistent and hard to estimate manually — it depends
on the car's age, mileage, original showroom price, fuel type, and
ownership history. This project builds a regression model that predicts a
fair resale price (in Lakhs INR) given a car's specifications.

## Project Structure

```
car-price-prediction/
├── data/
│   ├── car_data.csv            # the real dataset (place your Kaggle CSV here)
│   └── car_data_clean.csv      # cleaned + feature-engineered version
├── src/
│   ├── preprocessing.py        # cleaning + feature engineering
│   ├── eda.py                  # exploratory data analysis + plots
│   ├── train_model.py          # trains & compares 6 models, saves the best
│   ├── predict.py              # loads saved model, predicts on new cars
│   └── plot_feature_importance.py
├── models/
│   └── car_price_model.pkl     # saved trained pipeline
├── outputs/                    # all generated charts + result tables
├── app.py                      # Streamlit web app for live demo
├── requirements.txt
└── README.md
```

## Dataset

This project uses the classic **CarDekho used-car dataset** from Kaggle.
Columns: `Car_Name, Year, Selling_Price, Present_Price, Kms_Driven,
Fuel_Type, Seller_Type, Transmission, Owner`.

- `Selling_Price` — the price the car actually sold/listed for (target variable)
- `Present_Price` — the current showroom price of that model when new
- `Owner` — number of previous owners (0, 1, or 3)

299 clean rows after removing duplicates and invalid entries.

## How to Run

```bash
pip install -r requirements.txt

# 1. Make sure data/car_data.csv is your downloaded Kaggle file
# 2. Clean & preprocess
python src/preprocessing.py

# 3. Run EDA (saves 6 plots to outputs/)
python src/eda.py

# 4. Train & compare models (saves best model to models/)
python src/train_model.py

# 5. Feature importance chart
python src/plot_feature_importance.py

# 6. Try predictions
python src/predict.py

# 7. Launch the interactive demo app
streamlit run app.py
```

## Models Compared

| Model | R² Score | MAE (Lakhs) | RMSE (Lakhs) |
|---|---|---|---|
| Linear Regression | 0.697 | 1.474 | 2.796 |
| Ridge Regression | 0.776 | 1.345 | 2.402 |
| Lasso Regression | 0.756 | 1.438 | 2.508 |
| **Decision Tree (best)** | **0.837** | **1.070** | **2.047** |
| Random Forest | 0.585 | 1.360 | 3.271 |
| Gradient Boosting | 0.721 | 1.150 | 2.681 |

The Decision Tree Regressor performed best on this dataset. Note: with
only ~300 rows, results can shift noticeably between runs/splits — this
is worth mentioning honestly in your presentation as a dataset-size
limitation, not a modeling mistake.

## Key Insights (for your presentation)

- **`Present_Price` (original showroom price) is by far the strongest
  predictor** of resale value (~92% of feature importance) — makes sense,
  since a car's starting price anchors its resale value.
- **Car age** is the second most useful feature — older cars, unsurprisingly,
  sell for less.
- Fuel type, transmission, and ownership history matter much less once
  present price and age are accounted for.
- The dataset is small (~300 rows), so simpler models (Decision Tree, Ridge)
  outperform more complex ensembles like Random Forest here — a good
  teaching point about matching model complexity to dataset size.

## Suggested Presentation Flow

1. Problem statement + business relevance (used-car marketplaces like
   CarDekho, Cars24, OLX Autos)
2. Dataset overview + EDA visuals (`outputs/*.png`)
3. Preprocessing & feature engineering choices
4. Model comparison table
5. Feature importance discussion
6. **Live demo** using the Streamlit app or `predict.py`
7. Limitations & future work (see below)

## Limitations & Future Work

- Small dataset (~300 rows) limits how complex a model can reliably be.
- Doesn't account for real-time market demand, seasonal effects, or
  regional price variation.
- Could be extended with: a larger Kaggle dataset (e.g. "Vehicle Dataset
  from CarDekho" with mileage/engine/power features), hyperparameter
  tuning, SHAP values for explainability, or deployment via a hosted web app.

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Streamlit
