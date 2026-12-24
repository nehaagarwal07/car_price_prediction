"""
preprocessing.py
-----------------
Cleans the real Kaggle car dataset (Car_Name, Year, Selling_Price,
Present_Price, Kms_Driven, Fuel_Type, Seller_Type, Transmission, Owner)
and engineers useful features for modeling.
"""

import pandas as pd
import numpy as np

CURRENT_YEAR = 2026


def load_and_clean(path="data/car_data.csv"):
    df = pd.read_csv(path)

    # --- Basic cleaning ---
    df = df.drop_duplicates()
    df = df[df["Selling_Price"] > 0]
    df = df[df["Kms_Driven"] > 0]

    # --- Feature engineering ---
    df["car_age"] = CURRENT_YEAR - df["Year"]

    # Extract a rough "brand" from the first word of Car_Name.
    # (This dataset has no separate brand column; Car_Name is a lowercase
    # model name like "swift", "innova", or a full bike name like
    # "Royal Enfield Classic 350".)
    df["brand"] = df["Car_Name"].astype(str).str.split().str[0].str.lower()

    # Present_Price (current ex-showroom price) is one of the strongest
    # predictors of resale value, so we keep it as-is.

    # Drop columns we don't feed into the model directly
    df = df.drop(columns=["Car_Name", "Year"])

    # Standardize column names to lowercase for convenience
    df.columns = [c.lower() for c in df.columns]

    return df


def get_feature_target_split(df, target="selling_price"):
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


if __name__ == "__main__":
    df = load_and_clean()
    print(df.info())
    print()
    print(df.describe())
    df.to_csv("data/car_data_clean.csv", index=False)
    print("\nSaved cleaned data to data/car_data_clean.csv")
