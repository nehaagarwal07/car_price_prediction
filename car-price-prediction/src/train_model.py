"""
train_model.py
----------------
Trains and compares multiple regression models on the real CarDekho
dataset, picks the best one, and saves it to disk.
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from preprocessing import load_and_clean, get_feature_target_split


def build_preprocessor(X):
    num_features = X.select_dtypes(include=np.number).columns.tolist()
    cat_features = X.select_dtypes(exclude=np.number).columns.tolist()

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ])
    return preprocessor


def evaluate(model, X_test, y_test, name):
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"{name:20s} | R2: {r2:.4f} | MAE: {mae:.3f} Lakhs | RMSE: {rmse:.3f} Lakhs")
    return {"model": name, "r2": r2, "mae": mae, "rmse": rmse}


def main():
    print("Loading and cleaning data...")
    df = load_and_clean()
    X, y = get_feature_target_split(df)

    # small dataset (~300 rows) -> keep a reasonable test size
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(X)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.01),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    print("\nTraining & evaluating models...\n")
    print(f"{'Model':20s} | {'R2':6s} | {'MAE':12s} | {'RMSE':12s}")
    print("-" * 65)

    results = []
    fitted_pipelines = {}

    for name, model in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", model),
        ])
        pipe.fit(X_train, y_train)
        result = evaluate(pipe, X_test, y_test, name)
        results.append(result)
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values("r2", ascending=False)
    print("\nModel comparison (sorted by R2):")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_pipeline = fitted_pipelines[best_name]
    print(f"\nBest model: {best_name}")

    joblib.dump(best_pipeline, "models/car_price_model.pkl")
    results_df.to_csv("outputs/model_comparison.csv", index=False)
    print("\nSaved best model to models/car_price_model.pkl")
    print("Saved comparison table to outputs/model_comparison.csv")

    # --- Feature importance (if available) ---
    try:
        regressor = best_pipeline.named_steps["regressor"]
        preproc = best_pipeline.named_steps["preprocessor"]
        feature_names = preproc.get_feature_names_out()
        importances = regressor.feature_importances_
        fi_df = pd.DataFrame({
            "feature": feature_names, "importance": importances
        }).sort_values("importance", ascending=False).head(15)
        fi_df.to_csv("outputs/feature_importance.csv", index=False)
        print("\nTop features:\n", fi_df.to_string(index=False))
    except AttributeError:
        print("\n(Feature importances not available for this model type.)")


if __name__ == "__main__":
    main()
