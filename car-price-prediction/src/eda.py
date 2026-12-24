"""
eda.py
------
Exploratory Data Analysis for the Car Price Prediction project
(real Kaggle CarDekho dataset). Saves plots to outputs/.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

df = pd.read_csv("data/car_data_clean.csv")

# 1. Price distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["selling_price"], bins=30, kde=True, color="steelblue")
plt.title("Distribution of Selling Price (Lakhs)")
plt.xlabel("Selling Price (Lakhs INR)")
plt.tight_layout()
plt.savefig("outputs/price_distribution.png", dpi=150)
plt.close()

# 2. Price vs Car Age
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="car_age", y="selling_price",
                 hue="transmission", alpha=0.7)
plt.title("Price vs Car Age")
plt.xlabel("Car Age (years)")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()
plt.savefig("outputs/price_vs_age.png", dpi=150)
plt.close()

# 3. Price by fuel type
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="fuel_type", y="selling_price")
plt.title("Selling Price by Fuel Type")
plt.tight_layout()
plt.savefig("outputs/price_by_fuel.png", dpi=150)
plt.close()

# 4. Present Price vs Selling Price (key relationship)
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="present_price", y="selling_price", alpha=0.7)
plt.title("Present (Showroom) Price vs Selling Price")
plt.xlabel("Present Price (Lakhs)")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()
plt.savefig("outputs/present_vs_selling_price.png", dpi=150)
plt.close()

# 5. Correlation heatmap (numeric features)
plt.figure(figsize=(8, 6))
num_df = df.select_dtypes(include="number")
sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150)
plt.close()

# 6. Average price by brand (top 10 by count, to keep it readable)
plt.figure(figsize=(10, 6))
top_brands = df["brand"].value_counts().head(10).index
brand_avg = (df[df["brand"].isin(top_brands)]
             .groupby("brand")["selling_price"].mean()
             .sort_values(ascending=False))
sns.barplot(x=brand_avg.values, y=brand_avg.index, hue=brand_avg.index,
            palette="viridis", legend=False)
plt.title("Average Selling Price by Brand (Top 10 by frequency)")
plt.xlabel("Average Price (Lakhs)")
plt.tight_layout()
plt.savefig("outputs/avg_price_by_brand.png", dpi=150)
plt.close()

print("EDA complete. 6 plots saved to outputs/")
