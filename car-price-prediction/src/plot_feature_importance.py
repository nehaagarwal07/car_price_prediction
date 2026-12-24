"""
plot_feature_importance.py
---------------------------
Reads outputs/feature_importance.csv and saves a bar chart.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

fi = pd.read_csv("outputs/feature_importance.csv").head(10)
fi["feature"] = fi["feature"].str.replace("num__", "").str.replace("cat__", "")

plt.figure(figsize=(9, 6))
sns.barplot(data=fi, x="importance", y="feature", hue="feature",
            palette="mako", legend=False)
plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.ylabel("")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
print("Saved outputs/feature_importance.png")
