# SHAP 
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

with open("shap_inputs.pkl", "rb") as f:
    saved = pickle.load(f)

values, data = [], []
for model, X_test in saved["folds"]:  # original records only, no synthetic data
    values.append(shap.TreeExplainer(model).shap_values(X_test))
    data.append(X_test)

values = np.vstack(values)
data = pd.concat(data, ignore_index=True)
data.columns = saved["labels"]

importance = (pd.Series(np.abs(values).mean(axis=0), index=data.columns,
                        name="mean_abs_shap").sort_values(ascending=False))
importance.to_excel("shap_importance.xlsx")
print(importance.head(20).round(4).to_string())

shap.summary_plot(values, data, max_display=20, show=False)
plt.savefig("figure4_shap.png", dpi=300, bbox_inches="tight")
plt.close()
