# XGBoost tuning (Optuna, 50 trials)
import sys

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import xgboost_mice_stunting as s

if len(sys.argv) > 2:
    s.N_TRIALS = int(sys.argv[2])            

X, y, w = s.load_data(sys.argv[1] if len(sys.argv) > 1 else "data.xlsx")
table9, table10 = [], []
skf = StratifiedKFold(s.N_SPLITS, shuffle=True, random_state=s.SEED)

for fold, (tr, te) in enumerate(skf.split(X, y), 1):
    inner_tr, inner_val = train_test_split(
        tr, test_size=0.2, stratify=y[tr], random_state=s.SEED)

    Xi, Xv = s.preprocess(X.iloc[inner_tr], X.iloc[inner_val])
    Xi_r, yi_r, wi_r, _ = s.resample(Xi, y[inner_tr], w[inner_tr])
    best, score = s.tune(Xi_r, yi_r, wi_r, Xv, y[inner_val], w[inner_val])
    table9.append({"fold": fold, "inner_pr_auc": score, **best})

    Xtr, Xte = s.preprocess(X.iloc[tr], X.iloc[te])
    Xr, yr, wr, _ = s.resample(Xtr, y[tr], w[tr])
    default, tuned = [
        s.pr_auc(y[te], s.fit_xgb(Xr, yr, wr, p).predict_proba(Xte)[:, 1])
        for p in (None, best)]
    table10.append({"fold": fold, "default": default, "tuned": tuned,
                    "delta": tuned - default})
    print(f"Fold {fold} done", flush=True)

with pd.ExcelWriter("tuning_results.xlsx") as xl:
    for name, rows in [("Table9", table9), ("Table10", table10)]:
        df = pd.DataFrame(rows).set_index("fold")
        df.loc["mean"] = df.mean()
        df.to_excel(xl, sheet_name=name)
        print(f"\n{name}\n{df.round(4).T.to_string()}")
