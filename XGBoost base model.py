# XGBoost base model 
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, fbeta_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
N_SPLITS = 5
WEIGHT_COL = "w_final"          # change if the weight column has another name
CONTINUOUS = ["X1", "X2", "X3", "X8", "X10", "X15"]
ORDINAL = ["X5", "X7", "X22"]
BINARY = ["X4", "X6", "X9", "X11", "X13", "X14", "X16",
          "X17", "X18", "X19", "X20", "X21"]
NOMINAL = "X12"                 # 1 = yes, 2 = no, 3 = not yet due
FLAG_COLS = ["X2", "X3", "X4", "X5", "X6", "X7", "X22"]


def load_data(path):
    df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
    need = ["Y", WEIGHT_COL, NOMINAL] + CONTINUOUS + ORDINAL + BINARY
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    df = df[need].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Y"]).reset_index(drop=True)
    if df[WEIGHT_COL].isna().any() or (df[WEIGHT_COL] <= 0).any():
        raise ValueError("Survey weights must be present and positive.")

    y = df["Y"].astype(int).to_numpy()
    w = df[WEIGHT_COL].to_numpy(float)
    X = df[CONTINUOUS + ORDINAL + BINARY].copy()
    for k in (1, 2, 3):
        X[f"X12_{k}"] = (df[NOMINAL] == k).astype(int)
    X["X12_missing"] = df[NOMINAL].isna().astype(int)
    for c in FLAG_COLS:
        X[f"{c}_missing"] = df[c].isna().astype(int)
    return X, y, w


def preprocess(X_fit, *others):
    imputer = IterativeImputer(max_iter=10, random_state=SEED)
    imputer.fit(X_fit)
    categorical = [c for c in X_fit.columns if c not in CONTINUOUS]
    lo, hi = X_fit[categorical].min(), X_fit[categorical].max()

    def impute(X):
        Z = pd.DataFrame(imputer.transform(X), columns=X.columns)
        Z[categorical] = Z[categorical].round().clip(lo, hi, axis=1)
        Z[CONTINUOUS] = np.log1p(Z[CONTINUOUS].clip(lower=0))
        return Z

    fit = impute(X_fit)
    cont = CONTINUOUS + ORDINAL          # ordinals treated as numeric
    scaler = StandardScaler().fit(fit[cont])

    def finish(Z):
        Z[cont] = scaler.transform(Z[cont])
        return Z

    return [finish(fit)] + [finish(impute(X)) for X in others]


def fit_xgb(X, y, w, params=None):
    model = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                              tree_method="hist", random_state=SEED,
                              n_jobs=-1, **(params or {}))
    model.fit(X, y, sample_weight=w / w.mean())
    return model


def pr_auc(y, p, w=None):
    prec, rec, _ = precision_recall_curve(y, p, sample_weight=w)
    return auc(rec, prec)


def evaluate(y, p, threshold, w=None):
    pred = (p >= threshold).astype(int)
    kw = {"sample_weight": w}
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1], **kw).ravel()
    total = tn + fp + fn + tp
    return {
        "prevalence": (tp + fn) / total,
        "accuracy": accuracy_score(y, pred, **kw),
        "balanced_accuracy": balanced_accuracy_score(y, pred, **kw),
        "precision": precision_score(y, pred, zero_division=0, **kw),
        "recall": recall_score(y, pred, zero_division=0, **kw),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, pred, zero_division=0, **kw),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0, **kw),
        "pr_auc": pr_auc(y, p, w),
        "average_precision": average_precision_score(y, p, **kw),
        "roc_auc": roc_auc_score(y, p, **kw),
        "brier": brier_score_loss(y, p, **kw),
        "flagged_per_1000": 1000 * (tp + fp) / total,
        "detected_per_1000": 1000 * tp / total,
        "false_alarm_per_1000": 1000 * fp / total,
        "missed_per_1000": 1000 * fn / total,
    }


def save(filename, sheets):
    with pd.ExcelWriter(filename) as xl:
        for name, rows in sheets.items():
            df = pd.DataFrame(rows).set_index("fold")
            df.loc["mean"] = df.mean()
            df.to_excel(xl, sheet_name=name)
            print(f"\n{name}\n{df.round(4).T.to_string()}")


def main(path):
    X, y, w = load_data(path)
    print(f"n = {len(y)}, stunting = {y.sum()} ({y.mean():.2%})")
    rows = []
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        X_train, X_test = preprocess(X.iloc[tr], X.iloc[te])
        model = fit_xgb(X_train, y[tr], w[tr])
        p = model.predict_proba(X_test)[:, 1]
        rows.append({"fold": fold, **evaluate(y[te], p, 0.5)})
    save("base_results.xlsx", {"Table7_base": rows})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data.xlsx")
