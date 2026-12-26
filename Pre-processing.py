import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler

SEED = 42
WEIGHT_COL = "w_final"

CONTINUOUS = ["X1", "X2", "X3", "X8", "X10", "X15"]
ORDINAL = ["X5", "X7", "X22"]
BINARY = [
    "X4", "X6", "X9", "X11", "X13", "X14",
    "X16", "X17", "X18", "X19", "X20", "X21",
]
NOMINAL = "X12"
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
        Z = pd.DataFrame(imputer.transform(X), columns=X.columns, index=X.index)
        Z[categorical] = Z[categorical].round().clip(lo, hi, axis=1)
        Z[CONTINUOUS] = np.log1p(Z[CONTINUOUS].clip(lower=0))
        return Z

    fit = impute(X_fit)
    cont = CONTINUOUS + ORDINAL
    scaler = StandardScaler().fit(fit[cont])

    def finish(Z):
        Z = Z.copy()
        Z[cont] = scaler.transform(Z[cont])
        return Z

    return [finish(fit)] + [finish(impute(X)) for X in others]
