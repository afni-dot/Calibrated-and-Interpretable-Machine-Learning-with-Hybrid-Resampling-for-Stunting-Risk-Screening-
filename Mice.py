import sys

import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.model_selection import StratifiedKFold

SEED = 42
CONTINUOUS = ["X1", "X2", "X3", "X8", "X10", "X15"]
ORDINAL = ["X5", "X7", "X22"]
BINARY = ["X4", "X6", "X9", "X11", "X13", "X14", "X16",
          "X17", "X18", "X19", "X20", "X21"]
FLAG_COLS = ["X2", "X3", "X4", "X5", "X6", "X7", "X22"]


def load_data(path):
    df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
    cols = ["Y", "X12"] + CONTINUOUS + ORDINAL + BINARY
    df = df[cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Y"]).reset_index(drop=True)

    X = df[CONTINUOUS + ORDINAL + BINARY].copy()
    for k in (1, 2, 3):                       # one-hot booster immunization
        X[f"X12_{k}"] = (df["X12"] == k).astype(int)
    X["X12_missing"] = df["X12"].isna().astype(int)
    for c in FLAG_COLS:                       # missingness indicator
        X[f"{c}_missing"] = df[c].isna().astype(int)
    return X, df["Y"].astype(int)


def mice_impute(X_train, X_test):
    """Fit MICE only on the training data, then apply to the test data."""
    imputer = IterativeImputer(max_iter=10, random_state=SEED)
    imputer.fit(X_train)
    categorical = [c for c in X_train.columns if c not in CONTINUOUS]
    lo, hi = X_train[categorical].min(), X_train[categorical].max()

    def apply(X):
        Z = pd.DataFrame(imputer.transform(X), columns=X.columns, index=X.index)
        Z[categorical] = Z[categorical].round().clip(lo, hi, axis=1)
        return Z

    return apply(X_train), apply(X_test)


def diagnostic(X):
    """Table 6: before vs. after MICE (full dataset, descriptive only)."""
    Z, _ = mice_impute(X, X)
    rows = []
    for c in FLAG_COLS:
        row = {"variable": c, "missing": int(X[c].isna().sum())}
        if c in CONTINUOUS:
            row.update(mean_before=X[c].mean(), mean_after=Z[c].mean(),
                       sd_before=X[c].std(), sd_after=Z[c].std())
        else:
            row.update(mode_before=X[c].mode()[0], mode_after=Z[c].mode()[0])
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    X, y = load_data(sys.argv[1] if len(sys.argv) > 1 else "data.xlsx")

    table6 = diagnostic(X)
    print(table6.round(2).to_string(index=False))
    table6.to_excel("table6_mice.xlsx", index=False)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        X_train, X_test = mice_impute(X.iloc[tr], X.iloc[te])
        print(f"Fold {fold}: train missing = {int(X_train.isna().sum().sum())}, "
              f"test = {int(X_test.isna().sum().sum())}")
