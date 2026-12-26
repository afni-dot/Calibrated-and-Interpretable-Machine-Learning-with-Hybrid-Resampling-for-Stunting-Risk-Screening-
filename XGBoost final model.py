# XGBoost final model 
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
import mlresearch.synthetic_data._gsmote as gs
from imblearn.under_sampling import TomekLinks
from sklearn.calibration import calibration_curve
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, fbeta_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, auc)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
SEED = 42
N_SPLITS = 5
N_TRIALS = 50
WEIGHT_COL = "w_final"          # change if the weight column has another name
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

CONTINUOUS = ["X1", "X2", "X3", "X8", "X10", "X15"]
ORDINAL = ["X5", "X7", "X22"]
BINARY = ["X4", "X6", "X9", "X11", "X13", "X14", "X16",
          "X17", "X18", "X19", "X20", "X21"]
NOMINAL = "X12"                 # 1 = yes, 2 = no, 3 = not yet due
FLAG_COLS = ["X2", "X3", "X4", "X5", "X6", "X7", "X22"]

LABEL = {
    "X1": "Child age", "X2": "Birth weight", "X3": "Birth length",
    "X4": "Exclusive breastfeeding", "X5": "Maternal secondhand smoke exposure",
    "X6": "Complementary feeding", "X7": "Maternal education",
    "X8": "Maternal PMT intake", "X9": "Basic immunization",
    "X10": "Maternal iron tablet (TTD) intake", "X11": "Residence (urban)",
    "X12_1": "Follow-up immunization: yes", "X12_2": "Follow-up immunization: no",
    "X12_3": "Follow-up immunization: not yet due",
    "X12_missing": "Follow-up immunization: missing",
    "X13": "Maternal employment", "X14": "Child sex (female)",
    "X15": "Child PMT intake", "X16": "Inadequate weight gain",
    "X17": "Maternal obesity", "X18": "Maternal anemia",
    "X19": "Maternal hypertension", "X20": "Maternal heart disease",
    "X21": "Maternal CED", "X22": "Gestational age at birth",
}
LABEL.update({f"{c}_missing": f"{LABEL[c]}: missing" for c in FLAG_COLS})


# ---------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# PREPROCESSING: MICE -> rounding -> log1p -> standardization
# (everything is fitted on training data ONLY)
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# MODEL, METRICS, CALIBRATION
# ---------------------------------------------------------------------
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


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(y, p, w):
    lr = LogisticRegression(C=1e12, max_iter=1000)
    lr.fit(logit(p), y, sample_weight=w / w.mean())
    return lambda q: lr.predict_proba(logit(q))[:, 1]


def calibration_stats(y, p):
    slope = LogisticRegression(C=1e12, max_iter=1000).fit(logit(p), y).coef_[0, 0]
    return {"mean_predicted": p.mean(), "observed": y.mean(),
            "brier": brier_score_loss(y, p),
            "calibration_in_the_large": p.mean() - y.mean(),
            "slope": slope, "roc_auc": roc_auc_score(y, p), "pr_auc": pr_auc(y, p)}


def tune(X_tr, y_tr, w_tr, X_val, y_val, w_val):
    def objective(t):
        params = {
            "n_estimators": t.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": t.suggest_int("max_depth", 3, 7),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "subsample": t.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.60, 0.90),
            "colsample_bylevel": t.suggest_float("colsample_bylevel", 0.60, 0.90),
            "min_child_weight": t.suggest_int("min_child_weight", 1, 10),
            "gamma": t.suggest_float("gamma", 0.01, 3.0),
            "reg_alpha": t.suggest_float("reg_alpha", 0.01, 5.0, log=True),
            "reg_lambda": t.suggest_float("reg_lambda", 0.01, 10.0, log=True),
        }
        model = fit_xgb(X_tr, y_tr, w_tr, params)
        return pr_auc(y_val, model.predict_proba(X_val)[:, 1], w_val)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS)
    return study.best_params, study.best_value


# ---------------------------------------------------------------------
# MAIN EXPERIMENTS
# ---------------------------------------------------------------------
def main(path):
    X, y, w = load_data(path)
    print(f"n = {len(y)}, stunting = {y.sum()} ({y.mean():.2%})")
    T = {k: [] for k in ["T8", "T9", "T10", "T15", "T16", "T17", "T18"]}
    oof = {k: np.zeros(len(y)) for k in ["raw", "cal", "thr"]}
    shap_inputs = []

    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        print(f"Fold {fold}/{N_SPLITS} ...", flush=True)
        inner_tr, inner_val = train_test_split(
            tr, test_size=0.2, stratify=y[tr], random_state=SEED)

        # --- inner split: tuning, calibrator, threshold -----------------
        Xi, Xv = preprocess(X.iloc[inner_tr], X.iloc[inner_val])
        Xi_r, yi_r, wi_r, _ = resample(Xi, y[inner_tr], w[inner_tr])
        best, score = tune(Xi_r, yi_r, wi_r, Xv, y[inner_val], w[inner_val])
        # the inner model never sees inner_val during training
        p_val = fit_xgb(Xi_r, yi_r, wi_r, best).predict_proba(Xv)[:, 1]
        calibrate = fit_platt(y[inner_val], p_val, w[inner_val])
        p_val_cal = calibrate(p_val)
        thr = max(THRESHOLDS, key=lambda t: fbeta_score(
            y[inner_val], p_val_cal >= t, beta=2, zero_division=0))

        # --- outer fold -------------------------------------------------
        Xtr, Xte = preprocess(X.iloc[tr], X.iloc[te])
        Xr, yr, wr, info = resample(Xtr, y[tr], w[tr])

        default = fit_xgb(Xr, yr, wr)                  # default + resampling
        final = fit_xgb(Xr, yr, wr, best)              # tuned + resampling

        p_def = default.predict_proba(Xte)[:, 1]
        p_raw = final.predict_proba(Xte)[:, 1]
        p_cal = calibrate(p_raw)
        oof["raw"][te], oof["cal"][te], oof["thr"][te] = p_raw, p_cal, thr
        yt, wt = y[te], w[te]

        T["T8"].append({"fold": fold, **info, "validation": len(te),
                        "validation_stunted": int(yt.sum())})
        T["T9"].append({"fold": fold, "inner_pr_auc": score, **best})
        T["T10"].append({"fold": fold, "default": pr_auc(yt, p_def),
                         "tuned": pr_auc(yt, p_raw),
                         "delta": pr_auc(yt, p_raw) - pr_auc(yt, p_def)})
        T["T15"].append({"fold": fold, **evaluate(yt, p_raw, 0.5)})
        for name, p in [("uncalibrated", p_raw), ("calibrated", p_cal)]:
            T["T16"].append({"fold": fold, "version": name,
                             **calibration_stats(yt, p)})
        for name, p, t in [("uncalibrated_0.50", p_raw, 0.5),
                           ("calibrated_0.50", p_cal, 0.5),
                           ("calibrated_screening", p_cal, thr)]:
            T["T17"].append({"fold": fold, "setting": name, "threshold": t,
                             **evaluate(yt, p, t)})
        for name, weights in [("unweighted", None), ("weighted", wt)]:
            T["T18"].append({"fold": fold, "version": name,
                             **evaluate(yt, p_cal, thr, weights)})

        shap_inputs.append((final, Xte))

    # --- save tables ---------------------------------------------------
    keys = {"T16": "version", "T17": "setting", "T18": "version"}
    with pd.ExcelWriter("results_xgboost.xlsx") as xl:
        for name, rows in T.items():
            df = pd.DataFrame(rows)
            df.to_excel(xl, sheet_name=f"{name}_per_fold", index=False)
            summary = (df.drop(columns="fold").groupby(keys[name], sort=False).mean()
                       if name in keys else
                       df.drop(columns="fold").mean().to_frame("mean").T)
            summary.to_excel(xl, sheet_name=f"{name}_mean")
            print(f"\n=== {name} ===\n{summary.round(4).T.to_string()}")

    # --- figures ---------------------------------------------------------
    plt.figure(figsize=(6, 5))
    for key, lab in [("raw", "Uncalibrated"), ("cal", "Calibrated (Platt)")]:
        obs, pred = calibration_curve(y, oof[key], n_bins=10, strategy="quantile")
        plt.plot(pred, obs, "o-", label=lab)
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed proportion")
    plt.legend()
    plt.savefig("figure2_reliability.png", dpi=300, bbox_inches="tight")
    plt.close()

    prec, rec, _ = precision_recall_curve(y, oof["cal"])
    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec)
    plt.axhline(y.mean(), ls="--", color="gray", label="No skill")
    for pred, lab in [(oof["cal"] >= 0.5, "Threshold 0.50"),
                      (oof["cal"] >= oof["thr"], "Screening threshold")]:
        plt.scatter(recall_score(y, pred),
                    precision_score(y, pred, zero_division=0), label=lab, zorder=3)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.savefig("figure3_pr_curve.png", dpi=300, bbox_inches="tight")
    plt.close()

    with open("shap_inputs.pkl", "wb") as f:
        pickle.dump({"folds": shap_inputs,
                     "labels": [LABEL[c] for c in X.columns]}, f)
    print("\nDone: results_xgboost.xlsx, figure2-3.png, shap_inputs.pkl")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        N_TRIALS = int(sys.argv[2])      # for quick tests only
    main(sys.argv[1] if len(sys.argv) > 1 else "data.xlsx")
