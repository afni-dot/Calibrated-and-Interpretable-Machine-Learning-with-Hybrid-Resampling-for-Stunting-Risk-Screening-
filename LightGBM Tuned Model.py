
# LightGBM Tuned Model 

import sys
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from imblearn.under_sampling import TomekLinks
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Import standard SMOTENC and GeometricSMOTE
try:
    from imblearn.over_sampling import SMOTENC
except ImportError:
    SMOTENC = None

try:
    from mlresearch.synthetic_data import GeometricSMOTE
except ImportError:
    from imblearn.over_sampling import SMOTENC as GeometricSMOTE


# ============================================================
# STEP 1: GLOBAL CONFIGURATION (Aligned with Manuscript)
# ============================================================
N_SPLITS = 5
RANDOM_STATE = 42
N_TRIALS_BHO = 50
INNER_VAL_SIZE = 0.2
SAMPLING_STRATEGY = 0.5
BETA_SCORE = 2  # F2-score for screening threshold selection

CONTINUOUS_COLS = ["X1", "X2", "X3", "X8", "X10", "X15"]
ORDINAL_COLS = ["X5", "X7", "X22"]
BINARY_COLS = ["X4", "X6", "X9", "X11", "X13", "X14", "X16", "X17", "X18", "X19", "X20", "X21"]
NOMINAL_MULTI_COLS = ["X12"]
MISSING_SIGNAL_COLS = ["X2", "X3", "X4", "X5", "X6", "X7", "X22"]

#  MODELING, BHO & EVALUATION 

def compute_pr_auc(y_true, y_prob, sample_weight=None):
    prec, rec, _ = precision_recall_curve(y_true, y_prob, sample_weight=sample_weight)
    return auc(rec, prec)


def find_best_threshold(y_val, val_prob, beta=2):
    """Select screening threshold maximizing F-beta score on the inner validation set."""
    prec, rec, thresholds = precision_recall_curve(y_val, val_prob)
    if len(thresholds) == 0:
        return 0.5
    f_scores = [
        (1 + beta**2) * (p * r) / ((beta**2 * p) + r + 1e-8)
        for p, r in zip(prec, rec)
    ]
    return float(thresholds[np.argmax(f_scores)])


def compute_metrics_extended(y_true, y_pred, y_prob, sample_weight=None):
    cm = confusion_matrix(y_true, y_pred, sample_weight=sample_weight)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred, sample_weight=sample_weight),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred, sample_weight=sample_weight),
        "precision": precision_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0, sample_weight=sample_weight),
        "pr_auc": compute_pr_auc(y_true, y_prob, sample_weight=sample_weight),
        "roc_auc": roc_auc_score(y_true, y_prob, sample_weight=sample_weight),
        "brier_score": brier_score_loss(y_true, y_prob, sample_weight=sample_weight),
        "mcc": matthews_corrcoef(y_true, y_pred, sample_weight=sample_weight),
        "confusion_matrix": cm,
    }


def run_bho_lgbm(X_train, y_train, X_val, y_val, n_trials=50):
    """Bayesian hyperparameter optimization (Optuna TPE) maximizing inner validation PR-AUC."""
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 60, 200, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.008, 0.05, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 10, 31),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 0.8),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.8),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.5, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 15.0, log=True),
            "random_state": RANDOM_STATE,
            "verbose": -1,
        }
        model = LGBMClassifier(**params)
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        return compute_pr_auc(y_val, val_prob)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value

    X_reset, y_reset, numerical_cols, categorical_cols, weights = load_and_prepare_data(df)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    fold_results = []
    balancing_results = []
    comparison_resampling_results = []
    bho_params_list = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_reset, y_reset), start=1):
        print(f"\n{'='*60}\nTUNED LIGHTGBM - FOLD {fold_idx}/{N_SPLITS}\n{'='*60}")

        X_train_raw = X_reset.iloc[train_idx].copy()
        X_test_raw = X_reset.iloc[test_idx].copy()
        y_train = y_reset.iloc[train_idx].copy()
        y_test = y_reset.iloc[test_idx].copy()

        sw_test = weights.iloc[test_idx].to_numpy() if weights is not None else None

        X_train, X_test, valid_cat_cols = preprocess_fold(
            X_train_raw, X_test_raw, numerical_cols, categorical_cols
        )
        common_cols = [c for c in X_train.columns if c in X_test.columns]
        X_train, X_test = X_train[common_cols], X_test[common_cols]

        valid_cat_cols_fold = [c for c in valid_cat_cols if c in common_cols]
        cat_idx = [X_train.columns.get_loc(c) for c in valid_cat_cols_fold]

        # Stratified 80/20 inner split for leakage-free tuning, calibration, and threshold selection
        X_tr_inner, X_val_inner, y_tr_inner, y_val_inner = train_test_split(
            X_train, y_train, test_size=INNER_VAL_SIZE, stratify=y_train, random_state=RANDOM_STATE
        )

        # Hybrid resampling: Geometric SMOTE-NC + Tomek Links (inner train only)
        gsmote = GeometricSMOTE(
            categorical_features=cat_idx,
            sampling_strategy=SAMPLING_STRATEGY,
            random_state=RANDOM_STATE,
        )
        tomek = TomekLinks()

        X_tr_inner_gsm, y_tr_inner_gsm = gsmote.fit_resample(X_tr_inner, y_tr_inner)
        X_tr_inner_res, y_tr_inner_res = tomek.fit_resample(X_tr_inner_gsm, y_tr_inner_gsm)

        # Bayesian Hyperparameter Optimization (Optuna TPE, 50 trials)
        best_params, best_val_score = run_bho_lgbm(
            X_tr_inner_res, y_tr_inner_res, X_val_inner, y_val_inner, n_trials=N_TRIALS_BHO
        )
        bho_row = {"Fold": fold_idx, "Best_PR_AUC_Val": round(best_val_score, 4)}
        for k_p, v_p in best_params.items():

        X_train_gsm, y_train_gsm = gsmote.fit_resample(X_train, y_train)
        X_train_res, y_train_res = tomek.fit_resample(X_train_gsm, y_train_gsm)

        n_init_0, n_init_1 = int((y_train == 0).sum()), int((y_train == 1).sum())
        n_gsm_0, n_gsm_1 = int((y_train_gsm == 0).sum()), int((y_train_gsm == 1).sum())
        n_final_0, n_final_1 = int((y_train_res == 0).sum()), int((y_train_res == 1).sum())

        balancing_results.append({
            "Fold": fold_idx,
            "Total_Before": len(y_train),
            "Non_Stunted_Before": n_init_0,
            "Stunted_Before": n_init_1,
            "IR_Before": round(n_init_0 / n_init_1, 2) if n_init_1 > 0 else 0,
            "Synthetic_G_SMOTENC": n_gsm_1 - n_init_1,
            "Tomek_Removed_Non_Stunted": n_gsm_0 - n_final_0,
            "Tomek_Removed_Stunted": n_gsm_1 - n_final_1,
            "Total_Removed_Tomek": (n_gsm_0 - n_final_0) + (n_gsm_1 - n_final_1),
            "Total_After": len(y_train_res),
            "Non_Stunted_After": n_final_0,
            "Stunted_After": n_final_1,
        })

          final_model = LGBMClassifier(**best_params, verbose=-1)
        final_model.fit(X_train_res, y_train_res)

        calibrator = CalibratedClassifierCV(final_model, method="sigmoid", cv="prefit")
        calibrator.fit(X_val_inner, y_val_inner)

        val_prob_cal = calibrator.predict_proba(X_val_inner)[:, 1]
        best_threshold = find_best_threshold(y_val_inner, val_prob_cal, beta=BETA_SCORE)

        y_prob_test = calibrator.predict_proba(X_test)[:, 1]
        y_pred_test = (y_prob_test >= best_threshold).astype(int)
        metrics = compute_metrics_extended(y_test, y_pred_test, y_prob_test, sample_weight=sw_test)

        comparison_resampling_results.append({
            "Fold": fold_idx,
            "SMOTE_NC_PR_AUC": pr_auc_smote,
            "SMOTE_NC_ROC_AUC": roc_auc_smote,
            "Geometric_SMOTE_NC_PR_AUC": metrics["pr_auc"],
            "Geometric_SMOTE_NC_ROC_AUC": metrics["roc_auc"],
        })

        metrics.update({
            "fold": fold_idx,
            "threshold_used": round(best_threshold, 4),
            "n_features": X_train_res.shape[1],
        })
        fold_results.append(metrics)

   
    df_bal = pd.DataFrame(balancing_results)
    mean_bal = df_bal.mean(numeric_only=True).round(1).to_dict()
    mean_bal["Fold"] = "Mean"
    df_bal_complete = pd.concat([df_bal, pd.DataFrame([mean_bal])], ignore_index=True)

    df_bho = pd.DataFrame(bho_params_list)
    mean_bho = df_bho.mean(numeric_only=True).round(4).to_dict()
    mean_bho["Fold"] = "Mean"
    df_bho_complete = pd.concat([df_bho, pd.DataFrame([mean_bho])], ignore_index=True)

    summary_df = pd.DataFrame(fold_results)
    df_comp_resampling = pd.DataFrame(comparison_resampling_results)
    total_cm = np.sum([r["confusion_matrix"] for r in fold_results], axis=0)

    print(f"\n{'='*80}\nG-SMOTENC + TOMEK LINKS BALANCING EVALUATION TABLE\n{'='*80}")
    print(df_bal_complete.to_string(index=False))

    print(f"\n{'='*80}\nBHO LIGHTGBM HYPERPARAMETER TUNING RESULTS\n{'='*80}")
    print(df_bho_complete.to_string(index=False))

    print(f"\n{'='*80}\nTUNED LIGHTGBM 5-FOLD CV TEST PERFORMANCE\n{'='*80}")
    test_cols = [c for c in summary_df.columns if c != "confusion_matrix"]
    print(summary_df[test_cols].set_index("fold").round(4))

    excel_filename = "Tuned_LightGBM_Stunting_Results.xlsx"
    with pd.ExcelWriter(excel_filename, engine="openpyxl") as writer:
        df_bho_complete.to_excel(writer, sheet_name="BHO_Hyperparameters", index=False)
        df_bal_complete.to_excel(writer, sheet_name="Balancing_Evaluation", index=False)
        summary_df.drop(columns=["confusion_matrix"]).to_excel(writer, sheet_name="Metrics_Per_Fold", index=False)
        df_comp_resampling.to_excel(writer, sheet_name="SMOTE_vs_GSMOTE", index=False)
        pd.DataFrame(
            total_cm,
            index=["Actual Non-Stunted (0)", "Actual Stunted (1)"],
            columns=["Predicted Non-Stunted (0)", "Predicted Stunted (1)"],
        ).to_excel(writer, sheet_name="Confusion_Matrix")

    print(f"\nResults saved to: {excel_filename}")


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data.xlsx"
    df_input = pd.read_csv(data_path) if data_path.lower().endswith(".csv") else pd.read_excel(data_path)
    run_tuned_lightgbm(df_input)
