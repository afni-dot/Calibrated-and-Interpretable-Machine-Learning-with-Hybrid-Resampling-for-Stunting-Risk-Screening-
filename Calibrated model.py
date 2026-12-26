
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as m

optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED, TRIALS = 42, 50
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)

LABEL = {
    "X1": "Child age",
    "X2": "Birth weight",
    "X3": "Birth length",
    "X4": "Exclusive breastfeeding (0-5 months)",
    "X5": "Maternal secondhand smoke exposure",
    "X6": "Complementary feeding",
    "X7": "Maternal education",
    "X8": "Maternal supplementary food (PMT) intake",
    "X9": "Basic immunization",
    "X10": "Maternal iron tablet (TTD) intake",
    "X11": "Residence (urban)",
    "X12_1": "Follow-up immunization: yes",
    "X12_2": "Follow-up immunization: no",
    "X12_3": "Follow-up immunization: not yet due",
    "X12_missing": "Follow-up immunization: missing",
    "X13": "Maternal employment",
    "X14": "Child sex (female)",
    "X15": "Child supplementary food (PMT) intake",
    "X16": "Inadequate weight gain",
    "X17": "Maternal obesity",
    "X18": "Maternal anemia",
    "X19": "Maternal hypertension",
    "X20": "Maternal heart disease",
    "X21": "Maternal chronic energy deficiency (CED)",
    "X22": "Gestational age at birth",
}
for k in ["X2", "X3", "X4", "X5", "X6", "X7", "X22"]:
    LABEL[k + "_missing"] = LABEL[k] + ": missing"


def parse_numeric(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", "."), errors="coerce")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def pr_auc(yt, p, sw=None):
    pre, rec, _ = m.precision_recall_curve(yt, p, sample_weight=sw)
    return m.auc(rec, pre)


def calibration_metrics(yt, p, sw):
    lr = LogisticRegression(C=1e6).fit(logit(p), yt, sample_weight=sw)
    rp, obs = np.average(p, weights=sw), np.average(yt, weights=sw)
    return dict(
        mean_pred=rp,
        observed=obs,
        brier=m.brier_score_loss(yt, p, sample_weight=sw),
        in_the_large=rp - obs,
        intercept=lr.intercept_[0],
        slope=lr.coef_[0, 0],
        pr_auc=pr_auc(yt, p, sw),
        roc_auc=m.roc_auc_score(yt, p, sample_weight=sw),
    )


def metrics_at_threshold(yt, p, t, sw=None):
    yp = (p >= t).astype(int)
    s = np.ones(len(yt)) if sw is None else sw
    avg = lambda a: np.average(a, weights=s)
    tn, fp, fn, tp = m.confusion_matrix(yt, yp, sample_weight=s, labels=[0, 1]).ravel()
    kw = dict(sample_weight=s, zero_division=0)
    return dict(
        threshold=t,
        prevalence=avg(yt),
        accuracy=m.accuracy_score(yt, yp, sample_weight=s),
        recall=m.recall_score(yt, yp, **kw),
        precision=m.precision_score(yt, yp, **kw),
        specificity=tn / (tn + fp),
        f1=m.f1_score(yt, yp, **kw),
        f2=m.fbeta_score(yt, yp, beta=2, **kw),
        pr_auc=pr_auc(yt, p, s),
        roc_auc=m.roc_auc_score(yt, p, sample_weight=s),
        flagged_per1000=1000 * avg(yp),
        detected_per1000=1000 * avg(yp * yt),
        false_alarm_per1000=1000 * avg(yp * (1 - yt)),
        missed_per1000=1000 * avg((1 - yp) * yt),
    )


def make_model(**params):
    return xgb.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1, **params)


def run_xgboost_calibration(df):
    data = df.copy()
    data["Y"] = parse_numeric(data["Y"])
    data = data[data["Y"].notna()].reset_index(drop=True)
    y = data["Y"].astype(int)
    X = pd.DataFrame({f"X{i}": parse_numeric(data[f"X{i}"]) for i in range(1, 23)})

    use_weights = "w_final" in data.columns
    w = parse_numeric(data["w_final"]).to_numpy() if use_weights else np.ones(len(data))
    assert np.isfinite(w).all() and (w > 0).all()

    x12 = X.pop("X12")
    for k in (1, 2, 3):
        X[f"X12_{k}"] = (x12 == k).astype(int)
    X["X12_missing"] = x12.isna().astype(int)
    for c in ["X2", "X3", "X4", "X5", "X6", "X7", "X22"]:
        X[c + "_missing"] = X[c].isna().astype(int)

    num_cols = ["X1", "X2", "X3", "X8", "X10", "X15", "X5", "X7", "X22"]
    cat_cols = [c for c in X.columns if c not in num_cols]
    cat_idx = [X.columns.get_loc(c) for c in cat_cols]

    def preprocess(fit_df, *others):
        imp = IterativeImputer(max_iter=10, random_state=SEED).fit(fit_df)

        def impute_one(d):
            d = pd.DataFrame(imp.transform(d), columns=d.columns)
            d[cat_cols] = d[cat_cols].round().clip(0, 1).astype(int)
            d[["X5", "X7", "X22"]] = d[["X5", "X7", "X22"]].round().clip(0, 2)
            for c in ["X1", "X2", "X3", "X8", "X10", "X15"]:
                d[c] = np.log1p(d[c].clip(lower=0))
            return d

        transformed = [impute_one(d) for d in (fit_df,) + others]
        scaler = StandardScaler().fit(transformed[0][num_cols])
        for d in transformed:
            d[num_cols] = scaler.transform(d[num_cols])
        return transformed

    def resample_fold(Xa, ya, wa):
        ya = np.asarray(ya)
        Xs, ys = GeometricSMOTE(
            categorical_features=cat_idx,
            sampling_strategy=0.5,
            random_state=SEED,
        ).fit_resample(Xa, ya)
        ys = np.asarray(ys)
        n = len(ya)
        assert np.allclose(np.asarray(Xs, float)[:n], np.asarray(Xa, float))
        ws = np.r_[wa, np.full(len(ys) - n, wa[ya == 1].mean())]
        tl = TomekLinks()
        Xr, yr = tl.fit_resample(Xs, ys)
        yr = np.asarray(yr)
        cnt = dict(
            before_0=int((ya == 0).sum()),
            before_1=int((ya == 1).sum()),
            smote_0=int((ys == 0).sum()),
            smote_1=int((ys == 1).sum()),
            final_0=int((yr == 0).sum()),
            final_1=int((yr == 1).sum()),
        )
        cnt["imbalance_before"] = cnt["before_0"] / cnt["before_1"]
        cnt["imbalance_after"] = cnt["final_0"] / cnt["final_1"]
        return Xr, yr, ws[tl.sample_indices_], cnt

    results, cal_rows, params_rows, oof_rows, table8_rows = [], [], [], [], []
    shap_all, xt_all, shap_fold = [], [], []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        itr, iva = train_test_split(tr, test_size=0.2, stratify=y.iloc[tr], random_state=SEED)
        Xi, Xv, Xt = preprocess(X.iloc[itr], X.iloc[iva], X.iloc[te])
        yi, yv, yt = y.iloc[itr].to_numpy(), y.iloc[iva].to_numpy(), y.iloc[te].to_numpy()

        scale = w[itr].mean()
        wi, wv, wt = w[itr] / scale, w[iva] / scale, w[te] / scale
        Xr, yr, wr, cnt = resample_fold(Xi, yi, wi)
        table8_rows.append({"fold": fold, **cnt})

        def objective(trial):
            f = trial.suggest_float
            par = dict(
                n_estimators=trial.suggest_int("n_estimators", 150, 500, step=50),
                max_depth=trial.suggest_int("max_depth", 3, 7),
                learning_rate=f("learning_rate", 0.01, 0.12, log=True),
                subsample=f("subsample", 0.65, 0.95),
                colsample_bytree=f("colsample_bytree", 0.60, 0.90),
                colsample_bylevel=f("colsample_bylevel", 0.60, 0.90),
                min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
                gamma=f("gamma", 0.01, 3.0),
                reg_alpha=f("reg_alpha", 0.01, 5.0, log=True),
                reg_lambda=f("reg_lambda", 0.1, 10.0, log=True),
            )
            md = make_model(**par).fit(Xr, yr, sample_weight=wr)
            return pr_auc(yv, md.predict_proba(Xv)[:, 1], wv)

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=TRIALS)
        params_rows.append({"fold": fold, "inner_pr_auc": study.best_value, **study.best_params})

        final = make_model(**study.best_params).fit(Xr, yr, sample_weight=wr)
        pv, pt = final.predict_proba(Xv)[:, 1], final.predict_proba(Xt)[:, 1]

        cal = LogisticRegression(C=1e6).fit(logit(pv), yv, sample_weight=wv)
        cv, ct = cal.predict_proba(logit(pv))[:, 1], cal.predict_proba(logit(pt))[:, 1]
        t_scr = max(
            GRID,
            key=lambda t: m.fbeta_score(yv, cv >= t, beta=2, sample_weight=wv, zero_division=0),
        )

        base_prob = make_model().fit(Xi, yi, sample_weight=wi).predict_proba(Xt)[:, 1]
        default_res_prob = make_model().fit(Xr, yr, sample_weight=wr).predict_proba(Xt)[:, 1]

        eval_sets = [("unweighted", None)] + ([("weighted", wt)] if use_weights else [])
        for eval_name, sw in eval_sets:
            s = np.ones(len(yt)) if sw is None else sw
            for model_name, p, thr_val in (
                ("baseline", base_prob, 0.5),
                ("default_resampled", default_res_prob, 0.5),
                ("tuned_uncalibrated", pt, 0.5),
                ("calibrated_0.5", ct, 0.5),
                ("calibrated_screening", ct, t_scr),
            ):
                results.append(
                    dict(
                        fold=fold,
                        evaluation=eval_name,
                        model=model_name,
                        brier=m.brier_score_loss(yt, p, sample_weight=s),
                        **metrics_at_threshold(yt, p, thr_val, sw),
                    )
                )
            for model_name, p in (("uncalibrated", pt), ("calibrated", ct)):
                cal_rows.append(
                    dict(fold=fold, evaluation=eval_name, model=model_name, **calibration_metrics(yt, p, s))
                )

        oof_rows.append(pd.DataFrame(dict(y=yt, raw=pt, cal=ct, w=wt, thr=t_scr)))
        sv = shap.TreeExplainer(final).shap_values(Xt)
        shap_all.append(sv)
        xt_all.append(Xt)
        shap_fold.append(pd.Series(np.abs(sv).mean(0), index=Xt.columns, name=f"fold{fold}"))

    H = pd.DataFrame(results)
    K = pd.DataFrame(cal_rows)
    P = pd.DataFrame(params_rows)
    T8 = pd.DataFrame(table8_rows)

    RH = H.drop(columns="fold").groupby(["evaluation", "model"]).mean()
    RK = K.drop(columns="fold").groupby(["evaluation", "model"]).mean()
    thr = H[(H.model == "calibrated_screening") & (H.evaluation == "unweighted")].set_index("fold").threshold

    kol17 = [
        "threshold", "recall", "precision", "specificity", "f2",
        "flagged_per1000", "detected_per1000", "false_alarm_per1000", "missed_per1000",
    ]
    T17 = RH.loc["unweighted"].loc[["calibrated_0.5", "calibrated_screening"], kol17]
    T17.columns = [
        "Threshold (mean)", "Recall", "Precision", "Specificity", "F2",
        "Flagged per 1,000", "Stunted detected per 1,000",
        "False alarms per 1,000", "Stunted missed per 1,000",
    ]

    with pd.ExcelWriter("results_xgb_calibrated.xlsx") as xl:
        RK.to_excel(xl, sheet_name="Table16")
        RH.to_excel(xl, sheet_name="Table7_17_18")
        T17.to_excel(xl, sheet_name="Table17")
        T8.to_excel(xl, sheet_name="Table8", index=False)
        H.to_excel(xl, sheet_name="per_fold", index=False)
        P.to_excel(xl, sheet_name="Table9", index=False)

    O = pd.concat(oof_rows)
    plt.figure(figsize=(6, 5))
    for col, label in (("raw", "Uncalibrated"), ("cal", "Calibrated")):
        b = pd.qcut(O[col], 10, labels=False, duplicates="drop")
        g = O.groupby(b)
        plt.plot(g[col].mean(), g["y"].mean(), "o-", label=label)
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Predicted risk")
    plt.ylabel("Observed proportion")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figure2_calibration_xgb.png", dpi=300)
    plt.close()

    pre, rec, _ = m.precision_recall_curve(O.y, O.cal)
    plt.figure(figsize=(6, 5))
    plt.plot(rec, pre)
    plt.axhline(O.y.mean(), ls="--", c="grey", label="No skill")
    for label, yp in (("Threshold 0.5", O.cal >= 0.5), (f"Screening {thr.mean():.2f}", O.cal >= O.thr)):
        plt.scatter(
            m.recall_score(O.y, yp),
            m.precision_score(O.y, yp, zero_division=0),
            label=label,
            zorder=3,
        )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figure3_pr_curve_xgb.png", dpi=300)
    plt.close()

    name_fn = lambda cols: [LABEL.get(c, c) for c in cols]
    SF = pd.concat(shap_fold, axis=1)
    SF["mean"] = SF.mean(axis=1)
    SF["rank"] = SF["mean"].rank(ascending=False).astype(int)
    SF = SF.sort_values("mean", ascending=False)
    SF.index = name_fn(SF.index)
    SF.to_excel("shap_importance_5fold_xgb.xlsx")

    XP = pd.concat(xt_all)
    XP.columns = name_fn(XP.columns)
    shap.summary_plot(np.vstack(shap_all), XP, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig("figure4_shap_xgb.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data.xlsx"
    df_in = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
    run_xgboost_calibration(df_in)
