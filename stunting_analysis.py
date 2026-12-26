# Jalankan SETELAH df dimuat (kolom: Y, X1..X22, dan w_final bila ada)
import numpy as np, pandas as pd, optuna, shap, xgboost as xgb, matplotlib.pyplot as plt
from imblearn.under_sampling import TomekLinks
from mlresearch.synthetic_data import GeometricSMOTE   # sengaja tanpa fallback ke SMOTENC
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as m
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED, TRIALS = 42, 50

def angka(s):  # menangani koma desimal
    return pd.to_numeric(s.astype(str).str.strip().str.replace(',', '.'), errors='coerce')

data = df.copy()
data['Y'] = angka(data['Y'])
data = data[data['Y'].notna()].reset_index(drop=True)
y = data['Y'].astype(int)
X = pd.DataFrame({f'X{i}': angka(data[f'X{i}']) for i in range(1, 23)})
PAKAI_BOBOT = 'w_final' in data.columns
w = angka(data['w_final']).to_numpy() if PAKAI_BOBOT else np.ones(len(data))
assert np.isfinite(w).all() and (w > 0).all(), 'Ada bobot kosong/tidak valid'
print('n =', len(y), '| stunting =', y.mean().round(4), '| pakai bobot:', PAKAI_BOBOT)

# X12 nominal -> one-hot
x12 = X.pop('X12')
for k in (1, 2, 3):
    X[f'X12_{k}'] = (x12 == k).astype(int)
X['X12_missing'] = x12.isna().astype(int)
for c in ['X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X22']:
    X[c + '_missing'] = X[c].isna().astype(int)
NUM = ['X1', 'X2', 'X3', 'X8', 'X10', 'X15', 'X5', 'X7', 'X22']
CAT = [c for c in X.columns if c not in NUM]
CAT_IDX = [X.columns.get_loc(c) for c in CAT]

def preprocess(fit, *lain):
    imp = IterativeImputer(max_iter=10, random_state=SEED).fit(fit)
    def isi(d):
        d = pd.DataFrame(imp.transform(d), columns=d.columns)
        d[CAT] = d[CAT].round().clip(0, 1).astype(int)
        d[['X5', 'X7', 'X22']] = d[['X5', 'X7', 'X22']].round().clip(0, 2)
        for c in ['X1', 'X2', 'X3', 'X8', 'X10', 'X15']:
            d[c] = np.log1p(d[c].clip(lower=0))
        return d
    hasil = [isi(d) for d in (fit,) + lain]
    sc = StandardScaler().fit(hasil[0][NUM])
    for d in hasil:
        d[NUM] = sc.transform(d[NUM])
    return hasil

def resample(Xa, ya, wa):
    Xs, ys = GeometricSMOTE(categorical_features=CAT_IDX, sampling_strategy=0.5,
                            random_state=SEED).fit_resample(Xa, ya)
    n = len(ya)  # pastikan data asli berada di urutan awal
    assert np.allclose(np.asarray(Xs, float)[:n], np.asarray(Xa, float))
    ws = np.r_[wa, np.full(len(ys) - n, wa[np.asarray(ya) == 1].mean())]
    tl = TomekLinks()
    Xr, yr = tl.fit_resample(Xs, ys)
    return Xr, yr, ws[tl.sample_indices_]

def pr_auc(yt, p, sw=None):
    pre, rec, _ = m.precision_recall_curve(yt, p, sample_weight=sw)
    return m.auc(rec, pre)

def nilai(yt, p, t, sw=None):
    yp = (p >= t).astype(int)
    s = np.ones(len(yt)) if sw is None else sw
    rata = lambda a: np.average(a, weights=s)
    tn, fp, fn, tp = m.confusion_matrix(yt, yp, sample_weight=s, labels=[0, 1]).ravel()
    kw = dict(sample_weight=s, zero_division=0)
    return dict(threshold=t, prevalence=rata(yt), accuracy=m.accuracy_score(yt, yp, sample_weight=s),
        recall=m.recall_score(yt, yp, **kw), precision=m.precision_score(yt, yp, **kw),
        specificity=tn / (tn + fp), f1=m.f1_score(yt, yp, **kw),
        f2=m.fbeta_score(yt, yp, beta=2, **kw), pr_auc=pr_auc(yt, p, s),
        roc_auc=m.roc_auc_score(yt, p, sample_weight=s),
        flagged_per1000=1000 * rata(yp), detected_per1000=1000 * rata(yp * yt),
        false_alarm_per1000=1000 * rata(yp * (1 - yt)), missed_per1000=1000 * rata((1 - yp) * yt))

logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)

def kalib(yt, p, sw):
    slope = LogisticRegression(C=1e6).fit(logit(p), yt, sample_weight=sw).coef_[0, 0]
    rp, obs = np.average(p, weights=sw), np.average(yt, weights=sw)
    return dict(mean_pred=rp, observed=obs, brier=m.brier_score_loss(yt, p, sample_weight=sw),
                in_the_large=rp - obs, slope=slope, pr_auc=pr_auc(yt, p, sw),
                roc_auc=m.roc_auc_score(yt, p, sample_weight=sw))

def model(**par):
    return xgb.XGBClassifier(eval_metric='logloss', random_state=SEED, n_jobs=-1, **par)

hasil, tabel_kal, params, oof = [], [], [], []
shap_all, xt_all, shap_fold = [], [], []
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
for fold, (tr, te) in enumerate(skf.split(X, y), 1):
    print('Fold', fold)
    itr, iva = train_test_split(tr, test_size=0.2, stratify=y.iloc[tr], random_state=SEED)
    Xi, Xv, Xt = preprocess(X.iloc[itr], X.iloc[iva], X.iloc[te])
    yi, yv, yt = y.iloc[itr].to_numpy(), y.iloc[iva].to_numpy(), y.iloc[te].to_numpy()
    skala = w[itr].mean()
    wi, wv, wt = w[itr] / skala, w[iva] / skala, w[te] / skala
    Xr, yr, wr = resample(Xi, yi, wi)

    def tujuan(tr_):
        f = tr_.suggest_float
        par = dict(n_estimators=tr_.suggest_int('n_estimators', 150, 500, step=50),
            max_depth=tr_.suggest_int('max_depth', 3, 7),
            learning_rate=f('learning_rate', 0.01, 0.12, log=True),
            subsample=f('subsample', 0.65, 0.95),
            colsample_bytree=f('colsample_bytree', 0.60, 0.90),
            colsample_bylevel=f('colsample_bylevel', 0.60, 0.90),
            min_child_weight=tr_.suggest_int('min_child_weight', 1, 10),
            gamma=f('gamma', 0.01, 3.0), reg_alpha=f('reg_alpha', 0.01, 5.0, log=True),
            reg_lambda=f('reg_lambda', 0.1, 10.0, log=True))
        md = model(**par).fit(Xr, yr, sample_weight=wr)
        return pr_auc(yv, md.predict_proba(Xv)[:, 1], wv)

    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(tujuan, n_trials=TRIALS)
    params.append({'fold': fold, 'inner_pr_auc': st.best_value, **st.best_params})

    final = model(**st.best_params).fit(Xr, yr, sample_weight=wr)
    pv, pt = final.predict_proba(Xv)[:, 1], final.predict_proba(Xt)[:, 1]
    cal = LogisticRegression(C=1e6).fit(logit(pv), yv, sample_weight=wv)   # Platt
    cv, ct = cal.predict_proba(logit(pv))[:, 1], cal.predict_proba(logit(pt))[:, 1]
    grid = np.arange(0.05, 0.951, 0.01)
    t_skr = max(grid, key=lambda t: m.fbeta_score(yv, cv >= t, beta=2, sample_weight=wv, zero_division=0))

    base = model().fit(Xi, yi, sample_weight=wi).predict_proba(Xt)[:, 1]   # tanpa resampling
    default = model().fit(Xr, yr, sample_weight=wr).predict_proba(Xt)[:, 1]  # resampling, tanpa tuning

    for bobot, sw in (('unweighted', None), ('weighted', wt)):
        for nama, p, t in (('baseline', base, 0.5), ('default_resampled', default, 0.5),
                           ('tuned_uncalibrated', pt, 0.5), ('calibrated_0.5', ct, 0.5),
                           ('calibrated_screening', ct, t_skr)):
            s = np.ones(len(yt)) if sw is None else sw
            hasil.append(dict(fold=fold, evaluasi=bobot, model=nama,
                              brier=m.brier_score_loss(yt, p, sample_weight=s), **nilai(yt, p, t, sw)))
        s = np.ones(len(yt)) if sw is None else sw
        for nama, p in (('uncalibrated', pt), ('calibrated', ct)):
            tabel_kal.append(dict(fold=fold, evaluasi=bobot, model=nama, **kalib(yt, p, s)))
    oof.append(pd.DataFrame(dict(y=yt, raw=pt, cal=ct, w=wt, t=t_skr)))
    sv = shap.TreeExplainer(final).shap_values(Xt)   # data uji asli, tanpa sintetis
    shap_all.append(sv); xt_all.append(Xt)
    shap_fold.append(pd.Series(np.abs(sv).mean(0), index=Xt.columns, name=f'fold{fold}'))

H, K, P = pd.DataFrame(hasil), pd.DataFrame(tabel_kal), pd.DataFrame(params)
RH = H.drop(columns='fold').groupby(['evaluasi', 'model']).mean()
RK = K.drop(columns='fold').groupby(['evaluasi', 'model']).mean()
t = H[(H.model == 'calibrated_screening') & (H.evaluasi == 'unweighted')].threshold
print(RK.T.round(4)); print(RH.T.round(4))
print(f'Threshold skrining: rata-rata {t.mean():.2f} (rentang {t.min():.2f}-{t.max():.2f})')
with pd.ExcelWriter('hasil_xgb.xlsx') as xl:
    RK.to_excel(xl, sheet_name='Table16'); RH.to_excel(xl, sheet_name='Table7_17_18')
    H.to_excel(xl, sheet_name='per_fold', index=False); P.to_excel(xl, sheet_name='Table9', index=False)

# Figure 2 dan 3
O = pd.concat(oof)
plt.figure(figsize=(6, 5))
for kol, label in (('raw', 'Uncalibrated'), ('cal', 'Calibrated')):
    b = pd.qcut(O[kol], 10, labels=False, duplicates='drop')
    g = O.groupby(b)
    plt.plot(g[kol].mean(), g['y'].mean(), 'o-', label=label)
plt.plot([0, 1], [0, 1], 'k--'); plt.xlabel('Predicted risk'); plt.ylabel('Observed proportion')
plt.legend(); plt.tight_layout(); plt.savefig('figure2_calibration.png', dpi=300); plt.close()

pre, rec, _ = m.precision_recall_curve(O.y, O.cal)
plt.figure(figsize=(6, 5)); plt.plot(rec, pre)
plt.axhline(O.y.mean(), ls='--', c='grey', label='No skill')
for label, yp in (('Threshold 0.50', O.cal >= 0.5), ('Screening 0.10', O.cal >= O.t)):
    plt.scatter(m.recall_score(O.y, yp), m.precision_score(O.y, yp, zero_division=0), label=label, zorder=3)
plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend()
plt.tight_layout(); plt.savefig('figure3_pr_curve.png', dpi=300); plt.close()

# Figure 4 dan Table SHAP: dirata-ratakan dari kelima fold
LABEL = {
 'X1': 'Child age', 'X2': 'Birth weight', 'X3': 'Birth length',
 'X4': 'Exclusive breastfeeding (0-5 months)', 'X5': 'Maternal secondhand smoke exposure',
 'X6': 'Complementary feeding', 'X7': 'Maternal education',
 'X8': 'Maternal supplementary food (PMT) intake', 'X9': 'Basic immunization',
 'X10': 'Maternal iron tablet (TTD) intake', 'X11': 'Residence (urban)',
 'X12_1': 'Follow-up immunization: yes', 'X12_2': 'Follow-up immunization: no',
 'X12_3': 'Follow-up immunization: not yet due', 'X12_missing': 'Follow-up immunization: missing',
 'X13': 'Maternal employment', 'X14': 'Child sex (female)',
 'X15': 'Child supplementary food (PMT) intake', 'X16': 'Inadequate weight gain',
 'X17': 'Maternal obesity', 'X18': 'Maternal anemia', 'X19': 'Maternal hypertension',
 'X20': 'Maternal heart disease', 'X21': 'Maternal chronic energy deficiency (CED)',
 'X22': 'Gestational age at birth'}
for k in ['X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X22']:
    LABEL[k + '_missing'] = LABEL[k] + ': missing'
nama = lambda cols: [LABEL.get(c, c) for c in cols]

SF = pd.concat(shap_fold, axis=1)
SF['mean'] = SF.mean(axis=1); SF['rank'] = SF['mean'].rank(ascending=False).astype(int)
SF = SF.sort_values('mean', ascending=False)
SF.index = nama(SF.index)
SF.to_excel('shap_importance_5fold.xlsx'); print(SF.head(20).round(4))
print('Rank 1-10 per fold:'); print(SF.drop(columns=['mean', 'rank']).rank(ascending=False).loc[SF.index[:10]])
XP = pd.concat(xt_all); XP.columns = nama(XP.columns)
shap.summary_plot(np.vstack(shap_all), XP, max_display=20, show=False)
plt.tight_layout(); plt.savefig('figure4_shap.png', dpi=300, bbox_inches='tight'); plt.close()
