# Tomek links undersampling

from imblearn.under_sampling import TomekLinks
from sklearn.model_selection import StratifiedKFold

from gsmotenc import gsmotenc
from xgboost_base import N_SPLITS, SEED, load_data, preprocess, save


def tomek_links(X, y, w):
    """Remove the majority-class member of each Tomek link."""
    sampler = TomekLinks()
    X_r, y_r = sampler.fit_resample(X, y)
    return X_r, y_r, w[sampler.sample_indices_]


if __name__ == "__main__":
    X, y, w = load_data(sys.argv[1] if len(sys.argv) > 1 else "data.xlsx")
    rows = []
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        X_train, _ = preprocess(X.iloc[tr], X.iloc[te])
        X_s, y_s, w_s = gsmotenc(X_train, y[tr], w[tr])
        _, y_r, _ = tomek_links(X_s, y_s, w_s)
        n0, n1 = int((y_r == 0).sum()), int((y_r == 1).sum())
        rows.append({"fold": fold, "train_before": len(tr),
                     "synthetic": len(y_s) - len(tr),
                     "tomek_removed": len(y_s) - len(y_r),
                     "train_after": len(y_r), "non_stunted_after": n0,
                     "stunted_after": n1, "IR_after": n0 / n1})
    save("tomek_results.xlsx", {"Table8_resampling": rows})
