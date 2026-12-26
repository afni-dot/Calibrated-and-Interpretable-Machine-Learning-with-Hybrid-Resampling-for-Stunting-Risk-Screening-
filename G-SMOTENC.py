G-SMOTENC oversampling (training folds only)
import sys

import mlresearch.synthetic_data._gsmote as gs
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from xgboost_base import (CONTINUOUS, N_SPLITS, ORDINAL, SEED, load_data,
                          preprocess, save)


class WeightedGSMOTENC(gs.GeometricSMOTE):
    def _make_geometric_samples(self, X, y, pos_class_label, n_samples,
                                sample_weight=None):
        lookup = {}
        for i in np.flatnonzero(y == pos_class_label):
            lookup.setdefault(np.asarray(X[i], float).tobytes(), i)
        centers, original = [], gs._make_geometric_sample

        def record(center, *args):
            centers.append(lookup[np.asarray(center, float).tobytes()])
            return original(center, *args)

        gs._make_geometric_sample = record
        try:
            out = super()._make_geometric_samples(X, y, pos_class_label, n_samples)
        finally:
            gs._make_geometric_sample = original
        self.center_indices_ = np.array(centers)
        return out


def gsmotenc(X, y, w):
    """Return oversampled X, y and weights."""
    cat_idx = [i for i, c in enumerate(X.columns)
               if c not in CONTINUOUS + ORDINAL]
    sampler = WeightedGSMOTENC(
        categorical_features=cat_idx, sampling_strategy=0.5, random_state=SEED,
        k_neighbors=5, truncation_factor=1.0, deformation_factor=0.0,
        selection_strategy="combined")
    X_s, y_s = sampler.fit_resample(X.to_numpy(float), y)
    w_s = np.concatenate([w, w[sampler.center_indices_]])
    return pd.DataFrame(X_s, columns=X.columns), y_s, w_s


if __name__ == "__main__":
    X, y, w = load_data(sys.argv[1] if len(sys.argv) > 1 else "data.xlsx")
    rows = []
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        X_train, _ = preprocess(X.iloc[tr], X.iloc[te])
        _, y_s, _ = gsmotenc(X_train, y[tr], w[tr])
        rows.append({"fold": fold,
                     "non_stunted_before": int((y[tr] == 0).sum()),
                     "stunted_before": int((y[tr] == 1).sum()),
                     "synthetic": len(y_s) - len(tr),
                     "stunted_after": int((y_s == 1).sum())})
    save("gsmotenc_results.xlsx", {"GSMOTENC": rows})
