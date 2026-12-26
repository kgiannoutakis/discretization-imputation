"""Dataset descriptors computed from observed entries."""
import numpy as np


def describe(X, mask, anchor):
    n, p = X.shape
    O = ~mask
    arr = []
    for j in range(p):
        if j == anchor:
            continue
        v = X[O[:, j], j]
        u, c = np.unique(v, return_counts=True)
        sd = v.std()
        z = (v - v.mean()) / sd if sd > 0 else np.zeros(len(v))
        arr.append([len(u) / len(v), c.max() / len(v), abs(np.mean(z ** 3)), np.ptp(z)])
    # Pearson pairwise complete: center first for numerical stability; use only observed cells.
    W = O.astype(float)
    V = np.where(O, X, 0)
    mu = V.sum(0) / W.sum(0)
    Z = np.where(O, X - mu, 0)
    S = W.T @ W
    T = Z.T @ W
    U = (Z * Z).T @ W
    cross = Z.T @ Z
    N = np.maximum(S, 1)
    var = np.maximum(U - T * T / N, 0)
    den = np.sqrt(var * var.T)
    valid = (S >= 10) & (den > 0) & np.triu(np.ones((p, p), dtype=bool), 1)
    r = (cross - T * T.T / N)[valid] / den[valid]
    corr = np.mean(np.abs(np.clip(r, -1, 1))) if len(r) else np.nan
    a = np.median(arr, axis=0)
    return dict(
        rows=n,
        features=p,
        log_rows=np.log10(n),
        log_features=np.log10(p),
        unique_fraction=a[0],
        mode_share=a[1],
        abs_skew=a[2],
        range_sd=a[3],
        abs_corr=corr,
        valid_corr_pairs=int(valid.sum()),
        observed_missing_rate=mask.mean()
    )

