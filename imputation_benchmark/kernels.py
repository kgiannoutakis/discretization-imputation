"""Numerical routines for imputation, discretization, reconstruction and timing."""
from __future__ import annotations

import hashlib
import itertools
import math
import time
import warnings
import gc
import platform
import logging
import re
import os
from collections import Counter
from pathlib import Path
from importlib import metadata, import_module

import numpy as np
import pandas as pd
import scipy
import sklearn
import psutil
from sklearn.datasets import fetch_openml
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import BayesianRidge, ElasticNet
from sklearn.preprocessing import StandardScaler, KBinsDiscretizer
from threadpoolctl import threadpool_info

METHODS = (
    'mean',
    'median',
    'knn_uniform',
    'knn_distance',
    'iterative_bayes',
    'iterative_elasticnet',
    'softimpute',
    'miceforest_lgbm'
)
MECHANISMS = ('MCAR', 'MAR', 'MNAR')
STRATEGIES = ('uniform', 'quantile', 'osq')
KS = (10, 50)
KVALUES = (5, 10)
VARIANTS = [('continuous', 'none', 0)] + list(itertools.product(('ordinal_pre', 'post'), STRATEGIES, KS))
KEY = ['dataset_id', 'mechanism', 'rate', 'seed', 'method', 'strategy', 'n_bins', 'stage']
TIMES = [
    'bin_fit_seconds',
    'encoding_seconds',
    'representative_fit_seconds',
    'scaling_seconds',
    'imputer_fit_seconds',
    'inverse_scaling_seconds',
    'label_transform_seconds',
    'decode_missing_seconds'
]
ORDER_SEED = 20261130
SEED = 42


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def version_info():
    pkgs = {}
    for pkg in (
        'numpy',
        'pandas',
        'scipy',
        'scikit-learn',
        'psutil',
        'openml',
        'liac-arff',
        'pyampute',
        'fancyimpute',
        'miceforest',
        'lightgbm'
    ):
        try:
            pkgs[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkgs[pkg] = None
    return {'python': platform.python_version(), 'packages': pkgs}


def check_dependencies(methods):
    modules = ['pyampute.ampute']
    if 'softimpute' in methods:
        modules.append('fancyimpute')
    if 'miceforest_lgbm' in methods:
        modules.append('miceforest')
    failed = []
    for name in modules:
        try:
            import_module(name)
        except Exception as exc:
            failed.append(f'{name}: {type(exc).__name__}: {exc}')
    if failed:
        raise RuntimeError('Required library imports failed. Use Python 3.12 venv and install requirements.\n' + '\n'.join(failed))


def assert_single_thread():
    """Runtime enforcement catches already-loaded native libraries, too."""
    for item in threadpool_info():
        if item.get('num_threads', 1) != 1:
            raise RuntimeError(f"Native library not restricted to one thread: {item}")


def get_data(dataset_id):
    if dataset_id == 0:
        return synthetic()
    bunch = fetch_openml(data_id=dataset_id, as_frame=True, parser='liac-arff', cache=True)
    return (str(bunch.details.get('name', f'openml_{dataset_id}')), bunch.data.copy())


def prepare(frame, did, cfg):
    # Select rows and eligible continuous predictors.
    n_source = len(frame)
    if n_source < cfg['min_rows']:
        raise ValueError('Too few source rows')
    pos = np.arange(n_source)
    if cfg['max_rows'] and n_source > cfg['max_rows']:
        pos = np.sort(np.random.default_rng(900000 + did).choice(pos, size=cfg['max_rows'], replace=False))
    d = frame.iloc[pos].copy()
    numeric = d.select_dtypes(include=np.number).copy()
    rejected = []
    for col in list(numeric.columns):
        s = numeric[col].replace([np.inf, -np.inf], np.nan)
        # Exclude IDs, sparse columns and low-cardinality predictors.
        name = str(col).lower().replace('-', '_').replace(' ', '_')
        if re.search(r'(^id$|_id$|^id_|^passengerid$|^record_id$)', name) or \
             s.notna().mean() < cfg['min_observed'] or s.nunique(dropna=True) < cfg['min_unique']:
            rejected.append(str(col))
            numeric = numeric.drop(columns=[col])
        else:
            numeric[col] = s.astype(float)
    if cfg['max_features'] and numeric.shape[1] > cfg['max_features']:
        # Retain the first eligible columns in their existing order.
        rejected.extend(str(x) for x in numeric.columns[cfg['max_features']:])
        numeric = numeric.iloc[:, :cfg['max_features']]
    if numeric.shape[1] < cfg['min_features']:
        raise ValueError('Too few eligible numeric predictors')
    if numeric.shape[0] < cfg['min_rows']:
        raise ValueError('Too few selected rows')
    # If necessary, drop the columns with the most missing values to obtain
    # enough complete rows for the reference matrix.
    pre_complete_rows = len(numeric)
    while numeric.dropna().shape[0] < cfg['min_rows'] and numeric.shape[1] > cfg['min_features']:
        to_drop = sorted(numeric.columns, key=lambda c: (-int(numeric[c].isna().sum()), str(c)))[0]
        rejected.append(str(to_drop))
        numeric = numeric.drop(columns=[to_drop])
    complete = numeric.notna().all(axis=1).to_numpy()
    numeric = numeric.iloc[np.flatnonzero(complete)].copy()
    pos = pos[complete]
    if len(numeric) < cfg['min_rows']:
        raise ValueError('Too few complete-case rows for unbiased artificial ground truth')
    # Select the anchor using observed cardinality.
    distinct = np.asarray([numeric[col].nunique(dropna=True) for col in numeric.columns])
    anchor = int(np.argmax(distinct))
    if distinct[anchor] < 20:
        raise ValueError('No continuously varying MAR anchor (requires >=20 unique values)')
    X = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(X[~np.isnan(X)]).all():
        raise ValueError('Nonfinite values')
    if any(np.isfinite(X[:, j]).sum() < 12 for j in range(X.shape[1])):
        raise ValueError('A predictor has fewer than 12 observed values')
    # Need sufficient variable spread for standardization after masking.
    scale_check = np.std(X, axis=0, ddof=0)
    if not np.isfinite(scale_check).all() or np.any(scale_check < 1e-10):
        raise ValueError('A numeric predictor has invalid, overflowing, or nearly zero reference SD')
    # pyampute falls back to MCAR if its weighted sum score has <=5 distinct
    # values. Exclude such features from this explicitly MAR/MNAR benchmark.
    if any(len(np.unique(X[:, j])) < 6 for j in range(X.shape[1])):
        raise ValueError('Feature has <=5 unique complete-case values; MNAR would silently become MCAR')
    fingerprint = sha_bytes(np.ascontiguousarray(X).tobytes())
    return X, dict(dataset_id=int(did), rows=int(len(X)), features=int(X.shape[1]),
        source_rows=int(n_source), source_features=int(frame.shape[1]),
        anchor_index=anchor, anchor_name=str(numeric.columns[anchor]),
        anchor_unique_values=int(distinct[anchor]), anchor_selection='most distinct observed values, first-column tie break',
        columns=list(map(str, numeric.columns)), row_indices=pos.tolist(),
        rejected_columns=rejected, natural_missing_cells=int(np.isnan(X).sum()),
        natural_missing_rate=float(np.isnan(X).mean()), sha256=fingerprint)


def _mask_once(X, anchor, did, mechanism, rate, seed, attempt=0, prop=None):
    """Generate ONE candidate mask using third-party pyampute.

    The first candidate always uses the requested propensity. Retries are only
    for masks whose realized missing-cell rate lies outside tolerance.
    """
    from pyampute.ampute import MultivariateAmputation
    if prop is None:
        prop = rate
    mask = np.zeros_like(X, dtype=bool)
    for j in range(X.shape[1]):
        if j == anchor:
            continue
        pattern = dict(incomplete_vars=[j], mechanism=mechanism,
                       score_to_probability_func='sigmoid-right')
        if mechanism == 'MAR':
            pattern['weights'] = {anchor: 1.0}
        parts = [did, seed, int(round(rate * 1e6)), MECHANISMS.index(mechanism) + 17, j]
        if attempt:
            parts.append(attempt)
        generation_seed = int(np.random.SeedSequence(parts).generate_state(1)[0])
        amputer = MultivariateAmputation(prop=float(prop), patterns=[pattern],
                                        seed=generation_seed, std=True, verbose=False)
        X_miss = np.asarray(amputer.fit_transform(X.copy()), dtype=float)
        if X_miss.shape != X.shape:
            raise ValueError('pyampute output dimension mismatch')
        result_mask = np.isnan(X_miss)
        if np.any(result_mask[:, np.arange(X.shape[1]) != j]):
            raise ValueError(f'pyampute unexpectedly masked additional columns (target {j})')
        mask[:, j] = result_mask[:, j]
    if not mask.any() or mask[:, anchor].any():
        raise ValueError('pyampute produced an invalid or empty mask')
    return mask


def sample_mask(X, anchor, did, mechanism, rate, seed, return_info=False):
    """Deterministically retry rare out-of-tolerance pyampute draws.

    No hand-written missingness mechanism: each candidate is entirely produced
    by pyampute. If the first candidate satisfies tolerance it is preserved without retries.
    Retry acceptance is based solely on missing-cell counts, never scores.
    """
    if np.isnan(X).any():
        raise ValueError('pyampute needs complete-case reference data')
    if X.ndim != 2 or X.shape[1] < 3 or not (0 <= anchor < X.shape[1]):
        raise ValueError('Invalid reference dimensions or anchor')
    if mechanism not in MECHANISMS or not 0 < rate <= 0.7:
        raise ValueError('Invalid missingness mechanism/rate')
    n_eligible = X.shape[0] * (X.shape[1] - 1)
    tolerance = .02 + 6 * np.sqrt(max(rate * (1 - rate), .0001) / n_eligible)
    # For the first 16 draws, use the requested propensity. Later draws
    # correct for a systematic mask-count bias using the first draw.
    first_observed = None
    best = None
    max_attempts = 64
    for attempt in range(max_attempts):
        prop = rate
        if attempt >= 16 and first_observed is not None and first_observed > 0:
            prop = float(np.clip(rate * rate / first_observed, .002, .70))
        mask = _mask_once(X, anchor, did, mechanism, rate, seed, attempt, prop)
        actual = float(mask.sum() / n_eligible)
        if first_observed is None:
            first_observed = actual
        deviation = abs(actual - rate)
        if best is None or deviation < best[0]:
            best = (deviation, actual, attempt, prop)
        if deviation <= tolerance:
            info = dict(mask_generation_attempt=attempt,
                        amputer_prop=float(prop),
                        accepted_target_missing_rate=actual,
                        mask_acceptance_tolerance=float(tolerance))
            if attempt:
                print(f'MASK RETRY d={did} {mechanism} rate={rate:.1%} seed={seed}: '
                      f'accepted attempt={attempt}, actual={actual:.4%}, '
                      f'amputer_prop={prop:.5f}', flush=True)
            return (mask, info) if return_info else mask
    raise ValueError('pyampute could not approach target rate after '
                     f'{max_attempts} deterministic attempts. '
                     f'target={rate:.4f}; closest realized={best[1]:.4f}; '
                     f'tolerance={tolerance:.4f}. No results were overwritten.')


def library_impute(method, Z, seed, cfg):
    """Dispatch to an existing public imputation implementation, no custom solver."""
    common = dict(max_iter=cfg['linear_max_iter'], tol=cfg['tol'], random_state=seed,
                initial_strategy='mean', sample_posterior=False,
                n_nearest_features=(cfg['nearest_features'] or None))
    if method == 'mean':
        imputer = SimpleImputer(strategy='mean', keep_empty_features=True)
        return (np.asarray(imputer.fit_transform(Z)), None)
    if method == 'median':
        imputer = SimpleImputer(strategy='median', keep_empty_features=True)
        return (np.asarray(imputer.fit_transform(Z)), None)
    if method == 'knn_uniform':
        imputer = KNNImputer(n_neighbors=5, weights='uniform', keep_empty_features=True)
        return (np.asarray(imputer.fit_transform(Z)), None)
    if method == 'knn_distance':
        imputer = KNNImputer(n_neighbors=5, weights='distance', keep_empty_features=True)
        return (np.asarray(imputer.fit_transform(Z)), None)
    if method == 'iterative_bayes':
        imputer = IterativeImputer(estimator=BayesianRidge(), **common)
        result = imputer.fit_transform(Z)
        return (np.asarray(result), int(imputer.n_iter_))
    if method == 'iterative_elasticnet':
        imputer = IterativeImputer(estimator=ElasticNet(alpha=.01, l1_ratio=.5,
            max_iter=1000, selection='cyclic', random_state=seed), **common)
        result = imputer.fit_transform(Z)
        return (np.asarray(result), int(imputer.n_iter_))
    if method == 'softimpute':
        from fancyimpute import SoftImpute
        imputer = SoftImpute(max_iters=100, verbose=False)
        return (np.asarray(imputer.fit_transform(Z)), None)
    if method == 'miceforest_lgbm':
        import miceforest as mf
        frame = pd.DataFrame(Z, columns=[f'feature_{j}' for j in range(Z.shape[1])])
        kernel = mf.ImputationKernel(frame, num_datasets=1, random_state=seed,
            mean_match_candidates=0, save_all_iterations_data=False)
        kernel.mice(iterations=cfg['lgbm_rounds'], n_estimators=cfg['lgbm_trees'],
                    num_threads=1, verbosity=-1)
        return (kernel.complete_data(dataset=0).to_numpy(dtype=float), cfg['lgbm_rounds'])
    raise ValueError(f'Unknown library method {method}')


def synthetic():
    rng = np.random.default_rng(2030)
    latent = rng.normal(size=(180, 3))
    a = latent @ rng.normal(size=(3, 7)) + rng.normal(size=(180, 7)) * 0.25
    a[rng.random(a.shape) < .025] = np.nan
    return ('offline_synthetic', pd.DataFrame(a, columns=[f'x_{i}' for i in range(7)]))


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class ObservedOnlyBinning:
    """Independent sklearn 1D discretizers fitted only on observed cells.

    Each one-dimensional discretizer is fitted to the observed entries.
    Held-out values are used only for evaluation. Single-bin features are
    excluded from bin recovery accuracy.
    """
    def __init__(self, strategy, n_bins, random_state):
        self.strategy = strategy
        self.n_bins = int(n_bins)
        self.random_state = int(random_state)

    def fit(self, X_missing):
        models = []
        counts = []
        fallbacks = []
        notices = []
        t0 = time.perf_counter()
        for j in range(X_missing.shape[1]):
            observed = X_missing[:, j]
            observed = observed[np.isfinite(observed)]
            if len(observed) < 10:
                raise ValueError(f'Too few observed values for column {j}')
            if np.unique(observed).size < 2:
                models.append(None)
                counts.append(1)
                fallbacks.append(float(np.median(observed)))
                continue
            kwargs = dict(n_bins=self.n_bins, encode='ordinal',
                        strategy=self.strategy, subsample=None,
                        random_state=self.random_state)
            # Pin the quantile formula across current and future sklearn versions.
            if self.strategy == 'quantile':
                kwargs['quantile_method'] = 'linear'
            model = KBinsDiscretizer(**kwargs)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                model.fit(observed.reshape(-1, 1))
            notices.extend(str(v.message) for v in w)
            k = int(model.n_bins_[0])
            if k < 2:
                models.append(None)
                counts.append(1)
                fallbacks.append(float(np.median(observed)))
            else:
                edges = np.asarray(model.bin_edges_[0], dtype=float)
                if len(edges) != k + 1 or not np.isfinite(edges).all():
                    raise ValueError(f'Invalid finite bin edges at feature {j}')
                models.append(model)
                counts.append(k)
                fallbacks.append(None)
        self.models = models
        self.counts = np.asarray(counts, dtype=np.int32)
        self.fallbacks = fallbacks
        self.fit_seconds = float(time.perf_counter() - t0)
        self.notices = notices[:20]
        self.active_features = self.counts >= 2
        if not self.active_features.any():
            raise ValueError('No features with at least two usable bins')
        h = hashlib.sha256()
        for j, model in enumerate(models):
            h.update(np.asarray([j, counts[j]], dtype=np.int32).tobytes())
            if model is None:
                h.update(np.asarray([fallbacks[j]], dtype=float).tobytes())
            else:
                h.update(np.asarray(model.bin_edges_[0], dtype=float).tobytes())
        self.edges_sha256 = h.hexdigest()
        return self

    def encode(self, X):
        if X.shape[1] != len(self.models):
            raise ValueError('Column count differs from fitted binning')
        result = np.full_like(np.asarray(X, dtype=np.float64), np.nan)
        for j, model in enumerate(self.models):
            v = X[:, j]
            good = np.isfinite(v)
            if model is None:
                result[good, j] = 0.0
            elif good.any():
                result[good, j] = model.transform(v[good].reshape(-1, 1)).ravel()
        return result

    def round_codes(self, pred_codes):
        if pred_codes.ndim != 2 or pred_codes.shape[1] != len(self.models):
            raise ValueError('Invalid predicted bin-code dimensions')
        if not np.isfinite(pred_codes).all():
            raise ValueError('Predicted bin codes contain NaN/inf')
        result = np.rint(pred_codes)
        for j, k in enumerate(self.counts):
            result[:, j] = np.clip(result[:, j], 0, int(k) - 1)
        return result.astype(np.int32)

    def decode(self, integer_codes):
        if integer_codes.shape[1] != len(self.models):
            raise ValueError('Invalid bin-code matrix for decoding')
        result = np.empty(integer_codes.shape, dtype=float)
        for j, model in enumerate(self.models):
            if model is None:
                result[:, j] = self.fallbacks[j]
            else:
                result[:, j] = model.inverse_transform(
                    integer_codes[:, j].reshape(-1, 1).astype(float)).ravel()
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite decoded bins')
        return result

    def valid_mask(self, mask):
        return mask & self.active_features[np.newaxis, :]


def optimal_centers(values, ks=KVALUES):
    """Global empirical 1-D k-means optimum, up to floating-point rounding.
    Repeated values are represented by integer weights. Divide-and-conquer
    monotone DP: O(K*m*log(m)) candidate evaluations, m distinct values.
    Compute both requested K in one pass. No random initialisation.
    """
    v, w = np.unique(np.asarray(values, dtype=float), return_counts=True)
    if len(v) == 0 or not np.isfinite(v).all():
        raise ValueError('Invalid observed values')
    m = len(v)
    ks = tuple(sorted(set(ks)))
    if min(ks) < 1:
        raise ValueError('K must be positive')
    result = {k: v.copy() for k in ks if k >= m}
    todo = [k for k in ks if k < m]
    if not todo:
        return result
    # Center and rescale to mitigate cancellation in prefix-sum SSE.
    # Use binary64 explicitly to ensure consistent precision across platforms
    # when comparing nearly tied DP partitions.
    vv = v.astype(np.float64)
    origin = vv[m // 2]
    scale = np.max(np.abs(vv - origin))
    z = (vv - origin) / scale
    W = np.r_[np.float64(0), np.cumsum(w, dtype=np.float64)]
    S = np.r_[np.float64(0), np.cumsum(w * z, dtype=np.float64)]
    T = np.r_[np.float64(0), np.cumsum(w * z * z, dtype=np.float64)]
    def cost(a, b):
        n = W[b] - W[a]
        s = S[b] - S[a]
        return np.maximum(T[b] - T[a] - s * s / n, 0)
    dp = np.full(m + 1, np.inf, dtype=np.float64)
    dp[1:] = cost(0, np.arange(1, m + 1))
    back = np.zeros((max(todo) + 1, m + 1), dtype=np.int32)
    for k in range(1, max(todo) + 1):
        if k > 1:
            nxt = np.full_like(dp, np.inf)
            # Process each recursion depth in a batch, including ragged candidate ranges.
            lo = np.array([k])
            hi = np.array([m])
            a = np.array([k - 1])
            b = np.array([m - 1])
            while len(lo):
                mid = (lo + hi) // 2
                end = np.minimum(b, mid - 1)
                length = end - a + 1
                if np.any(length <= 0):
                    raise RuntimeError('Invalid DP search bounds')
                start = np.cumsum(length) - length
                group = np.repeat(np.arange(len(mid)), length)
                idx = np.repeat(a, length) + np.arange(int(length.sum())) - np.repeat(start, length)
                val = dp[idx] + cost(idx, mid[group])
                mins = np.minimum.reduceat(val, start)
                # Deterministic smallest minimizer.
                arg = np.minimum.reduceat(np.where(val == mins[group], idx, m), start)
                nxt[mid] = mins
                back[k, mid] = arg
                left = lo < mid
                right = mid < hi
                lo, hi, a, b = (
                    np.r_[lo[left], mid[right] + 1],
                    np.r_[mid[left] - 1, hi[right]],
                    np.r_[a[left], arg[right]],
                    np.r_[arg[left], b[right]]
                )
            dp = nxt
        if k in todo:
            cuts = [m]
            end = m
            for layer in range(k, 1, -1):
                end = int(back[layer, end])
                cuts.append(end)
            cuts = np.array([0] + cuts[::-1])
            a0, b0 = (cuts[:-1], cuts[1:])
            # Direct weighted means for the recovered blocks, not differences of prefix sums.
            centers = np.array(
                [origin + scale * np.sum(w[l:r] * z[l:r], dtype=np.float64) / np.sum(w[l:r]) for l, r in zip(a0, b0)],
                dtype=float
            )
            if not np.all(np.diff(centers) > 0):
                raise RuntimeError('Non-increasing optimal centers (numerical precision)')
            loss = np.sum(
                w * np.min(((vv[:, None] - centers.astype(np.float64)) / scale) ** 2, axis=1),
                dtype=np.float64
            )
            if not np.isclose(loss, dp[m], rtol=1e-8, atol=1e-10 * len(values)):
                raise RuntimeError(f'DP objective/nearest-center audit mismatch: {loss} vs {dp[m]}')
            result[k] = centers
    return result


class Quantizer:
    def __init__(self, centers, k):
        self.n_bins = k
        self.centers = centers
        self.counts = np.array([len(c) for c in centers], dtype=np.int32)
        self.representatives = np.full((len(centers), k), np.nan)
        self.edges = np.full((len(centers), k + 1), np.nan)
        for j, c in enumerate(centers):
            self.representatives[j, :len(c)] = c
            mid = np.maximum(c[:-1] * 0.5 + c[1:] * 0.5, np.nextafter(c[:-1], c[1:]))
            self.edges[j, :len(c) + 1] = np.r_[-np.inf, mid, np.inf]
        self.edges_sha256 = sha_array(self.representatives)  # hash of centers, which uniquely define boundaries
    def encode(self, X):
        out = np.full(X.shape, np.nan)
        for j, c in enumerate(self.centers):
            good = np.isfinite(X[:, j])
            out[good, j] = np.searchsorted(self.edges[j, 1:len(c)], X[good, j], side='right')
        return out
    def round_codes(self, pred):
        if not np.isfinite(pred).all():
            raise RuntimeError('Invalid ordinal prediction')
        return np.clip(np.rint(pred), 0, self.counts - 1).astype(np.int32)


def check(a, b, what, rtol=1e-8, atol=1e-10):
    if not np.allclose(a, b, rtol=rtol, atol=atol):
        raise RuntimeError(f'{what}: {a} != {b}')


def representatives(b, Xm, codes):
    """Observed only. Empty bins retain midpoint; single-bin midpoint is observed median."""
    p = Xm.shape[1]
    K = b.n_bins
    rep = np.full((3, p, K), np.nan)
    edges = np.full((p, K + 1), np.nan)
    counts = np.zeros((p, K), dtype=np.int32)
    t = time.perf_counter()
    for j, k in enumerate(b.counts):
        if b.models[j] is None:
            rep[0, j, 0] = b.fallbacks[j]
        else:
            e = b.models[j].bin_edges_[0]
            edges[j, :k + 1] = e
            rep[0, j, :k] = (e[:-1] + e[1:]) * 0.5
    times = [time.perf_counter() - t]
    for dec in (1, 2):
        t = time.perf_counter()
        rep[dec] = rep[0]
        for j, k in enumerate(b.counts):
            obs = np.isfinite(Xm[:, j])
            v = Xm[obs, j]
            c = codes[obs, j].astype(int)
            cnt = np.bincount(c, minlength=k)
            counts[j, :k] = cnt
            if dec == 1:
                nz = cnt > 0
                sums = np.bincount(c, weights=v, minlength=k)
                rep[dec, j, :k][nz] = sums[nz] / cnt[nz]
            else:
                # Sorted numerical values are ordered by monotone bin assignment.
                nz = cnt > 0
                ends = np.cumsum(cnt)
                starts = ends - cnt
                sv = np.sort(v)
                rep[dec, j, :k][nz] = sv[(starts[nz] + ends[nz] - 1) // 2] * 0.5 + sv[(starts[nz] + ends[nz]) // 2] * 0.5
        times.append(times[0] + time.perf_counter() - t)
    return (rep, edges, counts, times)


def score_decoder(rep, truth_labels, labels, x, j, scale, eligible):
    y = rep[j, labels]
    oracle = rep[j, truth_labels]
    q = (x - oracle) / scale
    i = (oracle - y) / scale
    err = (x - y) / scale
    Q = float(np.mean(q * q))
    I = float(np.mean(i * i))
    C = float(2 * np.mean(q * i))
    E = float(np.mean(err * err))
    check(E, Q + I + C, 'error decomposition')
    # True-bin oracle is not necessarily the nearest representative.
    candidates = rep[j]
    nearest = float(np.mean(np.nanmin(((x[:, None] - candidates) / scale[:, None]) ** 2, axis=1)))
    return dict(
        nrmse=math.sqrt(E),
        mse=E,
        mae=float(np.mean(abs(x - y))),
        nmae=float(np.mean(abs(err))),
        rmse=float(np.sqrt(np.mean((x - y) ** 2))),
        bin_accuracy=float(np.mean(labels[eligible] == truth_labels[eligible])),
        oracle_mse=Q,
        oracle_nrmse=math.sqrt(Q),
        displacement_mse=I,
        cross_term=C,
        nearest_mse=nearest,
        net_excess_mse=I + C
    )


def now():
    return time.perf_counter_ns()


def sec(t):
    return (now() - t) / 1e9


def warning_summary(w):
    return [
        dict(category=c, message=m, count=n) for (c, m),
        n in sorted(Counter(((a.category.__name__, str(a.message)) for a in w)).items())
    ]


def impute(ref, method, arr, seed, cfg):
    # Standardize the inputs, apply the imputer, and invert standardization.
    start = now()
    t = now()
    sc = StandardScaler().fit(arr)
    Z = sc.transform(arr)
    prep = sec(t)
    if Z.ndim != 2 or not np.isfinite(Z[~np.isnan(Z)]).all():
        raise RuntimeError('Invalid imputer input')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        t = now()
        pred, niter = ref.library_impute(method, Z.copy(), seed, cfg)
        fit = sec(t)
    pred = np.asarray(pred, dtype=np.float64)
    if pred.shape != Z.shape or not np.isfinite(pred).all():
        raise RuntimeError('Invalid library output')
    t = now()
    pred = sc.inverse_transform(pred)
    inv = sec(t)
    total = sec(start)
    return (
        pred,
        dict(scaling_seconds=prep, imputer_fit_seconds=fit, inverse_scaling_seconds=inv, imputation_wall_seconds=total, n_iter=niter, imputer_warning_count=len(w)),
        w
    )


def centroid_policy(method, strategy, k):
    if strategy == 'osq':
        return 'osq_centroid'
    if strategy == 'none':
        return 'none'
    return 'observed_mean_single_bin'


def quantizer(Xm, seed, strategy, k, stage, method=None):
    # Fit the discretizer and its representatives independently per timed pipeline.
    t = now()
    if strategy == 'osq':
        b = Quantizer([optimal_centers(col[np.isfinite(col)], (k,))[k] for col in Xm.T], k)
    else:
        b = ObservedOnlyBinning(strategy, k, seed)
        try:
            b.fit(Xm)
        except ValueError as e:
            if str(e) != 'No features with at least two usable bins' or np.any(b.counts != 1):
                raise
            h = hashlib.sha256()
            for j, v in enumerate(b.fallbacks):
                h.update(np.asarray([j, 1], dtype=np.int32).tobytes())
                h.update(np.asarray([v], dtype=float).tobytes())
            b.edges_sha256 = h.hexdigest()
    bt = sec(t)
    codes = None
    enc = 0.0
    rt = 0.0
    if stage == 'ordinal_pre' or strategy != 'osq':
        t = now()
        codes = b.encode(Xm)
        enc = sec(t)
        if not np.array_equal(np.isnan(codes), np.isnan(Xm)):
            raise RuntimeError('Encoding changed missingness')
    if strategy == 'osq':
        centers = b.representatives
    else:
        t = now()
        centers = np.full((Xm.shape[1], k), np.nan)
        for j, n in enumerate(b.counts):
            if b.models[j] is None:
                # Single-bin centroid: observed mean (weighted bin sum).
                good = np.isfinite(Xm[:, j])
                c = codes[good, j].astype(int)
                cnt = np.bincount(c, minlength=n)
                sums = np.bincount(c, weights=Xm[good, j], minlength=n)
                centers[j, 0] = sums[0] / cnt[0]
            else:
                e = b.models[j].bin_edges_[0]
                centers[j, :n] = (e[:-1] + e[1:]) * .5
                good = np.isfinite(Xm[:, j])
                c = codes[good, j].astype(int)
                cnt = np.bincount(c, minlength=n)
                sums = np.bincount(c, weights=Xm[good, j], minlength=n)
                nz = cnt > 0
                centers[j, :n][nz] = sums[nz] / cnt[nz]
        rt = sec(t)
    return (b, codes, centers, dict(bin_fit_seconds=bt, encoding_seconds=enc, representative_fit_seconds=rt))


def metric(y, X, mask):
    d = (y - X[mask]) / X.std(axis=0)[np.nonzero(mask)[1]]
    if not np.isfinite(d).all():
        raise RuntimeError('Nonfinite score')
    return dict(nrmse=float(np.sqrt(np.mean(d * d))), nmae=float(np.mean(abs(d))))


def block(ref, cfg, X, Xm, mask, method, condition, repeat, expected=None, session='test'):
    did, mech, rate, seed = condition
    rng = np.random.default_rng(np.random.SeedSequence([
        ORDER_SEED,
        did,
        MECHANISMS.index(mech),
        round(rate * 1000000),
        seed,
        repeat,
        METHODS.index(method)
    ]))
    pending = list(VARIANTS)
    rows = []
    cp = None
    cm = None
    cw = None
    ct = None
    mh = sha_array(mask)
    while pending:
        # Randomize feasible tasks; Post depends on the paired Continuous prediction.
        feasible = [v for v in pending if v[0] != 'post' or cp is not None]
        stage, s, k = feasible[int(rng.integers(len(feasible)))]
        pending.remove((stage, s, k))
        gc.collect() # outside the timing boundary
        times = dict.fromkeys(TIMES, 0.0)
        qwarn = []
        fit_warnings = []
        start = now()
        if stage == 'continuous':
            cp, cm, cw = impute(ref, method, Xm, seed, cfg)
            ct = sec(start)
            total = ct
            own = ct
            y = cp[mask]
            times.update(cm)
            fit_warnings = cw
            effective = None
        else:
            with warnings.catch_warnings(record=True) as qwarn:
                warnings.simplefilter('always')
                b, codes, centers, qt = quantizer(Xm, seed, s, k, stage, method)
            times.update(qt)
            if stage == 'ordinal_pre':
                pred, tm, fit_warnings = impute(ref, method, codes, seed, cfg)
                times.update(tm)
                t = now()
                labels = b.round_codes(pred)
                times['label_transform_seconds'] = sec(t)
            else:
                times.update(cm)
                fit_warnings = cw
                t = now()
                labels = b.encode(cp).astype(np.int32)
                times['label_transform_seconds'] = sec(t)
            t = now()
            y = centers[np.nonzero(mask)[1], labels[mask]]
            times['decode_missing_seconds'] = sec(t)
            own = sec(start)
            total = own + (ct if stage == 'post' else 0.0)
            effective = float(np.mean(b.counts))
        scores = metric(y, X, mask)
        if not np.isfinite(list(scores.values())).all():
            raise RuntimeError('Nonfinite score')
        row = dict(zip(KEY, (did, mech, rate, seed, method, s, k, stage))) | dict(
            repeat=repeat,
            order_in_block=len(rows) + 1,
            session=session,
            status='ok',
            mask_sha256=mh,
            rows=X.shape[0],
            features=X.shape[1],
            pipeline_seconds=total,
            measured_increment_seconds=own,
            continuous_reused=stage == 'post',
            effective_bins_mean=effective,
            centroid_policy=centroid_policy(method, s, k),
            quantizer_warning_count=len(qwarn),
            warnings=warning_summary(fit_warnings),
            quantizer_warnings=warning_summary(qwarn),
            **scores,
            **times
        )
        if expected is not None:
            target = expected[tuple((row[q] for q in KEY))]
            for name in ('nrmse', 'nmae'):
                check(
                    row[name],
                    target[name],
                    f'Timing accuracy consistency {method}/{stage}/{s}/{k}/{name}',
                    rtol=0.002,
                    atol=0.0002
                )
                row['reference_' + name] = float(target[name])
                row['delta_' + name] = row[name] - float(target[name])
        if not math.isfinite(total) or total <= 0:
            raise RuntimeError('Invalid wall clock')
        rows.append(row)
    return rows


def warmup(ref, cfg, methods):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(64, 4))
    X[:, 1] = X[:, 0] + 0.3 * X[:, 1]
    Xm = X.copy()
    Xm[rng.random(X.shape) < .2] = np.nan
    for m in methods:
        impute(ref, m, Xm, SEED, cfg)
    for s, k in itertools.product(STRATEGIES, KS):
        quantizer(Xm, SEED, s, k, 'ordinal_pre')
    print('Warm-up complete (excluded from results).', flush=True)

