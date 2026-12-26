"""Supplementary experiments for clipping, input representations, and timing."""
from __future__ import annotations
import numpy as np
import pandas as pd
import warnings, gc, math, time, itertools
from . import kernels as t
from .kernels import sha_array

COLUMNS = ['dataset_id', 'mechanism', 'rate', 'seed']
KEY = COLUMNS + ['method', 'strategy', 'n_bins', 'stage']
VARIANTS = list(itertools.product(t.STRATEGIES, (2, 5, 10, 20, 50)))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def prepare_clipping(Xm, seed, variants=VARIANTS):
    out = {}
    for s, k in variants:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            b, _, cent, _ = t.quantizer(Xm, seed, s, k, 'post')
        lo = np.array([np.min(cent[j, :n]) for j, n in enumerate(b.counts)])
        hi = np.array([np.max(cent[j, :n]) for j, n in enumerate(b.counts)])
        require(np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi), 'Invalid representative ranges')
        out[s, k] = (b, cent, lo, hi)
    return out


def evaluate_clipping(X, Xm, mask, pred, c, m, prepared):
    y = pred[mask]
    jj = np.nonzero(mask)[1]
    lo = np.nanmin(Xm, axis=0)
    hi = np.nanmax(Xm, axis=0)
    def row(stage, s, k, values, clipped=None):
        return dict(zip(KEY, (*c, m, s, k, stage))) | dict(mask_sha256=sha_array(mask), missing_cells=int(mask.sum()),
              fraction_outside_range=None if clipped is None else float(np.mean(clipped)), **t.metric(values, X, mask))
    rows = [
        row('continuous', 'none', 0, y),
        row('clip_obs', 'none', 0, np.clip(y, lo[jj], hi[jj]), (y < lo[jj]) | (y > hi[jj]))
    ]
    for (s, k), (b, cent, lo, hi) in prepared.items():
        clip = np.clip(y, lo[jj], hi[jj])
        labels = b.encode(pred)[mask].astype(int)
        post = cent[jj, labels]
        require(np.all(post >= lo[jj]) and np.all(post <= hi[jj]), 'Post outside representative range')
        rows.extend([row('clip_rep', s, k, clip, (y < lo[jj]) | (y > hi[jj])), row('post', s, k, post)])
    return rows

STAGES = ('pre_rep', 'pre_rep_q_nearest', 'pre_rep_q_common')


def prepare_rep_input(Xm, seed, s, k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        b, c, cent, qt = t.quantizer(Xm, seed, s, k, 'ordinal_pre')
    z = np.full(Xm.shape, np.nan)
    duplicates = 0
    for j, n in enumerate(b.counts):
        r = cent[j, :n]
        if not np.isfinite(r).all() or np.any(np.diff(r) < 0):
            raise RuntimeError(f'Invalid representatives in feature {j}')
        duplicates += int(n - np.unique(r).size)
        good = np.isfinite(c[:, j])
        z[good, j] = r[c[good, j].astype(int)]
    if not np.array_equal(np.isnan(z), np.isnan(Xm)):
        raise RuntimeError('Missingness changed during representative encoding')
    return (b, c, cent, z, qt, t.warning_summary(w), duplicates)


def evaluate_rep_input(ref, cfg, X, Xm, mask, condition, method, s, k, prepared):
    b, c, cent, z, qt, qwarn, duplicates = prepared
    # No held-out values are used in prepare or impute.
    pred, tm, w = t.impute(ref, method, z, condition[3], cfg)
    y = pred[mask]
    ii, jj = np.nonzero(mask)
    nearest = np.empty(len(y), dtype=np.int32)
    for j, n in enumerate(b.counts):
        sel = jj == j
        if sel.any():
            # np.argmin resolves exact ties in favor of the smaller index.
            nearest[sel] = np.argmin(np.abs(y[sel, None] - cent[j, :n]), axis=1)
    common = b.encode(pred)[mask].astype(np.int32)
    truth = b.encode(X)[mask].astype(np.int32)
    valid = b.counts[jj] >= 2
    rows = []
    for stage, labels, values in ((STAGES[0], None, y), (STAGES[1], nearest, cent[jj, nearest]),
                                 (STAGES[2], common, cent[jj, common])):
        scores = t.metric(values, X, mask)
        row = dict(zip(KEY, (*condition, method, s, k, stage)))
        row.update(status='ok', mask_sha256=sha_array(mask),
                   quantizer_sha256=b.edges_sha256, representatives_sha256=sha_array(cent),
                   rows=int(X.shape[0]), features=int(X.shape[1]), missing_cells=int(mask.sum()),
                   informative_missing_cells=int(valid.sum()), effective_bins_mean=float(np.mean(b.counts)),
                   collapsed_features=int(np.sum(b.counts == 1)), duplicate_representatives=duplicates,
                   bin_accuracy=float(np.mean(labels[valid] == truth[valid])) if labels is not None and valid.any() else None,
                   # For continuous estimates, no bin recovery is claimed.
                   imputer_warnings=t.warning_summary(w), quantizer_warnings=qwarn, **qt, **tm, **scores)
        rows.append(row)
    return rows


M = 'miceforest_lgbm'
C = COLUMNS
V = ('continuous', 'maxbin10', 'maxbin50', 'pre_uniform10', 'pre_uniform50')
BINNING_CONFIGS = {
    'continuous': ('continuous', 'none', 0),
    'pre_uniform10': ('ordinal_pre', 'uniform', 10),
    'pre_uniform50': ('ordinal_pre', 'uniform', 50)
}


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class InternalBinning:
    def __init__(self, max_bin):
        self.max_bin = max_bin
    def library_impute(self, method, Z, seed, cfg):
        need(method == M, 'Unexpected imputer')
        import miceforest as mf
        frame = pd.DataFrame(Z, columns=[f'feature_{j}' for j in range(Z.shape[1])])
        kernel = mf.ImputationKernel(frame, num_datasets=1, random_state=seed,
            mean_match_candidates=0, save_all_iterations_data=False)
        kernel.mice(iterations=cfg['lgbm_rounds'], n_estimators=cfg['lgbm_trees'],
            num_threads=1, verbosity=-1, max_bin=self.max_bin)
        return (kernel.complete_data(dataset=0).to_numpy(dtype=float), cfg['lgbm_rounds'])


def fit_lightgbm(ref, cfg, X, Xm, mask, c, r, v):
    gc.collect()
    start = t.now()
    qtime = 0.0
    qw = []
    if v in BINNING_CONFIGS and v != 'continuous':
        k = BINNING_CONFIGS[v][2]
        qstart = t.now()
        with warnings.catch_warnings(record=True) as qw:
            warnings.simplefilter('always')
            b, codes, cent, _ = t.quantizer(Xm, c[3], 'uniform', k, 'ordinal_pre', M)
        qtime = t.sec(qstart)
        pred, tm, w = t.impute(ref, M, codes, c[3], cfg)
        labels = b.round_codes(pred)
        y = cent[np.nonzero(mask)[1], labels[mask]]
    else:
        model = InternalBinning(int(v.removeprefix('maxbin'))) if v.startswith('maxbin') else ref
        pred, tm, w = t.impute(model, M, Xm, c[3], cfg)
        y = pred[mask]
    total = t.sec(start)
    need(math.isfinite(total) and total > 0, 'Invalid timing')
    return dict(zip(C, c)) | dict(repeat=r, configuration=v, mask_sha256=sha_array(mask), pipeline_seconds=total,
        quantizer_seconds=qtime, imputer_fit_seconds=tm['imputer_fit_seconds'], n_iter=tm['n_iter'],
        warnings=t.warning_summary(w), quantizer_warnings=t.warning_summary(qw), **t.metric(y, X, mask))


CLIP_TIMING_METHODS = ('iterative_bayes', 'iterative_elasticnet')
CLIP_TIMING_STAGES = ('continuous', 'clip_obs', 'post_uniform50')
CLIP_TIMING_KEY = COLUMNS + ['method']


def clip_timing_block(ref, cfg, X, Xm, M, c, m, repeat):
 rng = np.random.default_rng(np.random.SeedSequence([
     20261213,
     c[0],
     ['MCAR', 'MAR', 'MNAR'].index(c[1]),
     round(c[2] * 1000000.0),
     c[3],
     CLIP_TIMING_METHODS.index(m),
     repeat
 ]))
 sha = sha_array(M)
 gc.collect()
 start = t.now()
 pred, _, w = t.impute(ref, m, Xm, c[3], cfg)
 elapsed = t.sec(start)
 rows = []
 def record(st, duration, inc, y):
  assert duration > 0 and math.isfinite(duration)
  rows.append(dict(zip(CLIP_TIMING_KEY, (*c, m))) | dict(
      repeat=repeat,
      stage=st,
      mask_sha256=sha,
      pipeline_seconds=duration,
      increment_seconds=inc,
      **t.metric(y, X, M)
  ))
 record('continuous', elapsed, 0.0, pred[M])
 for st in rng.permutation(CLIP_TIMING_STAGES[1:]):
  gc.collect()
  start = t.now()
  if st == 'clip_obs':
   lo = np.nanmin(Xm, axis=0)
   hi = np.nanmax(Xm, axis=0)
   j = np.nonzero(M)[1]
   y = np.clip(pred[M], lo[j], hi[j])
  else:
   with warnings.catch_warnings(record=True):
    warnings.simplefilter('always')
    b, _, centers, _ = t.quantizer(Xm, c[3], 'uniform', 50, 'post', m)
   labels = b.encode(pred).astype(np.int32)
   y = centers[np.nonzero(M)[1], labels[M]]
  inc = t.sec(start)
  record(st, elapsed + inc, inc, y)
 return rows


TIE_KS = (2, 5, 9, 10, 11, 20, 50)
TIE_STAGES = ['right', 'left', 'snap_right', 'snap_left', 'clip_rep']
COUNTS = [
    'exact_tie_cells',
    'near_tie_cells',
    'raw_median_tie_cells',
    'roundoff_snap_cells',
    'changed_exact_cells',
    'changed_snap_cells'
]


def evaluate_ties(X, Xm, mask, pred, k, seed, verify=False):
    jj = np.nonzero(mask)[1]
    raw = np.nanmedian(Xm, axis=0)
    scale = np.nanstd(Xm, axis=0)
    pvals = np.array([pred[mask[:, j], j][0] if mask[:, j].any() else raw[j] for j in range(X.shape[1])])
    assert np.all(pred[mask] == pvals[jj])
    out = {n: np.zeros(X.shape[1]) for n in TIE_STAGES}
    counts = dict.fromkeys(COUNTS, 0)
    effective = []
    weights = np.bincount(jj, minlength=X.shape[1])
    for j, col in enumerate(Xm.T):
        v = col[np.isfinite(col)]
        e = np.percentile(v, np.linspace(0, 100, k + 1), method='linear')
        e = e[np.r_[True, np.diff(e) > 1e-08]]
        if len(e) < 3:
            edges = np.empty(0)
            reps = np.array([np.bincount(np.zeros(len(v), int), weights=v, minlength=1)[0] / len(v)])
        else:
            edges = e[1:-1]
            n = len(e) - 1
            codes = np.searchsorted(edges, v, side='right')
            cnt = np.bincount(codes, minlength=n)
            sums = np.bincount(codes, weights=v, minlength=n)
            reps = (e[:-1] + e[1:]) * 0.5
            nz = cnt > 0
            reps[nz] = sums[nz] / cnt[nz]
        effective.append(len(reps))
        p = pvals[j]
        r = np.searchsorted(edges, p, side='right')
        l = np.searchsorted(edges, p, side='left')
        w = weights[j]
        counts['exact_tie_cells'] += w * (r != l)
        out['right'][j] = reps[r]
        out['left'][j] = reps[l]
        out['clip_rep'][j] = np.clip(p, reps.min(), reps.max())
        counts['changed_exact_cells'] += w * (reps[r] != reps[l])
        rr = np.searchsorted(edges, raw[j], side='right')
        ll = np.searchsorted(edges, raw[j], side='left')
        counts['raw_median_tie_cells'] += w * (rr != ll)
        if len(edges):
            closest = edges[np.argmin(abs(edges - p))]
            tol = 8 * np.finfo(float).eps * max(abs(p), abs(closest), scale[j], np.finfo(float).tiny)
            counts['near_tie_cells'] += w * (abs(closest - p) <= tol)
            if rr != ll and abs(raw[j] - p) <= tol:
                counts['roundoff_snap_cells'] += w * (r == l)
                r = rr
                l = ll
        out['snap_right'][j] = reps[r]
        out['snap_left'][j] = reps[l]
        counts['changed_snap_cells'] += w * (reps[r] != reps[l])
    if verify:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            b, _, reps, _ = t.quantizer(Xm, seed, 'quantile', k, 'post')
        assert np.array_equal(effective, b.counts), ('counts', k)
        expected = reps[jj, b.encode(pred)[mask].astype(int)]
        assert np.allclose(out['right'][jj], expected, atol=1e-12, rtol=1e-12), 'Fast quantizer mismatch'
    return [
        dict(n_bins=k, stage=st, missing_cells=int(mask.sum()), **counts, **t.metric(v[jj], X, mask)) for st,
        v in out.items()
    ]

