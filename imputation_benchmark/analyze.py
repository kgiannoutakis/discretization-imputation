"""Aggregate results, statistical comparisons and manuscript tables.

The dataset is the unit of analysis. Friedman and Wilcoxon tests compare
dataset-level mean NRMSE; other contrasts and associations are descriptive.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, spearmanr, wilcoxon
from .run import CONDITION as C, design, read_json, load_condition, atomic_json, CONFIG, dataset
from . import kernels as k

M = ['nrmse', 'nmae']
G = ['method', 'stage', 'strategy', 'n_bins']
KEY = C + G
F = ['log_rows', 'log_features', 'unique_fraction', 'mode_share', 'abs_skew', 'range_sd', 'abs_corr']


def mean(d, group, cols=M):
    return d.groupby(group, as_index=False, dropna=False)[cols].mean()


def across_datasets(d, group, cols=M):
    return mean(mean(d, ["dataset_id"] + group, cols), group, cols)


def save(d, out, name):
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / f'{name}.csv', index=False)


def pivot_pair(d, a, b, groups, metric, col="stage"):
    x = d[d[col].eq(a)].drop(columns=[col])
    y = d[d[col].eq(b)].drop(columns=[col])
    z = x[groups + [metric]].merge(y[groups + [metric]], on=groups, validate='one_to_one', suffixes=('_a', '_b'))
    z["difference"] = z[metric + "_a"] - z[metric + "_b"]
    return z


def baseline(d, out):
    ds = mean(d, ['dataset_id', 'method'])
    p = ds.pivot(index='dataset_id', columns='method', values='nrmse')
    ranks = p.rank(axis=1, method='average').mean()
    best = p.eq(p.min(axis=1), axis=0).sum()
    a = mean(ds, ['method']).set_index('method')
    a["mean_rank"] = ranks
    a["best_datasets"] = best
    save(a.reset_index(), out, 'baseline_performance')
    save(across_datasets(d, ['method', 'mechanism']), out, 'baseline_by_mechanism')
    save(across_datasets(d, ['mechanism', 'rate']), out, 'baseline_missingness')
    save(
        d.drop_duplicates(C).groupby(['mechanism', 'rate'])['realized_target_missing_rate'].agg(['mean', 'min', 'max']).reset_index(),
        out,
        'realized_rates'
    )


PAIRWISE_COLUMNS = [
    "pipeline_a", "pipeline_b", "n_datasets", "median_difference",
    "W", "p", "p_holm", "wins_a", "wins_b", "ties",
]


def exact_signed_rank(differences):
    """Two-sided Wilcoxon test, dropping zero differences."""
    nonzero = np.asarray(differences, dtype=float)
    if not np.isfinite(nonzero).all():
        raise ValueError("Non-finite paired differences")
    nonzero = nonzero[nonzero != 0]
    if not len(nonzero):
        return 0.0, 1.0

    if len(np.unique(np.abs(nonzero))) == len(nonzero):
        result = wilcoxon(nonzero, alternative="two-sided", method="exact")
        return float(result.statistic), float(result.pvalue)

    # With tied absolute differences, use the exact signed-rank distribution.
    # Doubling the average ranks makes all weights integral.
    weights = np.rint(2 * rankdata(np.abs(nonzero))).astype(int)
    total = int(weights.sum())
    positive = int(weights[nonzero > 0].sum())
    smaller = min(positive, total - positive)
    counts = [0] * (total + 1)
    counts[0] = 1
    for weight in weights:
        for j in range(total, weight - 1, -1):
            counts[j] += counts[j - weight]
    p_value = min(1.0, 2 * sum(counts[:smaller + 1]) / 2**len(nonzero))
    return smaller / 2, p_value


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    multipliers = len(p_values) - np.arange(len(p_values))
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(multipliers * p_values[order])
    )
    return adjusted


def pipeline_pairwise(pipeline_means):
    """Compare the same dataset-level NRMSE values used by Friedman."""
    comparisons = (
        ("continuous", "ordinal_pre"),
        ("continuous", "post"),
        ("ordinal_pre", "post"),
    )
    rows = []
    for first, second in comparisons:
        differences = (pipeline_means[first] - pipeline_means[second]).to_numpy()
        w, p_value = exact_signed_rank(differences)
        rows.append({
            "pipeline_a": first,
            "pipeline_b": second,
            "n_datasets": len(differences),
            "median_difference": float(np.median(differences)),
            "W": w,
            "p": p_value,
            "wins_a": int((differences < 0).sum()),
            "wins_b": int((differences > 0).sum()),
            "ties": int((differences == 0).sum()),
        })
    result = pd.DataFrame(rows)
    result["p_holm"] = holm_adjust(result["p"])
    return result[PAIRWISE_COLUMNS]


def main_results(d, out, features=None):
    if d.duplicated(KEY).any():
        raise ValueError("Duplicate main records")
    ds = mean(d, ['dataset_id'] + G)
    cf = mean(ds, G)
    save(ds, out, 'main_dataset_means')
    save(cf, out, 'main_configuration_means')
    sg = mean(ds, ['dataset_id', 'method', 'stage'])
    save(mean(sg, ['method', 'stage']), out, 'main_by_method_stage')
    levels = mean(sg, ['dataset_id', 'stage'])
    save(mean(levels, ['stage']), out, 'main_overall')
    p = levels.pivot(index='dataset_id', columns='stage', values='nrmse')
    stages = ['continuous', 'ordinal_pre', 'post']
    stat, pv = friedmanchisquare(*(p[s] for s in stages))
    rank = p.rank(axis=1, method='average').mean()
    save(pd.DataFrame([{"friedman_chi_squared":stat, "p_value":pv, "n_datasets":len(p),
          **{s + "_mean_rank":rank[s] for s in stages},
          **{s + "_best_datasets":int(p.eq(p.min(axis=1), axis=0)[s].sum()) for s in stages},
          "post_wins_vs_pre":int((p.post < p.ordinal_pre).sum())}]), out, "pipeline_friedman")
    pairwise = pipeline_pairwise(p) if pv < 0.05 else pd.DataFrame(columns=PAIRWISE_COLUMNS)
    save(pairwise, out, "pipeline_pairwise")
    save(across_datasets(d, ['mechanism', 'rate', 'stage']), out, 'main_by_missingness')
    disc = d[d.stage.ne('continuous')].copy()
    # Paired Pre/Post, with bin accuracy undefined only for all-collapsed hidden features.
    full_pair = C + ['method', 'strategy', 'n_bins']
    pairs = []
    for met in ["nrmse", "bin_accuracy"]:
        x = pivot_pair(disc, 'ordinal_pre', 'post', full_pair, met).dropna(subset=['difference'])
        # Positive difference favors Post, for both metrics.
        if met == "bin_accuracy":
            x["difference"] = -x.difference
        dm = mean(x, ['dataset_id', 'method', 'strategy', 'n_bins'], ['difference'])
        a = mean(dm, ['method', 'strategy', 'n_bins'], ['difference']).assign(metric=met)
        pairs.append(a)
        save(mean(dm, ['method', 'strategy'], ['difference']), out, 'order_' + met)
    save(pd.concat(pairs, ignore_index=True), out, 'order_configuration_differences')
    save(across_datasets(disc, ['strategy', 'stage', 'n_bins']), out, 'granularity')
    adjacent = []
    for (m, st, s), g in cf[cf.stage.ne("continuous")].groupby(["method", "stage", "strategy"]):
        g = g.sort_values('n_bins')
        for a, b in zip(g.itertuples(index=False), list(g.itertuples(index=False))[1:]):
            adjacent.append(dict(method=m, stage=st, strategy=s, k_from=a.n_bins, k_to=b.n_bins,
                                 delta_nrmse=b.nrmse - a.nrmse))
    save(pd.DataFrame(adjacent), out, 'adjacent_granularity')
    # Mathematical decomposition and nearest-representative lower bound.
    cols = ['oracle_mse', 'displacement_mse', 'cross_term', 'mse', 'nearest_mse']
    disc['excess'] = disc.mse - disc.nearest_mse
    disc['negative_interaction'] = (disc.cross_term < -1e-12).astype(float)
    residual = disc.mse - disc.oracle_mse - disc.displacement_mse - disc.cross_term
    if (disc.excess < -1e-12).any() or abs(residual).max() > 1e-10:
        raise RuntimeError('Decomposition/lower-bound audit failed')
    save(across_datasets(disc, ['strategy', 'stage', 'n_bins'], cols), out, 'decomposition_configuration')
    save(across_datasets(disc, ['mechanism'], cols + ['negative_interaction']), out, 'decomposition_mechanism')
    for group, name in [
        (["strategy", "stage"], "strategy"),
        (["n_bins", "stage"], "granularity"),
        (["stage"], "overall")
    ]:
        save(across_datasets(disc, group, ['nearest_mse', 'excess', 'mse']), out, 'lower_bound_' + name)
    cont = d[d.stage.eq('continuous')][C + ['method', 'nrmse']].rename(columns={'nrmse': 'continuous'})
    q = disc[disc.stage.eq('post')].merge(cont, on=C + ['method'], validate='many_to_one')
    q['floor_exceeds_continuous'] = q.nearest_mse > q.continuous ** 2 + 1e-12
    a = q.groupby('n_bins').floor_exceeds_continuous.agg(['sum', 'count', 'mean']).reset_index()
    a['percent'] = 100 * a['mean']
    save(a, out, 'floor_vs_continuous')
    matching = C + ['method', 'stage', 'n_bins']
    o = disc[disc.strategy.eq('osq')].merge(
        disc[disc.strategy.eq('uniform')],
        on=matching,
        validate='one_to_one',
        suffixes=('_osq', '_uniform')
    )
    reduced = o.oracle_mse_osq < o.oracle_mse_uniform
    atomic_json(out / "decomposition_audit.json", {"records":len(disc), "max_residual":float(abs(residual).max()),
        "below_true_bin_distortion":int((disc.mse < disc.oracle_mse - 1e-12).sum()),
        "floor_exceeds_continuous":int(q.floor_exceeds_continuous.sum()), "floor_comparisons":len(q),
        "osq_comparisons":len(o), "osq_lower_distortion":int(reduced.sum()),
        "osq_lower_distortion_higher_mse":int((reduced & (o.mse_osq > o.mse_uniform)).sum())})
    if features is not None:
        f = features.copy()
        f['collapsed'] = (f.effective_bins == 1).astype(float)
        f['has_empty'] = (f.occupied_bins < f.effective_bins).astype(float)
        occ = mean(f, ['strategy', 'n_bins'], ['effective_bins', 'occupied_bins', 'collapsed', 'has_empty'])
        modal = mean(f.drop_duplicates(C + ['strategy', 'n_bins']), ['strategy', 'n_bins'], ['modal_bin_accuracy'])
        acc = across_datasets(disc, ['strategy', 'n_bins', 'stage'], ['bin_accuracy'])
        save(
            occ.merge(modal, on=['strategy', 'n_bins']).merge(acc.pivot(index=['strategy', 'n_bins'], columns='stage', values='bin_accuracy').reset_index(), on=['strategy', 'n_bins']),
            out,
            'effective_bins_modal_recovery'
        )
    return (ds, cf)


def clipping(d, main, ds, cf, out):
    # Both repeatability and pairwise masks checked using key, not row ordering.
    matched = d[d.stage.isin(['continuous', 'post'])].merge(
        main[KEY + M + ['mask_sha256']],
        on=KEY,
        validate='one_to_one',
        suffixes=('_clip', '_main')
    )
    if not matched.mask_sha256_clip.eq(matched.mask_sha256_main).all():
        raise RuntimeError("Clipping mask mismatch")
    audit = {}
    for met in M:
        a, b = (matched[met + '_clip'], matched[met + '_main'])
        audit[met + '_max_abs_delta'] = float(abs(a - b).max())
        audit[met + '_all_within_tolerance'] = bool(np.isclose(a, b, rtol=0.002, atol=0.0002).all())
    atomic_json(out / 'clipping_consistency_audit.json', audit)
    cs = mean(d, ['dataset_id'] + G, M + ['fraction_outside_range'])
    cm = mean(cs, G, M + ['fraction_outside_range'])
    save(cs, out, 'clipping_dataset_means')
    save(cm, out, 'clipping_summary')
    save(
        across_datasets(d, ['mechanism', 'rate', 'stage', 'method', 'strategy', 'n_bins']),
        out,
        'clipping_by_missingness'
    )
    cont = ds[ds.stage.eq('continuous')].set_index(['dataset_id', 'method']).nrmse
    obs = cs[cs.stage.eq('clip_obs')].set_index(['dataset_id', 'method']).nrmse
    best = []
    for method, g in cf[cf.stage.ne("continuous")].groupby("method"):
        row = g.loc[g.nrmse.idxmin()]
        z = ds[(ds.method == method) & (ds.stage == row.stage) & (ds.strategy == row.strategy) & (ds.n_bins == row.n_bins)].set_index('dataset_id').nrmse
        v = cont.xs(method, level='method').reindex(z.index)
        w = obs.xs(method, level='method').reindex(z.index)
        best.append(dict(method=method, stage=row.stage, strategy=row.strategy, n_bins=row.n_bins,
                         nrmse=z.mean(), clip_obs=w.mean(), gain_percent=100 * (1 - z.mean() / v.mean()),
                         wins_continuous=int((z < v).sum()), wins_clip_obs=int((z < w).sum())))
    save(pd.DataFrame(best), out, 'best_configurations')
    gain = pivot_pair(cs, 'continuous', 'clip_obs', ['dataset_id', 'method', 'strategy', 'n_bins'], 'nrmse')
    save(
        gain.groupby('method').difference.agg(['mean', 'median', 'min', 'max']).reset_index(),
        out,
        'clip_gain_distribution'
    )
    # Compare identical discretization configurations vs the same-range clipping.
    comp = pivot_pair(cs, 'post', 'clip_rep', ['dataset_id', 'method', 'strategy', 'n_bins'], 'nrmse')
    save(mean(comp, ['method', 'strategy', 'n_bins'], ['difference']), out, 'post_vs_clip_rep')


def association(main, features, clip, out):
    f = features.groupby('dataset_id')[F].mean().reset_index()
    f.set_index("dataset_id").corr().to_csv(out / "descriptor_pearson.csv")
    f.set_index('dataset_id').corr(method='spearman').to_csv(out / 'descriptor_spearman.csv')
    # Absolute and relative gains use the same missingness mask as the reference.
    b = main[main.stage.eq('continuous')][C + ['method', 'nrmse']].rename(columns={'nrmse': 'continuous'})
    d = main[main.stage.ne('continuous')].merge(b, on=C + ['method'], validate='many_to_one')
    d['gain'] = d.continuous - d.nrmse
    d['relative_gain'] = 100 * d.gain / d.continuous
    if clip is not None:
        cp = clip[clip.stage.eq('clip_rep')][C + ['method', 'strategy', 'n_bins', 'nrmse']].rename(columns={'nrmse': 'clip_rep'})
        post = clip[clip.stage.eq('post')][KEY + ['nrmse']].rename(columns={'nrmse': 'post_clip'})
        d = d.merge(
            cp,
            on=C + ['method', 'strategy', 'n_bins'],
            validate='many_to_one'
        ).merge(post, on=KEY, how='left', validate='one_to_one')
        d['gain_clip'] = d.clip_rep - np.where(d.stage.eq('post'), d.post_clip, d.nrmse)
    cols = ['gain', 'relative_gain', 'continuous', 'nrmse'] + (['gain_clip'] if clip is not None else [])
    dv = mean(d, ['dataset_id'] + G, cols)
    variant = dv.merge(f, on='dataset_id', validate='many_to_one')
    rows = []
    for group, g in variant.groupby(G):
        for col in F:
            rows.append(dict(zip(G, group)) | dict(feature=col, rho=spearmanr(g[col], g.gain).statistic))
    save(pd.DataFrame(rows), out, 'configuration_associations')
    stage = mean(dv, ['dataset_id', 'method', 'stage'], cols).merge(f, on='dataset_id', validate='many_to_one')
    rows = []
    def std(x):
        return (x - x.mean(axis=0)) / x.std(axis=0)
    def partial(X, y, j):
        other = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        a = X[:, j] - other @ np.linalg.lstsq(other, X[:, j], rcond=None)[0]
        b = y - other @ np.linalg.lstsq(other, y, rcond=None)[0]
        return float(np.corrcoef(a, b)[0, 1])
    for (m, st), g in stage.groupby(["method", "stage"]):
        x = g[F].to_numpy()
        xr = rankdata(x, axis=0)
        y = g.gain.to_numpy()
        r = rankdata(y)
        ols = np.linalg.lstsq(np.column_stack([np.ones(len(x)), std(x)]), std(y), rcond=None)[0][1:]
        xo = std(g[['continuous'] + F].to_numpy())
        adj = np.linalg.lstsq(np.column_stack([np.ones(len(x)), xo]), std(g.nrmse.to_numpy()), rcond=None)[0][2:]
        for j, col in enumerate(F):
            row = dict(method=m, stage=st, feature=col, bivariate_rho=spearmanr(x[:, j], y).statistic,
                     partial_rho=partial(xr, r, j), relative_partial_rho=partial(xr, rankdata(g.relative_gain), j),
                     ols_beta=ols[j], baseline_adjusted_beta=adj[j],
                     baseline_gain_rho=spearmanr(g.continuous, g.gain).statistic)
            if clip is not None:
                row['clip_rep_partial_rho'] = partial(xr, rankdata(g.gain_clip), j)
            rows.append(row)
    save(pd.DataFrame(rows), out, 'stage_associations')
    save(stage, out, 'association_inputs')


def input_results(d, main, out):
    z = pd.concat([d[KEY + M], main[(main.seed == 42) & main.n_bins.isin([0, 10, 50])][KEY + M]], ignore_index=True)
    save(across_datasets(z, G), out, 'input_representation_configuration')
    ds = mean(z, ['dataset_id'] + G)
    save(mean(ds, ['stage', 'strategy']), out, 'input_representation_by_strategy')
    save(mean(ds, ['stage']), out, 'input_representation_overall')
    cf = mean(ds, G)
    reference = cf[cf.stage.eq('continuous')][['method', 'nrmse']].rename(columns={'nrmse': 'continuous'})
    u = cf[cf.stage.eq('pre_rep')].merge(reference, on='method', validate='many_to_one')
    u['delta_nrmse'] = u.nrmse - u.continuous
    save(u, out, 'input_vs_continuous')
    q = pivot_pair(cf, 'pre_rep_q_common', 'post', ['method', 'strategy', 'n_bins'], 'nrmse')
    save(q, out, 'input_vs_post_same_decoder')
    atomic_json(out / "input_comparisons.json", {"pre_rep_higher_nrmse":int((u.delta_nrmse > 0).sum()),
        "pre_rep_comparisons":len(u), "pre_rep_qc_higher_nrmse":int((q.difference > 0).sum()), "pre_rep_qc_comparisons":len(q)})
    pre = d[d.stage.eq('pre_rep')]
    maximum = pre.loc[pre.nrmse.idxmax()]
    save(maximum.to_frame().T, out, 'extreme_record')
    without = pre.drop(index=pre.nrmse.idxmax())
    atomic_json(out / "input_sensitivity.json", {"excluded_record_nrmse":float(maximum.nrmse),
          "pre_rep_mean":float(pre.nrmse.mean()), "excluded_mean":float(without.nrmse.mean())})


def boundary_results(d, main, out, features=None):
    m = main[(main.stage == 'continuous') & (main.method == 'mean')][C + M].assign(n_bins=0, stage='mean')
    z = pd.concat([d, m], ignore_index=True)
    save(across_datasets(z, ['stage', 'n_bins']), out, 'boundary_summary')
    counts = [x for x in d.columns if x.endswith('_cells')]
    sums = d[d.stage.eq('right')].groupby('n_bins', as_index=False)[counts].sum()
    sums['exact_tie_fraction'] = sums.exact_tie_cells / sums.missing_cells
    save(sums, out, 'boundary_ties')
    if features is not None:
        f = features.copy()
        f['contribution'] = f.left_minus_right_sq_sum / f.missing_cells
        a = f.groupby(['dataset_id', 'n_bins'], as_index=False).contribution.sum()
        save(a, out, 'boundary_feature_contributions')
        q = a[a.n_bins.isin([9, 11])].groupby('dataset_id').contribution.sum()
        atomic_json(out / "boundary_concentration.json", {"top_five_share":float(q.nlargest(5).sum() / q.sum())})


def pareto(summary, groups):
    summary = summary.copy()
    summary["nondominated"] = True
    summary["nondominated_speedup"] = True
    summary["nondominated_nmae"] = True
    for _, q in summary.groupby(groups):
        for i, row in q.iterrows():
            e = q.nrmse
            t = q.pipeline_seconds
            speed = q.geometric_mean_speedup
            summary.loc[i, 'nondominated'] = not ((e <= row.nrmse) & (t <= row.pipeline_seconds) & ((e < row.nrmse) | (t < row.pipeline_seconds))).any()
            summary.loc[i, 'nondominated_nmae'] = not ((q.nmae <= row.nmae) & (t <= row.pipeline_seconds) & ((q.nmae < row.nmae) | (t < row.pipeline_seconds))).any()
            summary.loc[i, 'nondominated_speedup'] = not ((e <= row.nrmse) & (speed >= row.geometric_mean_speedup) & ((e < row.nrmse) | (speed > row.geometric_mean_speedup))).any()
    return summary


def timing(d, out, stage):
    if stage == "timing":
        cols = G
        pair = C + ['method', 'repeat']
        cont = d[d.stage.eq('continuous')]
    elif stage == "lightgbm":
        d = d.assign(method='miceforest_lgbm')
        cols = ['method', 'configuration']
        pair = C + ['method', 'repeat']
        cont = d[d.configuration.eq('continuous')]
    else:
        cols = ['method', 'stage']
        pair = C + ['method', 'repeat']
        cont = d[d.stage.eq('continuous')]
    b = cont[pair + ['pipeline_seconds']].rename(columns={'pipeline_seconds': 'continuous_seconds'})
    x = d.merge(b, on=pair, validate='many_to_one')
    x['speedup'] = x.continuous_seconds / x.pipeline_seconds
    metrics = M + ['pipeline_seconds', 'speedup']
    if "imputer_fit_seconds" in x:
        metrics.append("imputer_fit_seconds")
    med = x.groupby(C + cols, as_index=False)[metrics].median()
    spread = x.groupby(C + cols).pipeline_seconds.quantile([0.25, 0.75]).unstack()
    spread["iqr"] = spread[.75] - spread[.25]
    med = med.merge(spread[['iqr']].reset_index(), on=C + cols, validate='one_to_one')
    med['riqr'] = med.iqr / med.pipeline_seconds
    atomic_json(out / (stage + "_variability.json"), {"median_riqr":float(med.riqr.median()),
        "fraction_riqr_above_10_percent":float((med.riqr > .1).mean())})
    med["log_speedup"] = np.log(med.speedup)
    ds = mean(
        med,
        ['dataset_id'] + cols,
        M + ['pipeline_seconds', 'log_speedup'] + ['imputer_fit_seconds'] if 'imputer_fit_seconds' in med else M + ['pipeline_seconds', 'log_speedup']
    )
    summary = mean(
        ds,
        cols,
        M + ['pipeline_seconds', 'log_speedup'] + ['imputer_fit_seconds'] if 'imputer_fit_seconds' in ds else M + ['pipeline_seconds', 'log_speedup']
    )
    summary["geometric_mean_speedup"] = np.exp(summary.log_speedup)
    rng = np.random.default_rng(20261130)
    ci = []
    for key, g in ds.groupby(cols):
        v = g.log_speedup.to_numpy()
        resampler = rng if stage == 'timing' else np.random.default_rng(42)
        boot = np.exp(v[resampler.integers(len(v), size=(10000, len(v)))].mean(axis=1))
        ci.append(dict(zip(cols, key)) | dict(ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975),
                                           wins=int((v > 0).sum())))
    summary = pareto(summary.merge(pd.DataFrame(ci), on=cols), 'method')
    reference = summary[summary.configuration == 'continuous' if stage == 'lightgbm' else summary.stage == 'continuous']
    ref = reference[['method'] + M + ['pipeline_seconds']].rename(columns={c: 'baseline_' + c for c in M + ['pipeline_seconds']})
    summary = summary.merge(ref, on='method', validate='many_to_one')
    for c in M + ["pipeline_seconds"]:
        summary[c + "_percent_change"] = 100 * (summary[c] / summary["baseline_" + c] - 1)
    save(summary, out, stage + '_summary')
    save(ds, out, stage + '_dataset_means')
    save(med, out, stage + '_condition_medians')
    by = mean(mean(med, ['dataset_id', 'rate'] + cols, ['log_speedup']), ['rate'] + cols, ['log_speedup'])
    by["geometric_mean_speedup"] = np.exp(by.log_speedup)
    save(by, out, stage + '_by_missingness_rate')
    if stage == "clipping_timing":
        q = pivot_pair(ds, 'clip_obs', 'post_uniform50', ['dataset_id', 'method'], 'nrmse')
        w = pivot_pair(ds, 'clip_obs', 'post_uniform50', ['dataset_id', 'method'], 'pipeline_seconds')
        q = q.merge(
            w[['dataset_id', 'method', 'difference']].rename(columns={'difference': 'time_difference_seconds'}),
            on=['dataset_id', 'method']
        )
        save(q, out, 'clip_timing_vs_post_by_dataset')
        save(
            q.groupby('method').agg(clip_obs_accuracy_wins=('difference', lambda v: int((v < 0).sum())), mean_time_difference_seconds=('time_difference_seconds', 'mean')).reset_index(),
            out,
            'clip_timing_vs_post'
        )
    if stage == "lightgbm":
        comparisons = []
        for bins in (10, 50):
            p = x[x.configuration.isin([f'maxbin{bins}', f'pre_uniform{bins}'])].pivot(
                index=C + ['repeat'],
                columns='configuration',
                values='pipeline_seconds'
            )
            ratio = (p[f'pre_uniform{bins}'] / p[f'maxbin{bins}']).groupby(level=C).median()
            v = np.log(ratio).groupby(level='dataset_id').mean().to_numpy()
            boot = np.exp(v[np.random.default_rng(42).integers(len(v), size=(10000, len(v)))].mean(axis=1))
            comparisons.append(dict(
                n_bins=bins,
                geometric_mean_speedup=float(np.exp(v.mean())),
                ci_low=float(np.quantile(boot, 0.025)),
                ci_high=float(np.quantile(boot, 0.975))
            ))
        save(pd.DataFrame(comparisons), out, 'lightgbm_internal_vs_external')
        dims = pd.DataFrame(design()['datasets'])
        dims['cells'] = dims.rows * dims.features
        dims = dims.sort_values(['cells', 'dataset_id'])
        dims['quartile'] = np.repeat(np.arange(1, 5), 10)
        g = ds.merge(dims[['dataset_id', 'quartile', 'cells']], on='dataset_id')
        q = mean(g, ['quartile'] + cols, ['log_speedup'])
        q["geometric_mean_speedup"] = np.exp(q.log_speedup)
        save(q, out, 'lightgbm_by_matrix_size')


def reference_descriptors(work, out):
    rows = []
    for d in design()["datasets"]:
        X, meta = dataset(work, d['dataset_id'])
        z = (X - X.mean(axis=0)) / X.std(axis=0)
        rows.append(dict(dataset_id=d["dataset_id"], dataset=meta["name"], rows=len(X), features=X.shape[1],
            mean_abs_pearson=float(np.abs(np.corrcoef(X, rowvar=False)[np.triu_indices(X.shape[1], 1)]).mean()),
            mean_abs_skewness=float(np.abs(np.mean(z ** 3, axis=0)).mean()),
            median_distinct_values=float(np.median([np.unique(col).size for col in X.T]))))
    save(pd.DataFrame(rows), out, 'reference_dataset_descriptors')


def extreme(work, out):
    c = (1471, 'MCAR', 0.5, 42)
    X, Xm, M, meta = load_condition(work, c)
    b, codes, cent, _ = k.quantizer(Xm, 42, 'uniform', 10, 'ordinal_pre')
    Z = np.full_like(Xm, np.nan)
    i, j = np.where(~M)
    Z[i, j] = cent[j, codes[i, j].astype(int)]
    jj = np.nonzero(M)[1]
    rows = []
    details = []
    for iterations in (30, 30, 30, 60, 100):
        cfg = CONFIG | {'linear_max_iter': iterations}
        pred, tm, _ = k.impute(k, 'iterative_bayes', Z, 42, cfg)
        y = pred[M]
        squared = ((y - X[M]) / X.std(axis=0)[jj]) ** 2
        lo = np.array([cent[j, :n].min() for j, n in enumerate(b.counts)])
        hi = np.array([cent[j, :n].max() for j, n in enumerate(b.counts)])
        cl = np.clip(y, lo[jj], hi[jj])
        nr = np.array([cent[jj[i], np.argmin(abs(cent[jj[i], :b.counts[jj[i]]] - v))] for i, v in enumerate(y)])
        qc = cent[jj, b.encode(pred)[M].astype(int)]
        a = dict(max_iter=iterations, n_iter=tm["n_iter"], nrmse=k.metric(y, X, M)["nrmse"],
               clip_rep_nrmse=k.metric(cl, X, M)["nrmse"], nearest_nrmse=k.metric(nr, X, M)["nrmse"],
               common_nrmse=k.metric(qc, X, M)["nrmse"], top_two_squared_error_share=float(np.sort(squared)[-2:].sum() / squared.sum()))
        rows.append(a)
        if not details:
            for j in range(X.shape[1]):
                details.append(dict(feature=j, n_missing=int(M[:, j].sum()), effective_bins=int(b.counts[j]),
                  occupied_bins=int(np.unique(codes[~M[:, j], j]).size), reference_sd=float(X[:, j].std()),
                  observed_sd=float(Xm[~M[:, j], j].std()), representative_sd=float(Z[~M[:, j], j].std()),
                  squared_error_fraction=float(squared[jj == j].sum() / squared.sum())))
    save(pd.DataFrame(rows), out, 'extreme_diagnostic')
    save(pd.DataFrame(details), out, 'extreme_feature_diagnostic')


def analyze(work, do_extreme=False):
    out = work / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    def read(stage, name="raw.csv"):
        root = work / 'runs' / stage
        if not (root / name).exists():
            return None
        if not read_json(root / "completion.json")["complete"]:
            raise RuntimeError(f"Partial {stage} results, finish the experiment before analysis")
        return pd.read_csv(root / name, float_precision='round_trip')
    if (work / "preparation.json").exists():
        reference_descriptors(work, out)
    b = read('baseline')
    if b is not None:
        baseline(b, out)
    m = read('main')
    cl = read('clipping')
    if m is not None:
        ds, cf = main_results(m, out, read('main', 'features.csv'))
        if cl is not None:
            clipping(cl, m, ds, cf, out)
        f = read('diagnostics')
        if f is not None:
            association(m, f, cl, out)
        a = read('input_representation')
        if a is not None:
            input_results(a, m, out)
        a = read('boundary')
        if a is not None:
            boundary_results(a, m, out, read('boundary', 'features.csv'))
    a = read('representatives')
    if a is not None:
        save(across_datasets(a, ['stage', 'strategy', 'n_bins', 'decoder']), out, 'representative_selection')
    for stage in ("timing", "lightgbm", "clipping_timing"):
        a = read(stage)
        if a is not None:
            timing(a, out, stage)
    if do_extreme:
        extreme(work, out)
    print("Analysis results written to", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=Path('work'))
    p.add_argument('--extreme', action='store_true', help='Re-execute optional Appendix C extreme-error diagnostic')
    a = p.parse_args()
    analyze(a.work, a.extreme)


if __name__ == "__main__":
    main()
