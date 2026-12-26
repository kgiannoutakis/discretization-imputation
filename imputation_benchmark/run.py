"""Run benchmark experiments and write their outputs to --work."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import kernels as k
from . import supplementary as s
from .descriptors import describe

DESIGN = Path(__file__).resolve().parents[1] / "design"
CONFIG = {
    "min_rows": 150, "max_rows": 2500, "max_features": 100,
    "min_features": 3, "min_unique": 6, "min_observed": .7,
    "linear_max_iter": 30, "tol": .001, "nearest_features": 0,
    "lgbm_rounds": 3, "lgbm_trees": 40,
}
MAIN_K = (2, 5, 10, 20, 50)
CONDITION = ["dataset_id", "mechanism", "rate", "seed"]
TIMING_STAGES = {"timing", "lightgbm", "clipping_timing"}
ACCURACY_STAGES = {"baseline", "main", "clipping", "representatives",
                   "input_representation", "boundary", "diagnostics"}
ALL_STAGES = tuple(sorted(ACCURACY_STAGES | TIMING_STAGES))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def atomic_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    os.replace(temp, path)


def design():
    return read_json(DESIGN / "experiment.json")


def mask_id(c):
    did, mechanism, rate, seed = c
    return f"{did}|{mechanism}|{round(rate*1e6)}|{seed}"


def mask_file(work, c):
    return work / "masks" / (mask_id(c).replace("|", "_") + ".npz")


def conditions(stage):
    d = design()
    ids = sorted(x["dataset_id"] for x in d["datasets"])
    if stage in ("prepare", "baseline"):
        rates, seeds = d["baseline_rates"], d["baseline_seeds"]
    elif stage in TIMING_STAGES or stage == "input_representation":
        rates, seeds = d["main_rates"], [d["timing_seed"]]
    else:
        rates, seeds = d["main_rates"], d["main_seeds"]
    return list(itertools.product(ids, k.MECHANISMS, rates, seeds))


def dataset(work, did):
    p = work / "data" / f"{did}.npz"
    meta = read_json(p.with_suffix(".json"))
    with np.load(p, allow_pickle=False) as dat:
        X = dat["X"]
    if k.sha_array(X) != meta["sha256"]:
        raise RuntimeError(f"Dataset {did}: file integrity mismatch")
    return X, meta


def prepare(work, allow_mismatch=False):
    """Regenerate public OpenML matrices and deterministic missingness masks."""
    from importlib import import_module
    import_module("pyampute.ampute")
    d = design()
    hashes = read_json(DESIGN / "mask_hashes.json")
    mismatches = []
    for spec in d["datasets"]:
        did = spec["dataset_id"]
        p = work / "data" / f"{did}.npz"
        if p.exists():
            X, meta = dataset(work, did)
        else:
            name, frame = k.get_data(did)
            if frame.shape[0] > 250000 or frame.shape[1] > 1000:
                raise RuntimeError(f"Dataset {did}: source exceeds the configured dimension limits")
            X, meta = k.prepare(frame, did, CONFIG)
            meta["name"] = name
            if (X.shape != (spec["rows"], spec["features"])
                    or meta["sha256"] != spec["data_sha"]):
                if not allow_mismatch:
                    raise RuntimeError(f"Dataset {did}: matrix fingerprint mismatch; verify the dataset version and package versions.")
            atomic_npz(p, X=X)
            atomic_json(p.with_suffix(".json"), meta)
        if X.shape != (spec["rows"], spec["features"]) or meta["sha256"] != spec["data_sha"]:
            mismatches.append(f"dataset {did}")
            if not allow_mismatch:
                raise RuntimeError(f"Dataset {did}: matrix fingerprint mismatch")
        anchor = meta["anchor_index"]
        for c in (x for x in conditions("prepare") if x[0] == did):
            mpath = mask_file(work, c)
            if mpath.exists():
                with np.load(mpath, allow_pickle=False) as f:
                    M = f["mask"]
                info = read_json(mpath.with_suffix(".json"))
            else:
                M, info = k.sample_mask(X, anchor, *c, return_info=True)
                info.update(mask_sha256=k.sha_array(M))
                atomic_npz(mpath, mask=M)
                atomic_json(mpath.with_suffix(".json"), info)
            validate_mask(X, M, anchor, c, info)
            expected = hashes.get(mask_id(c))
            if expected is not None and k.sha_array(M) != expected:
                mismatches.append(mask_id(c))
                if not allow_mismatch:
                    raise RuntimeError(f"Mask {c}: mask fingerprint mismatch")
        print(f"Prepared dataset {did} ({X.shape[0]} x {X.shape[1]}), 60 masks", flush=True)
    atomic_json(work / "preparation.json", {
        "datasets": len(d["datasets"]), "masks": len(conditions("prepare")),
        "reference_mask_hashes": len(hashes), "fingerprint_mismatches": mismatches,
        "environment": k.version_info(), "settings": CONFIG,
    })


def validate_mask(X, M, anchor, c, info):
    if (M.shape != X.shape or M.dtype != np.dtype(bool) or not M.any()
            or M[:, anchor].any() or np.any((~M).sum(axis=0) < 10)):
        raise RuntimeError(f"Invalid mask {c}")
    if k.sha_array(M) != info["mask_sha256"]:
        raise RuntimeError(f"Mask integrity failure {c}")
    realized = M.sum() / (X.shape[0] * (X.shape[1] - 1))
    tolerance = .02 + 6 * np.sqrt(max(c[2] * (1 - c[2]), .0001) / (X.shape[0] * (X.shape[1] - 1)))
    if abs(realized - c[2]) > tolerance + 1e-12:
        raise RuntimeError(f"Mask outside tolerance {c}")


def load_condition(work, c):
    X, meta = dataset(work, c[0])
    path = mask_file(work, c)
    with np.load(path, allow_pickle=False) as f:
        M = f["mask"]
    validate_mask(X, M, meta["anchor_index"], c, read_json(path.with_suffix(".json")))
    Xm = X.copy()
    Xm[M] = np.nan
    return X, Xm, M, meta


def metadata(c, M, **kwargs):
    return dict(zip(CONDITION, c)) | {"mask_sha256": k.sha_array(M), "missing_cells": int(M.sum())} | kwargs


def scores_for_assignment(b, cent, X, M, labels):
    j = np.nonzero(M)[1]
    truth = b.encode(X)[M].astype(np.int32)
    eligible = b.counts[j] >= 2
    # A single-bin configuration has no defined bin recovery accuracy.
    z = k.score_decoder(cent, truth, labels, X[M], j, X.std(axis=0)[j],
                        eligible if eligible.any() else np.ones(len(j), dtype=bool))
    if not eligible.any():
        z["bin_accuracy"] = None
    if isinstance(b, k.Quantizer):
        k.check(z["oracle_mse"], z["nearest_mse"], "OSQ nearest-representative equality")
    return z | {"evaluated_cells": int(eligible.sum()), "effective_bins_mean": float(np.mean(b.counts)),
                "collapsed_features": int(np.sum(b.counts == 1))}


def quantize(Xm, seed, strategy, bins):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return k.quantizer(Xm, seed, strategy, bins, "ordinal_pre")


def occupancy(b, codes, X, M):
    truth = b.encode(X)[M].astype(int)
    j = np.nonzero(M)[1]
    eligible = b.counts[j] >= 2
    counts = [np.bincount(codes[np.isfinite(codes[:, f]), f].astype(int), minlength=n)
              for f, n in enumerate(b.counts)]
    modal = np.array([a.argmax() for a in counts])
    # The fully observed feature is excluded from effective/occupied statistics.
    # Caller supplies explicit anchor separately for detailed output.
    return counts, (float(np.mean(modal[j[eligible]] == truth[eligible])) if eligible.any() else None)


def run_baseline(c, X, Xm, M, meta, methods):
    rows = []
    for method in methods:
        pred, _, _ = k.impute(k, method, Xm, c[3], CONFIG)
        rows.append(metadata(c, M, method=method, dataset=meta["name"],
            stage="continuous", strategy="none", n_bins=0,
            realized_target_missing_rate=float(M.sum() / (X.shape[0] * (X.shape[1] - 1))),
            **k.metric(pred[M], X, M)))
    return rows, []


def run_main(c, X, Xm, M, meta, methods):
    rows = []
    features = []
    q = {}
    for strategy, bins in itertools.product(k.STRATEGIES, MAIN_K):
        b, codes, centers, _ = quantize(Xm, c[3], strategy, bins)
        q[strategy, bins] = b, codes, centers
        counts, majority = occupancy(b, codes, X, M)
        for j, count in enumerate(counts):
            if j != meta["anchor_index"]:
                features.append(metadata(c, M, strategy=strategy, n_bins=bins,
                    feature=j, effective_bins=int(b.counts[j]), occupied_bins=int(np.count_nonzero(count)),
                    modal_bin_accuracy=majority))
    for method in methods:
        cp, _, _ = k.impute(k, method, Xm, c[3], CONFIG)
        score = k.metric(cp[M], X, M)
        base = metadata(c, M, method=method)
        rows.append(base | dict(stage="continuous", strategy="none", n_bins=0, **score, mse=score["nrmse"] ** 2))
        for (strategy, bins), (b, codes, centers) in q.items():
            pre, _, _ = k.impute(k, method, codes, c[3], CONFIG)
            for stage, lab in (("ordinal_pre", b.round_codes(pre)[M]),
                              ("post", b.encode(cp)[M].astype(np.int32))):
                rows.append(base | dict(stage=stage, strategy=strategy, n_bins=bins,
                    **scores_for_assignment(b, centers, X, M, lab)))
    return rows, features


def run_clipping(c, X, Xm, M, meta, methods):
    q = s.prepare_clipping(Xm, c[3])
    rows = []
    for method in methods:
        pred, _, _ = k.impute(k, method, Xm, c[3], CONFIG)
        rows.extend(s.evaluate_clipping(X, Xm, M, pred, c, method, q))
    return rows, []


def run_representatives(c, X, Xm, M, meta, methods):
    rows = []
    selected = [m for m in methods if m in ("iterative_elasticnet", "miceforest_lgbm")]
    preds = {m: k.impute(k, m, Xm, c[3], CONFIG)[0] for m in selected}
    for strategy, bins in itertools.product(("uniform", "quantile"), (5, 10)):
        b, codes, _, _ = quantize(Xm, c[3], strategy, bins)
        reps, _, _, _ = k.representatives(b, Xm, codes)
        for method in selected:
            pred, _, _ = k.impute(k, method, codes, c[3], CONFIG)
            for stage, labs in (("ordinal_pre", b.round_codes(pred)[M]),
                               ("post", b.encode(preds[method])[M].astype(int))):
                for decoder, cent in zip(("midpoint", "centroid", "median"), reps):
                    rows.append(metadata(c, M, method=method, stage=stage, strategy=strategy,
                        n_bins=bins, decoder=decoder, **scores_for_assignment(b, cent, X, M, labs)))
    return rows, []


def run_input(c, X, Xm, M, meta, methods):
    rows = []
    for strategy, bins in itertools.product(k.STRATEGIES, (10, 50)):
        prepared = s.prepare_rep_input(Xm, c[3], strategy, bins)
        for method in methods:
            rows.extend(s.evaluate_rep_input(k, CONFIG, X, Xm, M, c, method, strategy, bins, prepared))
    return rows, []


def run_boundary(c, X, Xm, M, meta, methods):
    pred, _, _ = k.impute(k, "median", Xm, c[3], CONFIG)
    rows = [metadata(c, M, n_bins=0, stage="continuous", **k.metric(pred[M], X, M))]
    feat = []
    js = np.nonzero(M)[1]
    for bins in s.TIE_KS:
        raw = s.evaluate_ties(X, Xm, M, pred, bins, c[3], verify=True)
        for item in raw:
            rows.append(metadata(c, M) | item)
        # Nearest-representative control with the same discretization operators.
        b, _, cent, _ = quantize(Xm, c[3], "quantile", bins)
        y = pred[M]
        nearest = np.empty(len(y))
        right = b.encode(pred)[M].astype(int)
        for j, n in enumerate(b.counts):
            cell = js == j
            if not cell.any():
                continue
            r = cent[j, :n]
            nearest[cell] = r[np.argmin(abs(y[cell, None] - r), axis=1)]
            if bins not in (9, 10, 11):
                continue
            edges = b.models[j].bin_edges_[0][1:-1] if b.models[j] is not None else np.empty(0)
            left = np.searchsorted(edges, y[cell], side="left")
            sd = X[:, j].std()
            true = X[M[:, j], j]
            q = np.sum(((r[left] - true) / sd) ** 2 - ((r[right[cell]] - true) / sd) ** 2)
            v = Xm[~M[:, j], j]
            feat.append(metadata(c, M, n_bins=bins, feature=j, n_missing=int(cell.sum()),
                exact_tie=bool(np.any(left != right[cell])), left_minus_right_sq_sum=float(q),
                normalized_contribution=float(q / M.sum()), observed_mean=float(v.mean()),
                median_prediction=float(y[cell][0])))
        rows.append(metadata(c, M, n_bins=bins, stage="nearest", **k.metric(nearest, X, M)))
    return rows, feat


def run_diagnostics(c, X, Xm, M, meta, methods):
    return [metadata(c, M, **describe(X, M, meta["anchor_index"]))], []


def run_timing(c, X, Xm, M, meta, methods, session):
    rows = []
    for repeat in range(1, 4):
        order = np.random.default_rng(np.random.SeedSequence(
            [k.ORDER_SEED, c[0], k.MECHANISMS.index(c[1]), round(c[2] * 1e6), c[3], repeat])).permutation(len(methods))
        for j in order:
            rows.extend(k.block(k, CONFIG, X, Xm, M, methods[j], c, repeat, session=session))
    return rows, []


def run_lightgbm(c, X, Xm, M, meta, methods, session):
    rows = []
    for repeat in range(1, 4):
        order = np.random.default_rng(np.random.SeedSequence(
            [20261210, c[0], ['MAR', 'MCAR', 'MNAR'].index(c[1]), round(c[2] * 1e6), c[3], repeat])).permutation(len(s.V))
        for j in order:
            rows.append(s.fit_lightgbm(k, CONFIG, X, Xm, M, c, repeat, s.V[j]) | {"session": session})
    return rows, []


def run_clip_timing(c, X, Xm, M, meta, methods, session):
    rows = []
    rng = np.random.default_rng(np.random.SeedSequence([42, c[0], round(c[2] * 1e6), c[3]]))
    for repeat in range(1, 4):
        for method in rng.permutation(s.CLIP_TIMING_METHODS):
            rows.extend(r | {"session":session} for r in s.clip_timing_block(k, CONFIG, X, Xm, M, c, method, repeat))
    return rows, []


STAGE_FN = {"baseline":run_baseline, "main":run_main, "clipping":run_clipping,
            "representatives":run_representatives, "input_representation":run_input,
            "boundary":run_boundary, "diagnostics":run_diagnostics, "timing":run_timing,
            "lightgbm":run_lightgbm, "clipping_timing":run_clip_timing}
RECORDS = {"baseline":8, "main":248, "clipping":256, "representatives":48,
           "input_representation":144, "boundary":43, "diagnostics":1,
           "timing":312, "lightgbm":15, "clipping_timing":18}


def warm_up(stage):
    if stage == "timing":
        k.warmup(k, CONFIG, k.METHODS)
    elif stage in TIMING_STAGES:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(90, 5))
        M = rng.random(X.shape) < .2
        M[:, 0] = False
        Xm = X.copy()
        Xm[M] = np.nan
        if stage == "lightgbm":
            for v in s.V:
                s.fit_lightgbm(k, CONFIG, X, Xm, M, (0, "MCAR", .1, 42), 0, v)
        else:
            for m in s.CLIP_TIMING_METHODS:
                s.clip_timing_block(k, CONFIG, X, Xm, M, (0, "MCAR", .1, 42), m, 0)


def execute(stage, work, limit=None):
    prep = read_json(work / "preparation.json")
    if prep["settings"] != CONFIG:
        raise RuntimeError("Preparation settings differ")
    out = work / "runs" / stage
    timed = stage in TIMING_STAGES
    # Keep timing measurements from separate sessions separate.
    if timed and (out / "manifest.json").exists():
        raise RuntimeError("Timing session already exists; use a different work directory for a new session.")
    out.mkdir(parents=True, exist_ok=True)
    if stage not in ("diagnostics", "boundary"):
        k.check_dependencies(k.METHODS if stage not in ("lightgbm", "clipping_timing", "representatives")
                             else (("miceforest_lgbm",) if stage == "lightgbm"
                                   else ("iterative_elasticnet", "miceforest_lgbm") if stage == "representatives"
                                   else s.CLIP_TIMING_METHODS))
    plan = conditions(stage)
    plan_fingerprint = k.sha_bytes(json.dumps(plan).encode())
    manifest = {"stage":stage, "settings":CONFIG, "design_sha256":plan_fingerprint,
              "preparation_sha256":k.sha_bytes((work / "preparation.json").read_bytes()),
              "code_sha256": k.sha_bytes(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))),
              "environment":k.version_info(), "platform":platform.platform()}
    if not timed and (out / "manifest.json").exists() and read_json(out / "manifest.json") != manifest:
        raise RuntimeError("Execution settings, source, code or environment changed; use a different stage directory.")
    atomic_json(out / "manifest.json", manifest)
    session = str(time.time_ns())
    if timed:
        warm_up(stage)
        if stage == "timing":
            rng = np.random.default_rng(k.ORDER_SEED)
            plan = [plan[i] for i in rng.permutation(len(plan))]
        elif stage == "lightgbm":
            rng = np.random.default_rng(20261210)
            plan = [plan[i] for i in rng.permutation(len(plan))]
    for i, c in enumerate(plan[:limit] if limit is not None else plan, 1):
        p = out / "blocks" / (mask_id(c).replace("|", "_") + ".csv")
        f = out / "features" / p.name
        if p.exists():
            checkpoint = pd.read_csv(p)
            if len(checkpoint) != RECORDS[stage]:
                raise RuntimeError(f"Invalid checkpoint {p}")
            if stage in ("main", "boundary") and not f.exists():
                raise RuntimeError(f"Missing feature checkpoint for {p}; rerun stage after removing this incomplete block")
            continue
        X, Xm, M, meta = load_condition(work, c)
        fn = STAGE_FN[stage]
        args = (c, X, Xm, M, meta, k.METHODS)
        rows, features = fn(*args, session) if timed else fn(*args)
        if len(rows) != RECORDS[stage]:
            raise RuntimeError(f"Unexpected record count {stage} {c}: {len(rows)}")
        if features:
            atomic_csv(f, features)
        atomic_csv(p, rows)
        print(f"{stage} {i}/{len(plan)} {c}: {len(rows)} records", flush=True)
    blocks = sorted((out / "blocks").glob("*.csv"))
    raw = pd.concat([pd.read_csv(p) for p in blocks], ignore_index=True) if blocks else pd.DataFrame()
    atomic_csv(out / "raw.csv", raw)
    ffiles = sorted((out / "features").glob("*.csv"))
    if ffiles:
        atomic_csv(out / "features.csv", pd.concat([pd.read_csv(f) for f in ffiles], ignore_index=True))
    atomic_json(out / "completion.json", {"conditions":len(blocks), "expected_conditions":len(plan),
        "records":len(raw), "expected_records":len(plan) * RECORDS[stage], "complete":len(blocks) == len(plan)})
    print(f"{stage}: {len(raw)}/{len(plan)*RECORDS[stage]} records", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "all_accuracy", "all_timing", *ALL_STAGES))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--limit-conditions", type=int, help="Partial smoke run only; not a paper result")
    parser.add_argument("--allow-fingerprint-mismatch", action="store_true", help="Permit a changed data/environment run; recorded as non-identical")
    a = parser.parse_args()
    if a.limit_conditions is not None and a.limit_conditions < 1:
        parser.error("--limit-conditions must be positive")
    a.work.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if a.stage == "prepare":
            prepare(a.work, a.allow_fingerprint_mismatch)
        else:
            stages = (("baseline", "main", "clipping", "representatives", "input_representation", "boundary", "diagnostics")
                    if a.stage == "all_accuracy" else ("timing", "lightgbm", "clipping_timing")
                    if a.stage == "all_timing" else (a.stage,))
            for stage in stages:
                execute(stage, a.work, a.limit_conditions)


if __name__ == "__main__":
    main()
