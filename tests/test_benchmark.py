"""Small offline checks; no OpenML download or paper results required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

from imputation_benchmark import run as r
from imputation_benchmark import kernels as k
from imputation_benchmark import supplementary as s
from imputation_benchmark import analyze as a
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SKLEARN_METHODS = tuple(m for m in k.METHODS if m not in ("softimpute", "miceforest_lgbm"))


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.X = rng.normal(size=(90, 4))
        cls.X[:, 1] = cls.X[:, 0] + .3 * cls.X[:, 1]
        cls.M = rng.random(cls.X.shape) < .20
        cls.M[:, 0] = False
        cls.Xm = cls.X.copy()
        cls.Xm[cls.M] = np.nan
        cls.c = (0, "MCAR", .1, 42)
        cls.meta = {"name": "synthetic", "anchor_index": 0}
        cls.ctx = threadpool_limits(limits=1)
        cls.ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)

    def test_design(self):
        self.assertEqual(len(r.design()["datasets"]), 40)
        self.assertEqual(len(r.read_json(r.DESIGN / "mask_hashes.json")), 720)
        self.assertEqual(len(r.conditions("main"))*r.RECORDS["main"], 178560)
        self.assertEqual(len(r.conditions("baseline"))*r.RECORDS["baseline"], 19200)
        self.assertEqual(len(r.conditions("timing"))*r.RECORDS["timing"], 74880)

    def test_observed_only_quantization_and_metrics(self):
        for strategy in k.STRATEGIES:
            with self.subTest(strategy=strategy):
                b, z, rep, _ = r.quantize(self.Xm, 42, strategy, 5)
                np.testing.assert_array_equal(np.isnan(z), self.M)
                truth = self.X.copy()
                truth[self.M] += 1000  # must not enter the operator fit
                b2, z2, rep2, _ = r.quantize(self.Xm, 42, strategy, 5)
                np.testing.assert_array_equal(z, z2)
                np.testing.assert_array_equal(rep, rep2)
                y = b.round_codes(k.impute(k, "mean", z, 42, r.CONFIG)[0])[self.M]
                score = r.scores_for_assignment(b, rep, self.X, self.M, y)
                self.assertAlmostEqual(score["mse"], score["oracle_mse"] +
                                       score["displacement_mse"] + score["cross_term"], places=10)
                self.assertGreaterEqual(score["mse"] + 1e-12, score["nearest_mse"])
                if strategy == "osq":
                    self.assertAlmostEqual(score["oracle_mse"], score["nearest_mse"], places=10)
                self.assertNotEqual(score["nrmse"], r.scores_for_assignment(b, rep, truth, self.M, y)["nrmse"])

    def test_single_bin_centroid(self):
        X = self.X.copy()
        X[:, 1] = 0.0
        X[:8, 1] = 3.0
        X[self.M] = np.nan
        b, codes, centers, _ = r.quantize(X, 42, "quantile", 2)
        self.assertEqual(b.counts[1], 1)
        self.assertAlmostEqual(centers[1, 0], np.nanmean(X[:, 1]), places=12)
        self.assertNotEqual(centers[1, 0], np.nanmedian(X[:, 1]))
        reps, _, _, _ = k.representatives(b, X, codes)
        self.assertAlmostEqual(reps[0, 1, 0], np.nanmedian(X[:, 1]))
        self.assertAlmostEqual(reps[1, 1, 0], np.nanmean(X[:, 1]))

    def test_accuracy_stages(self):
        args = (self.c, self.X, self.Xm, self.M, self.meta, SKLEARN_METHODS)
        baseline, _ = r.run_baseline(*args)
        main, features = r.run_main(*args)
        clip, _ = r.run_clipping(*args)
        rep, _ = r.run_representatives(*args)
        inp, _ = r.run_input(*args)
        ties, _ = r.run_boundary(*args)
        diag, _ = r.run_diagnostics(*args)
        self.assertEqual(len(baseline), 6)
        self.assertEqual(len(main), 186)
        self.assertEqual(len(features), 45)
        self.assertEqual(len(clip), 192)
        self.assertEqual(len(rep), 24)
        self.assertEqual(len(inp), 108)
        self.assertEqual(len(ties), 43)
        self.assertEqual(len(diag), 1)
        m = pd.DataFrame(main)
        c = pd.DataFrame(clip)
        common = m[m.stage.isin(["continuous", "post"])].merge(c, on=a.KEY)
        np.testing.assert_allclose(common.nrmse_x, common.nrmse_y, rtol=1e-11, atol=1e-11)
        # Input array and mask remain unmodified.
        np.testing.assert_array_equal(np.isnan(self.Xm), self.M)

    def test_controlled_timing(self):
        for method in s.CLIP_TIMING_METHODS:
            rows = k.block(k, r.CONFIG, self.X, self.Xm, self.M, method, self.c, 1)
            self.assertEqual(len(rows), 13)
            self.assertTrue(all(x["pipeline_seconds"] > 0 for x in rows))
            z = s.clip_timing_block(k, r.CONFIG, self.X, self.Xm, self.M, self.c, method, 1)
            self.assertEqual(len(z), 3)
            self.assertTrue(all(x["pipeline_seconds"] > 0 for x in z))

    def test_exact_signed_rank_and_holm(self):
        w, p = a.exact_signed_rank(np.array([1., 2., 3., 4.]))
        self.assertEqual(w, 0)
        self.assertEqual(p, 0.125)
        w, p = a.exact_signed_rank(np.array([0., 1., 1., -2.]))
        self.assertEqual(w, 3)
        self.assertEqual(p, 1)
        self.assertEqual(a.exact_signed_rank(np.zeros(4)), (0., 1.))
        np.testing.assert_allclose(
            a.holm_adjust([.01, .04, .02]), [.03, .04, .04]
        )

    def test_pipeline_pairwise(self):
        means = pd.DataFrame({
            "continuous": np.arange(1., 9.),
            "ordinal_pre": np.arange(1., 9.) + np.arange(1., 9.) / 10,
            "post": np.arange(1., 9.) + np.arange(1., 9.) / 20,
        })
        result = a.pipeline_pairwise(means)
        self.assertEqual(result.n_datasets.tolist(), [8, 8, 8])
        self.assertEqual(result.W.tolist(), [0., 0., 0.])
        self.assertEqual(result.wins_a.tolist(), [8, 8, 0])
        self.assertEqual(result.wins_b.tolist(), [0, 0, 8])
        np.testing.assert_allclose(result.p, [2 / 2**8] * 3)
        np.testing.assert_allclose(result.p_holm, [6 / 2**8] * 3)

    def test_timing_summary(self):
        rows = []
        for did in (1, 2):
            for repeat in (1, 2, 3):
                for st, v in (("continuous", 2.), ("ordinal_pre", 1.)):
                    rows.append(dict(dataset_id=did, mechanism="MCAR", rate=.1, seed=42,
                                     method="mean", stage=st, strategy="none" if st=="continuous" else "uniform",
                                     n_bins=0 if st=="continuous" else 10, repeat=repeat,
                                     pipeline_seconds=v, nrmse=1., nmae=.5))
        with TemporaryDirectory() as d:
            a.timing(pd.DataFrame(rows), Path(d), "timing")
            p = pd.read_csv(Path(d) / "timing_summary.csv")
            self.assertAlmostEqual(p.loc[p.stage.eq("ordinal_pre"), "geometric_mean_speedup"].iloc[0], 2.)


if __name__ == "__main__":
    unittest.main()
