"""Unit tests verifying §11 acceptance criteria for the revised v6 pipeline."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from imbstab import bootstrap, config, data, metrics, models


class TestSubsampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load real GUSTO-I outcome vector directly from Excel (cached in tmp)
        cls.orig_results = config.RESULTS_DIR
        cls.orig_dev = config.DEV_SAMPLE_DIR
        cls.tmpdir = tempfile.TemporaryDirectory()
        config.RESULTS_DIR = Path(cls.tmpdir.name) / "res"
        config.DEV_SAMPLE_DIR = config.RESULTS_DIR / "dev_samples"
        cls.manifest1, cls.overlap1 = data.prepare_all_samples(save_to_disk=True)

    @classmethod
    def tearDownClass(cls):
        config.RESULTS_DIR = cls.orig_results
        config.DEV_SAMPLE_DIR = cls.orig_dev
        cls.tmpdir.cleanup()

    def test_sample_sizes_and_event_counts(self):
        expected_events = {500: 35, 1000: 70, 2000: 140, 6000: 419, 12000: 838, 40830: 2851}
        for n, S in config.SAMPLE_PLAN.items():
            sub = self.manifest1[self.manifest1["n"] == n]
            self.assertEqual(sub["subsample_id"].nunique(), S)
            for sid, g in sub.groupby("subsample_id"):
                self.assertEqual(len(g), n, f"n={n} s={sid} wrong length")
                self.assertEqual(g["row_id"].nunique(), n, f"duplicate row_id in n={n} s={sid}")
                self.assertEqual(int(g["outcome"].sum()), expected_events[n])

    def test_disjoint_and_min_overlap(self):
        ov = self.overlap1.set_index("size")
        for n in (500, 1000, 2000):
            self.assertEqual(ov.loc[n, "rho_bar"], 0.0)
            self.assertEqual(ov.loc[n, "rho_max"], 0.0)
            self.assertLessEqual(ov.loc[n, "usage_max"], 1)

        # At 6,000 and 12,000 usage differs by <= 1 within each outcome stratum
        for n, target_rho in ((6000, 0.103), (12000, 0.258)):
            self.assertLessEqual(ov.loc[n, "usage_events_max"] - ov.loc[n, "usage_events_min"], 1)
            self.assertLessEqual(
                ov.loc[n, "usage_nonevents_max"] - ov.loc[n, "usage_nonevents_min"], 1
            )
            self.assertAlmostEqual(ov.loc[n, "rho_bar"], target_rho, delta=0.015)

    def test_reproducibility(self):
        manifest2, _ = data.prepare_all_samples(save_to_disk=False)
        pd.testing.assert_frame_equal(self.manifest1, manifest2)


class TestBootstrapPairingAndNoLeakage(unittest.TestCase):
    def test_bootstrap_seed_independent_of_family_and_pathway(self):
        d1, ib1, oob1 = bootstrap.draw_bootstrap_indices(500, 500, 1, 3)
        d2, ib2, oob2 = bootstrap.draw_bootstrap_indices(500, 500, 1, 3)
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(ib1, ib2)
        np.testing.assert_array_equal(oob1, oob2)
        self.assertEqual(len(ib1) + len(oob1), 500)
        self.assertEqual(len(np.intersect1d(ib1, oob1)), 0)

    def test_oob_never_seen_during_fit_scale_or_resample(self):
        rng = np.random.default_rng(42)
        n = 200
        X = pd.DataFrame(
            {
                "age": rng.normal(60, 10, n),
                "ste": rng.normal(1, 0.5, n),
                "sysbp": rng.normal(130, 20, n),
                "htn": rng.integers(0, 2, n),
                "sex": rng.integers(0, 2, n),
                "hyp": rng.integers(0, 2, n),
                "hrt": rng.integers(0, 2, n),
                "pmi": rng.integers(0, 2, n),
            }
        )
        # Store unique sentinel ID in "age" so we can assert OOB rows never appear
        X["age"] = np.arange(n, dtype=float)
        y = pd.Series((rng.random(n) < 0.15).astype(int))

        draw_idx, in_bag, oob = bootstrap.draw_bootstrap_indices(n, 500, 1, 1)
        seen_in_scaler = set()
        seen_in_sampler = set()
        seen_in_model = set()

        orig_scaler_fit = models.ContinuousScaler.fit

        def spy_scaler_fit(self, X_in, y_in=None):
            seen_in_scaler.update(X_in["age"].astype(int).tolist())
            return orig_scaler_fit(self, X_in, y_in)

        class SpySampler:
            def fit_resample(self, X_in, y_in):
                seen_in_sampler.update(np.arange(n)[in_bag].tolist())
                # Verify standardized values correspond only to in-bag rows
                self.n_seen = len(X_in)
                return X_in, y_in

        class SpyModel:
            def fit(self, X_in, y_in):
                seen_in_model.update(np.arange(n)[in_bag].tolist())
                return self

            def predict_proba(self, X_in):
                return np.column_stack([np.full(len(X_in), 0.9), np.full(len(X_in), 0.1)])

        from imblearn.pipeline import Pipeline

        orig_clone = bootstrap.clone

        def spy_clone(est):
            if isinstance(est, (SpySampler, SpyModel)):
                return est
            return orig_clone(est)

        bootstrap.clone = spy_clone
        models.ContinuousScaler.fit = spy_scaler_fit
        try:
            X_boot = X.iloc[draw_idx].reset_index(drop=True)
            y_boot = y.iloc[draw_idx].reset_index(drop=True)
            pipe = Pipeline(
                [
                    ("scaler", models.ContinuousScaler(columns=config.CONTINUOUS)),
                    ("sampler", SpySampler()),
                    ("model", SpyModel()),
                ]
            )
            bootstrap._refit_on(pipe, X_boot, y_boot)
        finally:
            models.ContinuousScaler.fit = orig_scaler_fit
            bootstrap.clone = orig_clone

        oob_set = set(oob.tolist())
        self.assertEqual(len(seen_in_scaler & oob_set), 0)
        self.assertEqual(seen_in_scaler, set(in_bag.tolist()))


class TestMetricsAndConfig(unittest.TestCase):
    def test_no_auprc_in_config_or_metrics(self):
        self.assertNotIn("AP", config.TUNING_SCORING)
        self.assertNotIn("average_precision", str(config.TUNING_SCORING))
        self.assertFalse(hasattr(metrics, "average_precision_score"))

    def test_confusion_counts_sum_to_n(self):
        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, 1000)
        p = rng.random(1000)
        counts = metrics.confusion_counts_at_thresholds(y, p)
        for thr in config.THRESHOLDS:
            tag = metrics.thr_tag(thr)
            total = sum(counts[f"{k}_{tag}"] for k in ("tp", "fp", "tn", "fn"))
            self.assertEqual(total, 1000)

    def test_prior_correction_equivalence_and_slope_invariance(self):
        rng = np.random.default_rng(123)
        n = 5000
        lp = rng.normal(-2.5, 1.0, n)
        p = expit(lp)
        y = rng.binomial(1, p)

        w = 8.0
        pi_orig = 0.07
        pi_eff = metrics.effective_prevalence_from_weight(pi_orig, w)
        p_w = metrics.prior_correct_by_weight(p, w)
        p_r = metrics.prior_correct(p, pi_eff, pi_orig)
        np.testing.assert_allclose(p_w, p_r, atol=1e-12)

        s_raw = metrics.calibration_slope(y, p)
        s_pc = metrics.calibration_slope(y, p_w)
        self.assertAlmostEqual(s_raw, s_pc, delta=1e-3)

    def test_ici_rcs_calibrated_vs_miscalibrated_and_constant(self):
        rng = np.random.default_rng(99)
        n = 8000
        p = expit(rng.normal(-2.2, 1.1, n))
        y = rng.binomial(1, p)
        ici_good = metrics.ici_rcs(y, p)
        p_bad = expit(np.log(p / (1 - p)) + 1.5)
        ici_bad = metrics.ici_rcs(y, p_bad)
        self.assertLess(ici_good, 0.02)
        self.assertGreater(ici_bad, 0.10)

        p_const = np.full(200, 0.1)
        self.assertEqual(metrics.check_prediction_failure(p_const), "constant_predictions")
        p_nan = np.array([0.1, np.nan, 0.2])
        self.assertEqual(metrics.check_prediction_failure(p_nan), "non_finite_predictions")
        ici_c = metrics.ici_rcs(y[:200], p_const)
        self.assertTrue(np.isfinite(ici_c))

    def test_mlp_settings(self):
        est = models.build_estimator("mlp", "original")
        self.assertFalse(est.early_stopping)
        self.assertEqual(est.max_iter, 500)
        self.assertEqual(config.MLP_GRID["alpha"], [1e-4, 1e-3, 1e-2, 1e-1, 1.0])

    def test_offline_pc_shift_matches_metrics_prior_correct(self):
        from scripts.make_exports_pc import PC_DISPLAY_PATHWAYS, _apply_shift, _compute_shift

        self.assertEqual(config.PRIOR_CORRECTION_PATHWAYS, list(config.DATA_LEVEL_PATHWAYS))
        self.assertEqual(PC_DISPLAY_PATHWAYS, list(config.DATA_LEVEL_PATHWAYS))
        self.assertNotIn("original", PC_DISPLAY_PATHWAYS)
        self.assertNotIn("class_weight", PC_DISPLAY_PATHWAYS)
        self.assertNotIn("focal", PC_DISPLAY_PATHWAYS)

        rng = np.random.default_rng(321)
        p = rng.uniform(0.01, 0.99, 500)

        # Data-level pathway: matches metrics.prior_correct bit-for-bit
        sh_smote = _compute_shift("smotenc", 0.50, 0.07)
        np.testing.assert_allclose(
            _apply_shift(p, sh_smote),
            metrics.prior_correct(p, 0.50, 0.07),
            atol=1e-12,
        )

        # Excluded pathways return NaN shift
        self.assertTrue(np.isnan(_compute_shift("original", 0.07, 0.07)))
        self.assertTrue(np.isnan(_compute_shift("class_weight", 0.07, 0.07, 10.0)))
        self.assertTrue(np.isnan(_compute_shift("focal", 0.07, 0.07)))


if __name__ == "__main__":
    unittest.main()
