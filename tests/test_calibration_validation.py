"""Unit tests using synthetic shots; no training or real data needed."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sklearn.metrics import log_loss, brier_score_loss
from src.validation.calibration_validation import (
    checked_arrays, reliability_bins, calibration_metrics,
    match_resamples, paired_intervals, reliability_plot,
)

class CalibrationTests(unittest.TestCase):
    def test_invalid_inputs(self):
        for y,p in [([],[]), ([1],[.1,.2]), ([2],[.3]),
                    ([0],[np.nan]), ([1],[np.inf]), ([0],[-.1]),
                    ([1],[1.1]), ([[1]],[[.5]])]:
            with self.subTest(y=y,p=p), self.assertRaises(ValueError):
                checked_arrays(y,p)

    def test_perfect_predictions(self):
        m = calibration_metrics([0,1],[0,1])
        self.assertAlmostEqual(m["brier"],0)
        self.assertAlmostEqual(m["ece"],0)
        self.assertAlmostEqual(m["auc"],1)
        self.assertTrue(np.isfinite(m["log_loss"]))

    def test_constant_calibration(self):
        for goals in (10,20,30):
            with self.subTest(goals=goals):
                y = np.r_[np.ones(goals),np.zeros(100-goals)]
                m = calibration_metrics(y,np.full(100,.2))
                self.assertAlmostEqual(m["ece"],abs(.2-goals/100))
                self.assertAlmostEqual(m["bias"],.2-goals/100)
                self.assertTrue(np.isnan(m["slope"]))
                self.assertTrue(np.isnan(m["intercept"]))
                self.assertAlmostEqual(m["auc"],.5)
                if goals == 20:
                    self.assertAlmostEqual(m["calibration_in_large"],0)
                else:
                    self.assertEqual(np.sign(m["calibration_in_large"]),np.sign(goals/100-.2))

    def test_reference_metrics(self):
        y = [0,1,0,1,1,0]
        p = [.1,.7,.4,.8,.65,.2]
        m = calibration_metrics(y,p)
        self.assertAlmostEqual(m["log_loss"],log_loss(y,p))
        self.assertAlmostEqual(m["brier"],brier_score_loss(y,p))

    def test_known_calibration_slope(self):
        y = np.r_[np.ones(20),np.zeros(80),np.ones(80),np.zeros(20)]
        p = np.repeat([.2,.8],100)
        m = calibration_metrics(y,p)
        self.assertAlmostEqual(m["slope"],1,places=3)
        self.assertAlmostEqual(m["intercept"],0,places=3)
        self.assertAlmostEqual(m["ece"],0)

    def test_single_class(self):
        for label in (0,1):
            m = calibration_metrics([label]*4,[.1,.2,.3,.4])
            for key in ("auc","slope","intercept","calibration_in_large"):
                self.assertTrue(np.isnan(m[key]))
            self.assertTrue(np.isfinite(m["brier"]))

    def test_tied_bins(self):
        g = reliability_bins([0,1,0,1,0,1],[.1,.1,.1,.9,.9,.9])
        self.assertEqual(g.n.sum(),6)
        self.assertEqual(len(g),2)
        self.assertEqual(len(reliability_bins([0,1],[.5,.5])),1)
        with self.assertRaises(ValueError):
            reliability_bins([0],[.5],0)

class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.y = np.tile([0,1,0,1],8)
        self.p = np.tile([.2,.7,.3,.8],8)
        self.matches = np.repeat(np.arange(8),4)

    def test_reproducible_whole_matches(self):
        a = list(match_resamples(self.matches,12,7))
        b = list(match_resamples(self.matches,12,7))
        for i,j in zip(a,b):
            np.testing.assert_array_equal(i,j)
            counts = np.bincount(i,minlength=len(self.y)).reshape(-1,4)
            self.assertTrue((counts == counts[:, :1]).all())

    def test_invalid_matches(self):
        for ids,n in [([1,1],10),([1,np.nan],10),([1,2],0),([],10)]:
            with self.assertRaises(ValueError):
                list(match_resamples(ids,n))
        with self.assertRaises(ValueError):
            paired_intervals(self.y,self.p,self.p,[1,2],10)

    def test_identical_models(self):
        t = paired_intervals(self.y,self.p,self.p,self.matches,10)
        for key in ("difference","ci_low","ci_high"):
            np.testing.assert_allclose(t[key],0,atol=1e-12)

    def test_improved_brier(self):
        better = np.where(self.y==1,.9,.1)
        t = paired_intervals(self.y,self.p,better,self.matches,10).set_index("metric")
        self.assertLess(t.loc["brier","difference"],0)
        self.assertLess(t.loc["brier","ci_high"],0)

    def test_plot_creation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"plot.png"
            reliability_plot(self.y,{"model":self.p},self.matches,path,10)
            self.assertGreater(path.stat().st_size,0)

if __name__ == "__main__":
    unittest.main()
