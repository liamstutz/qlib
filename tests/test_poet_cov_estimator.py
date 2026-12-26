import unittest

import numpy as np

from qlib.model.riskmodel import POETCovEstimator


class TestPOETCovEstimator(unittest.TestCase):
    def test_constant_asset_preserves_other_covariances(self):
        returns = np.array([[1.0, 2.0, 0.5], [-1.0, 0.0, 0.5], [2.0, 1.0, 0.5], [-2.0, -3.0, 0.5]])
        expected = np.cov(returns, rowvar=False, bias=True)
        for method in ("hard", "soft", "scad"):
            with self.subTest(method=method):
                model = POETCovEstimator(thresh=0, thresh_method=method, scale_return=False)
                actual = model.predict(returns, is_price=False)
                np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_zero_residual_variance_retains_factor_risk(self):
        # The first asset is fully explained by the leading factor.
        returns = np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        model = POETCovEstimator(num_factors=1, scale_return=False)
        actual = model.predict(returns, is_price=False)
        np.testing.assert_allclose(actual, np.diag([2.0, 0.5, 0.0]), atol=1e-12)
