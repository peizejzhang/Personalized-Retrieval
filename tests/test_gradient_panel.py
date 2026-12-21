import unittest

import numpy as np

from scripts.dpo_panel import gradient_selections


class GradientSelectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(K=2, seed=0, two_stage_users=1)
        self.owners = np.array([0, 0, 1, 1])
        self.emb = np.array([[1., 0], [1., 0], [0., 1], [0., 1]])
        self.grad = self.emb[::-1]
        self.query = np.array([[1., 0]])

    def select(self, cfg, q):
        return gradient_selections(cfg, self.owners, self.emb, self.query, self.grad, q)

    def test_shortlist(self):
        ids = self.select(self.cfg, self.query)
        for method in ["grad_user", "grad_sample"]:
            np.testing.assert_array_equal(ids[method], [2, 3])
        np.testing.assert_array_equal(ids["two_stage"], [0, 1])

    def test_insufficient_shortlist(self):
        with self.assertRaises(ValueError):
            self.select(dict(self.cfg, K=3), self.query)

    def test_invalid_query(self):
        with self.assertRaises(ValueError):
            self.select(self.cfg, self.query * np.nan)
