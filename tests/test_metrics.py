import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.linear_baseline import fit
from scripts.policy_loglik import load_scores


class MetricTests(unittest.TestCase):
    def test_policy_recovered_from_both_formats(self):
        rng = np.random.default_rng(0)
        ref, policy = rng.normal(-300, 50, (2, 4, 8))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            np.save(tmp / "ref.npy", ref)
            np.save(tmp / "own_test_reward.npy", 0.1 * (policy - ref))
            args = SimpleNamespace(rewards=tmp, reference=tmp / "ref.npy", user=100, panel=None)
            np.testing.assert_allclose(load_scores(args, 0.1)[0][100, "own"], policy)
            panel = tmp / "panel"
            panel.mkdir()
            np.save(panel / "reference.npy", ref)
            np.save(panel / "101_grad_user.npy", policy)
            args = SimpleNamespace(rewards=None, reference=None, user=100, panel=[panel])
            scores, reference = load_scores(args, 0.1)
            self.assertEqual(list(scores), [(101, "grad_user")])
            np.testing.assert_array_equal(reference[101], ref)

    def test_fit_recovers_direction_and_respects_prior(self):
        rng = np.random.default_rng(1)
        truth = np.array([1.0, -2.0, 0.5])
        x = rng.normal(size=(2000, 3))
        x *= np.sign(x @ truth)[:, None]
        w = fit(x, 1.0)
        self.assertGreater(w @ truth / np.linalg.norm(w) / np.linalg.norm(truth), 0.99)
        np.testing.assert_allclose(fit(x, 1e-9, truth), truth, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
