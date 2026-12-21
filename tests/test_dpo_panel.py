import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.analyze_dpo_panel import compare, diversity
from scripts.dpo_panel import score


class PanelTests(unittest.TestCase):
    def test_resume_only_missing_block(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.npy"
            initial = np.zeros((17, 8))
            initial[-1] = np.nan
            np.save(path, initial)
            with patch("scripts.dpo_panel.score_responses", return_value=np.ones((1, 8))) as run:
                result = score({}, None, None, list(range(17)), path, False)
                run.assert_called_once_with({}, None, None, [16], use_adapter=False)
                np.testing.assert_array_equal(result[:-1], 0)
                np.testing.assert_array_equal(result[-1], 1)
                np.testing.assert_array_equal(np.load(path), result)

    def test_nonfinite_not_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.npy"
            with patch("scripts.dpo_panel.score_responses", return_value=np.full((1, 8), np.inf)):
                with self.assertRaises(ValueError):
                    score({}, None, None, [0], path, True)
                self.assertFalse(path.exists())

    def test_rank_reversals_and_ties(self):
        rows = [dict(agreement=x, accuracy=y) for x, y in [(0, 1), (1, 1), (2, 0)]]
        result = compare(rows)
        self.assertEqual(result["discordant"], 2)
        self.assertEqual(result["tied"], 1)
        self.assertLess(result["spearman"], 0)
        self.assertIsNone(compare(rows[:2])["spearman"])

    def test_diversity(self):
        v = np.array([[1., 0], [2., 0], [0, 1.]])
        result = diversity(v, [1, 1, 2])
        self.assertAlmostEqual(result["mean_pairwise_cosine"], 1/3)
        self.assertAlmostEqual(result["effective_users"], 9/5)
        self.assertEqual(result["source_users"], 2)
