from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from plr.represent import grad_records
from scripts.gradient_cost import compare, cosine, plan
from scripts.cost_selection import ranking_delta


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([0.7, -0.25, 1.1]))
        self.calls = 0

    def disable_adapter(self):
        self.calls += 1
        return nullcontext()


class CostTests(TestCase):
    def test_direction_and_reference_calls(self):
        model = Toy()
        cfg = dict(seed=3, proj_dim=16, proj_chunk=3, proj_batch=2, beta=0.1)
        rows = [dict(prompt=i, chosen=1, rejected=0) for i in range(3)]

        def logprob(m, i, *_):
            if not torch.is_grad_enabled():
                return torch.zeros(2)
            return torch.stack([m.w[i], m.w[(i+1) % 3]])

        with patch("plr.represent.Encoder") as enc, patch("plr.represent.seq_logprob", logprob):
            enc.return_value.batch.side_effect = lambda pairs: (pairs[0][0], None, None)
            full, _ = grad_records(cfg, model, None, rows, {}, log=lambda *_: None)
            self.assertEqual(model.calls, 3)
            fast, _ = grad_records(cfg, model, None, rows, {}, log=lambda *_: None, pool_direction=True)
            self.assertEqual(model.calls, 3)
        np.testing.assert_allclose(cosine(full, fast), 1, atol=1e-6)
        self.assertFalse(np.allclose(full.mean(0), fast.mean(0)))
        np.testing.assert_allclose(cosine(full, -fast), -1, atol=1e-6)

    def test_cache_reuse_and_global_ids(self):
        pool = [dict(user=i % 2) for i in range(4)]
        v = np.array([[0., 1], [1., 0], [0., 1], [1., 0]])
        qs = np.array([[1., 0], [1., 0], [0., 1]])
        groups = list(plan(pool, v, qs, [1, 1, 1], 1))
        self.assertEqual([list(new) for _, new in groups], [[1, 3], [], [0, 2]])
        ids = groups[0][0]
        result = compare(ids, v[ids], qs[:1], 2, [3, 1])
        self.assertEqual(result["overlap"], 2)
        self.assertFalse(result["same_order"])


    def test_boundary_swap(self):
        full = np.array([[1., 0], [0.001, 1], [0., 1]])
        change = full.copy()
        change[2, 0] = 0.002
        info = ranking_delta(np.array([2, 5, 8]), full, change, full[:1], [2, 5], [2, 8])
        self.assertEqual(info["replaced"], 1)
        self.assertLess(info["furthest_swap_from_cutoff"], 0.0011)
        self.assertLess(info["max_abs_delta"], 0.0021)

    def test_review_rejects_outlier_swaps(self):
        from scripts.cost_selection import reviewed_boundary_case
        self.assertTrue(reviewed_boundary_case(dict(large_swaps=0, furthest_swap_from_cutoff=0.0004)))
        self.assertFalse(reviewed_boundary_case(dict(large_swaps=1, furthest_swap_from_cutoff=0.0004)))
        self.assertFalse(reviewed_boundary_case(dict(large_swaps=0, furthest_swap_from_cutoff=0.02)))
