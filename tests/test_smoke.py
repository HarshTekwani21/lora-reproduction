import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lora import LoRALinear, param_count_lora  # noqa: E402


class TestLoRA(unittest.TestCase):
    def test_shapes(self):
        m = LoRALinear(10, 8, rank=3, seed=0)
        self.assertEqual(m.A.shape, (3, 10))
        self.assertEqual(m.B.shape, (8, 3))
        self.assertEqual(m.W0.shape, (8, 10))
        out = m.forward(np.ones((5, 10)))
        self.assertEqual(out.shape, (5, 8))

    def test_b_zero_identity_at_init(self):
        m = LoRALinear(10, 8, rank=4, seed=1)
        np.testing.assert_allclose(m.delta_W(), np.zeros((8, 10)))
        np.testing.assert_allclose(m.weight(), m.W0)
        X = np.random.default_rng(0).normal(size=(4, 10))
        np.testing.assert_allclose(m.forward(X), X @ m.W0.T)

    def test_scaling_formula(self):
        m = LoRALinear(6, 6, rank=2, alpha=8.0, seed=0)
        self.assertAlmostEqual(m.scaling, 4.0)

    def test_param_count_formula(self):
        self.assertEqual(param_count_lora(3, 10, 8), 3 * 18)
        m = LoRALinear(10, 8, rank=3, seed=0)
        self.assertEqual(m.trainable_params(), 54)

    def test_loss_decreases(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(64, 10))
        m = LoRALinear(10, 8, rank=4, seed=5)
        W_target = m.W0 + rng.normal(0, 0.3, size=(8, 10))
        y = X @ W_target.T
        losses = m.train(X, y, steps=100, lr=0.08)
        self.assertLess(losses[-1], losses[0])
        self.assertLess(losses[-1], 0.5 * losses[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
