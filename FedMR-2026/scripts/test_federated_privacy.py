from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import unittest
import torch
from fedmr_2026.federated import FederatedCoordinator, local_update


class FederatedTests(unittest.TestCase):
    def test_payload(self):
        torch.manual_seed(42)
        server = FederatedCoordinator(7)
        x, y = torch.randn(12, 7), torch.rand(12)
        n, delta = local_update(server.model, (x, y), clip=0.01, sigma=0.)
        self.assertEqual(n, len(x))
        self.assertEqual(delta.shape, torch.nn.utils.parameters_to_vector(server.model.parameters()).shape)
        self.assertLessEqual(float(delta.norm()), 0.010001)
        _, noisy = local_update(server.model, (x, y), clip=0., sigma=0.001)
        self.assertGreater(float(noisy.norm()), 0.)

    def test_cached_aggregation(self):
        server = FederatedCoordinator(7)
        vector = torch.nn.utils.parameters_to_vector
        base = vector(server.model.parameters()).detach().clone()
        one = torch.ones_like(base)
        server.aggregate({0: (1, one), 1: (3, 3*one)})
        server.aggregate({0: (1, 5*one)})
        torch.testing.assert_close(vector(server.model.parameters()), base+6)


if __name__ == "__main__":
    unittest.main()
