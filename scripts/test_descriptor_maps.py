#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "rgsafemath>=0.9", "matplotlib>=3.8"]
# ///
"""Regression checks for the geometry and field used in the minima comparisons."""

import unittest

import numpy as np

from occ_book_soap import pairwise_l2
from occ_book_soap_chi import stress_asinh
from occ_book_struct_twoscale import energy_grid


class DescriptorMaps(unittest.TestCase):
    def test_pairwise_distances_with_a_shared_offset(self):
        expected = np.array([[0, 3, 5], [3, 0, 4], [5, 4, 0]], dtype=float)
        for scale in (1e-200, 1, 1e200):
            desc = np.array([[0, 0], [3, 0], [3, 4]]) * scale
            table = np.column_stack((np.full(3, 1e250), desc))
            np.testing.assert_allclose(pairwise_l2(table) / scale, expected, atol=0, rtol=2e-15)
            self.assertAlmostEqual(stress_asinh(desc, expected * scale, scale), 0.0, places=27)
        self.assertEqual(pairwise_l2(np.empty((0, 24))).shape, (0, 0))

    def test_grid_uses_the_lower_energy_at_a_repeated_site(self):
        xy = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=float)
        gx, gy, z = energy_grid(xy, np.array([-6, -10, -9, -8]), ngrid=33, sigma=0)
        xx, yy = np.meshgrid(gx, gy)
        inside = (xx > 0) & (yy > 0) & (xx + yy < 1)
        self.assertGreater(inside.sum(), 100)
        np.testing.assert_allclose(z[inside], (xx + 2 * yy)[inside], atol=1e-14, rtol=0)
        self.assertTrue(np.isnan(z[xx + yy > 1.1]).all())


if __name__ == "__main__":
    unittest.main()
