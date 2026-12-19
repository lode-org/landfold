#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "rgsafemath>=0.9", "matplotlib>=3.8"]
# ///
"""Check the LJ38 comparison helpers against the course data and analytic cases."""

import unittest

import numpy as np

import lj38_fields as fields
from lj38_refs import ROOT


class ComparisonFields(unittest.TestCase):
    def test_fingerprints_and_frame_order(self):
        reference = np.loadtxt(ROOT / "lj38_refs.cv")
        for row, name in enumerate(("lj38_fcc.xyz", "lj38_ico.xyz")):
            np.testing.assert_allclose(fields.cn_vector(ROOT / name), reference[row], rtol=1e-6)
        frames = fields.load_ts_cv(ROOT / "ts.all")
        self.assertEqual(frames.shape, (3451, 10))
        np.testing.assert_array_equal(frames, np.loadtxt(ROOT / "ts.all")[:, 2:12])

    def test_neighbour_mean_is_independent_of_units(self):
        positions = np.column_stack((np.arange(22), np.arange(22) * 2))
        for scale in (1e-200, 1, 1e200):
            desc = positions[::-1] * scale
            np.testing.assert_array_equal(fields.match_tip(positions, desc, np.zeros(2)), [11.5, 23])
        with self.assertRaises(ValueError):
            fields.match_tip(positions[:-1], desc, np.zeros(2))

    def test_binned_gaussian(self):
        xy = np.array([[0, 0], [-1, -1], [1, 1]])
        gx, gy, cost = fields.kde_fes(xy, ngrid=101)
        self.assertAlmostEqual(gx[50], 0)
        self.assertAlmostEqual(gy[50], 0)
        self.assertEqual(cost[50, 50], 0)
        self.assertAlmostEqual(cost[50, 57], 0.168 / 2)
        self.assertAlmostEqual(fields.fes_at(gx, gy, cost, (gx[57], 0)), 0.168 / 2)

    def test_closest_finite_cell_in_map_units(self):
        grid = np.array([[np.nan, 3.0], [8.0, 14.0]])
        for scale in (1e-200, 1, 1e200):
            x = np.array([0, 2]) * scale
            y = np.array([0, 1]) * scale
            self.assertEqual(fields.fes_at(x, y, grid, (0, 0)), 8.0)
        with self.assertRaises(ValueError):
            fields.fes_at(x, y, np.full((2, 2), np.nan), (0, 0))


if __name__ == "__main__":
    unittest.main()
