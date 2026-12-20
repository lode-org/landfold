#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8", "rgsafemath>=0.9", "scipy>=1.15", "pillow"]
# ///
"""Check cluster fingerprints and weighting on small, known structures."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import sph_harm_y
from scipy.spatial.distance import pdist, squareform

import lj38_fields as fields
import occ_book_boltz_fes as boltz
import occ_book_dpair as pairs
import occ_book_imq_landscape as landscape
import occ_book_lfstruc as landmarks
import occ_book_q6_knn as order
import occ_book_soap as soap


class BookTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        self.frames = self.rng.normal(size=(5, 7, 3))

    def test_workers_measure_the_supplied_rows_in_order(self):
        for frames in (self.frames, self.frames[::-1] * 0.75):
            family = soap.build_family(frames, 6, 4, workers=2)
            for kind, width in (("mean", 10), ("meanstd", 20), ("sorted", 70)):
                with self.subTest(kind=kind):
                    self.assertEqual(family[kind].shape, (5, width))
                    direct = soap.build_fps(frames, kind, 6, 4)
                    np.testing.assert_array_equal(family[kind], direct)

    def test_single_frame_keeps_the_row_dimension(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "one.min"
            np.savetxt(path, np.r_[-3.5, self.frames[0].ravel()][None, :])
            energy, xyz = soap.load_min(path, 7)
            np.testing.assert_array_equal(energy, [-3.5])
            np.testing.assert_array_equal(xyz, self.frames[:1])
            with self.assertRaises(SystemExit):
                soap.load_min(path, 8)

    def test_spherical_harmonics_include_negative_orders(self):
        polar = np.linspace(0.05, 3.1, 24)
        azimuth = np.linspace(-2, 3, 24)
        for m in range(-6, 7):
            np.testing.assert_allclose(
                order.sph_harm_y(6, m, azimuth, polar),
                sph_harm_y(6, m, polar, azimuth),
                atol=2e-14,
                rtol=1e-12,
            )

    def test_rotation_and_translation_preserve_local_order(self):
        matrix, _ = np.linalg.qr(self.rng.normal(size=(3, 3)))
        matrix[:, 0] *= np.linalg.det(matrix)
        rotated = self.frames @ matrix + [1.4, -2.5, 0.1]
        np.testing.assert_allclose(
            order.steinhardt_knn(self.frames, 6, k=4),
            order.steinhardt_knn(rotated, 6, k=4),
            atol=2e-14,
        )
        with self.assertRaises(ValueError):
            order.steinhardt_knn(self.frames, 6, k=7)

    def test_pair_distances_and_distinct_landmarks(self):
        pos = self.frames[0]
        np.testing.assert_allclose(pairs.sorted_pairs(pos[::-1]), np.sort(pdist(pos))[::-1])
        distance = squareform(pdist([[0, 0], [1, 0], [3, 0], [3, 0]]))
        selected = landmarks.farthest_on_d(distance, 4, [1, 1])
        self.assertEqual(selected[0], 1)
        self.assertEqual(selected[1], 2)
        self.assertEqual(set(selected), set(range(4)))

    def test_well_counts_and_relative_energies(self):
        for offset in (-10000.0, 0.0, 10000.0):
            weights = boltz.boltz_w(np.array([-1000, 0, 1]) + offset, [0, 2, 3], t=0.5)
            np.testing.assert_allclose(weights, [0, 2, 3 * np.exp(-2)])
        for counts in ([0, 0], [1, -1], [1, np.nan], [1]):
            with self.assertRaises(ValueError):
                boltz.boltz_w([0, 1], counts)
        with self.assertRaises(ValueError):
            boltz.boltz_w([0, 1], t=0)

    def test_the_densest_cell_has_zero_relative_cost(self):
        xy = self.frames[0, :, :2]
        for density in (boltz.kde_fes, landscape.occ_fes):
            x, y, values = density(xy, np.ones(len(xy)), fields, ngrid=32, sigma=1)
            self.assertEqual(values.shape, (len(y), len(x)))
            self.assertEqual(np.nanmin(values), 0)
            self.assertGreater(np.nanmax(values), 0)


if __name__ == "__main__":
    unittest.main()
