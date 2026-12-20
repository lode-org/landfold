#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "chemparseplot[neb,plot]>=1.19.0,<2",
#   "rgpycrumbs>=1.19.0,<2",
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "pillow",
# ]
# ///
"""Check what a reader can compare across the two LJ38 previews."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageColor

from oos_chemgp import _save_cells, _save_dark
from chemparseplot.parse.types import LandfoldFesResult
from chemparseplot.plot.fes import plot_fes_grid
from chemparseplot.plot.theme import RUHI_DARK_THEME


class OccupancyPreviews(unittest.TestCase):
    def setUp(self):
        x = np.linspace(-1.0, 1.0, 7)
        y = np.linspace(-1.0, 1.0, 5)
        cost = x[None, :] ** 2 + y[:, None] ** 2
        density = np.exp(-cost)
        density[1, 2] = 0
        cost[1, 2] = np.nan
        self.grid = LandfoldFesResult(x=x, y=y, density=density, free_energy=cost)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def test_dark_view_preserves_cost_scale_mask_and_reference(self):
        import matplotlib.pyplot as plt

        fig = plot_fes_grid(self.grid, points={"centre": (0.0, 0.0)})
        self.addCleanup(plt.close, fig)
        ax = fig.axes[0]
        ax.set_title("Measured cost", loc="left")
        mesh, marker = ax.collections
        values = mesh.get_array().copy()
        limits = mesh.get_clim()
        offsets = marker.get_offsets().copy()
        _save_dark(fig, self.out / "sample-dark.png")
        self.assertEqual(ax.get_title(loc="left"), "Measured cost")
        self.assertEqual(mesh.get_clim(), limits)
        np.testing.assert_array_equal(mesh.get_array().mask, values.mask)
        np.testing.assert_array_equal(mesh.get_array().compressed(), values.compressed())
        np.testing.assert_array_equal(marker.get_offsets(), offsets)

    def test_empty_cell_has_its_own_colour_and_the_data_stay_fixed(self):
        density = self.grid.density.copy()
        cost = self.grid.free_energy.copy()
        _save_cells(self.grid, self.out)
        np.testing.assert_array_equal(self.grid.density, density)
        np.testing.assert_array_equal(self.grid.free_energy, cost)
        for name in ("grid", "density"):
            with (
                self.subTest(name=name),
                Image.open(self.out / f"{name}.png") as light,
                Image.open(self.out / f"{name}-dark.png") as dark,
            ):
                self.assertEqual(light.size, dark.size)
                corner = dark.getpixel((0, 0))[:3]
                self.assertEqual(corner, ImageColor.getrgb(RUHI_DARK_THEME.facecolor))
                self.assertNotEqual(light.getpixel((0, 0))[:3], corner)

        # Whole bins cover thousands of pixels. A tick mark cannot stand in for a bin.
        with Image.open(self.out / "grid-dark.png") as dark:
            pixels = np.asarray(dark.convert("RGB"))
        empty = np.all(pixels == ImageColor.getrgb("#456677"), axis=-1)
        minimum = np.all(pixels < 6, axis=-1)
        self.assertGreater(np.count_nonzero(empty), 1000)
        self.assertGreater(np.count_nonzero(minimum), 1000)


if __name__ == "__main__":
    unittest.main()
