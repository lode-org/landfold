#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26", "chemparseplot[plot]>=1.18.2,<2"]
# ///
"""Show the mean measured committor on the same LJ38 grid as the density."""

from compose_fes import main


if __name__ == "__main__":
    main(committor=True)
