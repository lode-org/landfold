#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26", "chemparseplot[plot]"]
# [tool.uv.sources]
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "625702a770d7cc8fc8edaea6e8df65a886ea609f" }
# ///
"""Show the mean measured committor on the same LJ38 grid as the density."""

from compose_fes import main


if __name__ == "__main__":
    main(committor=True)
