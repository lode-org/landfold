"""Build versioned download pages from the release checksums."""

from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import Request, build_opener

from fetch_figures import SecureRedirect

MANIFEST = Path(__file__).with_name("releases.json")
ORIGIN = "https://landfold.rgoswami.me/downloads"
MAX_BYTES = 24 * 1024 * 1024


def release_files(version, hashes):
    """Accept exactly the two binary formats supported by the install guide."""
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError(f"Invalid release number {version!r}")
    cli = f"landfold-{version}-linux-x86_64"
    wheel = f"landfold-{version}-cp312-cp312-manylinux_2_35_x86_64.whl"
    if set(hashes) != {cli, wheel} or any(
        not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes.values()
    ):
        raise ValueError(f"Incomplete release or invalid checksum for {version}")
    return cli, wheel


def verified_bytes(path, digest, *, offline):
    if path.is_file():
        with path.open("rb") as handle:
            data = handle.read(MAX_BYTES + 1)
    else:
        if offline:
            raise FileNotFoundError(path)
        # The site refuses the default agent of urllib with status 403.
        request = Request(
            f"{ORIGIN}/{path.parent.name}/{path.name}",
            headers={"User-Agent": "landfold-docs"},
        )
        with build_opener(SecureRedirect()).open(request, timeout=60) as response:
            data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid release file {path}")
    return data


def stage_downloads(source, output, cache, *, offline=False, manifest=MANIFEST):
    """Write the manual and copy only verified artifacts into its output."""
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not entries:
        raise ValueError("The release index is empty")
    index = source / "downloads"
    index.mkdir()
    pages = []
    for version, hashes in entries.items():
        cli, wheel = release_files(version, hashes)
        tag = f"v{version}"
        directory = output / "downloads" / tag
        payloads = {
            name: verified_bytes(cache / tag / name, digest, offline=offline)
            for name, digest in hashes.items()
        }
        directory.mkdir(parents=True, exist_ok=True)
        for name, payload in payloads.items():
            (directory / name).write_bytes(payload)
        (directory / "SHA256SUMS").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in hashes.items()),
            encoding="utf-8",
        )
        pages.append(f"   Landfold {version} <{tag}/index>")
        (index / tag).mkdir()
        (index / tag / "index.rst").write_text(
            _guide(version, cli, wheel), encoding="utf-8"
        )
    (index / "index.rst").write_text(
        "Downloads\n=========\n\n"
        "Choose a release to get the Linux program, Python wheel and checksums.\n"
        "The source tag is linked from each release.\n\n"
        ".. toctree::\n   :maxdepth: 1\n\n" + "\n".join(pages) + "\n",
        encoding="utf-8",
    )


def _guide(version, cli, wheel):
    title = f"Landfold {version}"
    return f"""{title}
{"=" * len(title)}

Both files run on Linux x86-64 with glibc 2.35 or newer.
For other platforms use the
`source for v{version} <https://github.com/lode-org/landfold/tree/v{version}>`_.

.. raw:: html

   <ul>
     <li><a download href="{cli}">Command-line program</a></li>
     <li><a download href="{wheel}">CPython 3.12 wheel</a></li>
     <li><a download href="SHA256SUMS">SHA-256 checksums</a></li>
   </ul>

Save the checksums alongside your download. Run the following command
in that directory. Each downloaded file should report ``OK``.

.. code-block:: sh

   sha256sum --check --ignore-missing SHA256SUMS

Command line
------------

Make the program executable and check its version.

.. code-block:: sh

   chmod +x {cli}
   ./{cli} --version

Python
------

Install the wheel in an active Python 3.12 environment.

.. code-block:: sh

   uv pip install ./{wheel}
   python -c 'import landfold'

.. figure:: /_figures/landfold/lj38_committor-web.png
   :alt: The LJ38 map shows two groups of structures with different probabilities of reaching basin B first.

   Follow the :doc:`LJ38 example </getting-started>` to reproduce this view.
"""
