"""Check the publication contract without loading a remote file."""

from functools import partial
from hashlib import sha256
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest import mock

from downloads import stage_downloads


class ReleaseSite(SimpleHTTPRequestHandler):
    """Refuse the default agent of urllib, as the download site does."""

    def do_GET(self):
        if self.headers["User-Agent"].startswith("Python-urllib"):
            self.send_error(HTTPStatus.FORBIDDEN)
        else:
            super().do_GET()

    def log_message(self, *args):
        """Keep the requests out of the test output."""


class DownloadTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        self.source = root / "source"
        self.source.mkdir()
        self.cache = root / "cache"
        self.output = root / "html"
        self.manifest = root / "releases.json"
        releases = {}
        for version in ("2.3.4", "1.0.0"):
            files = releases[version] = {}
            directory = self.cache / f"v{version}"
            directory.mkdir(parents=True)
            for suffix in ("linux-x86_64", "cp312-cp312-manylinux_2_35_x86_64.whl"):
                name = f"landfold-{version}-{suffix}"
                data = name.encode()
                (directory / name).write_bytes(data)
                files[name] = sha256(data).hexdigest()
        self.manifest.write_text(json.dumps(releases), encoding="utf-8")

    def stage(self):
        stage_downloads(
            self.source, self.output, self.cache, offline=True, manifest=self.manifest
        )

    def test_manual_retains_each_verified_version(self):
        self.stage()
        for version, files in json.loads(self.manifest.read_text()).items():
            folder = Path("downloads") / f"v{version}"
            page = (self.source / folder / "index.rst").read_text()
            sums = (self.output / folder / "SHA256SUMS").read_text()
            for name, digest in files.items():
                self.assertIn(f'href="{name}"', page)
                self.assertIn(f"{digest}  {name}\n", sums)
                self.assertEqual((self.output / folder / name).read_bytes(), name.encode())

    def test_changed_archive_cannot_be_published(self):
        (self.cache / "v2.3.4/landfold-2.3.4-linux-x86_64").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Invalid release file"):
            self.stage()
        self.assertFalse((self.output / "downloads/v2.3.4").exists())

    def test_an_offline_build_requires_the_archive(self):
        self.cache = self.source
        with self.assertRaises(FileNotFoundError):
            self.stage()

    def test_a_missing_archive_comes_from_the_download_site(self):
        site = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(ReleaseSite, directory=self.cache)
        )
        self.addCleanup(site.server_close)
        self.addCleanup(site.shutdown)
        Thread(target=site.serve_forever, daemon=True).start()
        with mock.patch("downloads.ORIGIN", f"http://127.0.0.1:{site.server_port}"):
            stage_downloads(
                self.source,
                self.output,
                self.source / "empty",
                manifest=self.manifest,
            )
        for version, files in json.loads(self.manifest.read_text()).items():
            for name in files:
                staged = self.output / "downloads" / f"v{version}" / name
                self.assertEqual(staged.read_bytes(), name.encode())
