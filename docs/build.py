# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "beautifulsoup4==4.14.3",
#   "pypandoc-binary==1.17",
#   "shibuya==2026.1.9",
#   "sphinx==8.2.3",
#   "sphinx-copybutton==0.5.2",
#   "sphinx-design==0.8.0",
#   "sphinx-sitemap==2.9.1",
#   "sphinx-ookcite @ git+https://github.com/TurtleTech-ehf/ookcite-ssg.git@fb640896f34a3fb706f62d2ba326952ecdb59b6d#subdirectory=packages/sphinx-ookcite",
# ]
# ///
"""Export the Org-mode manual to RST and build the HTML documentation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import pypandoc

from check_links import check_links
from downloads import stage_downloads
from fetch_figures import fetch_figures

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent


def _build_full_manual(out_dir: Path, base_url: str) -> str:
    """Keep figures, resolved substitutions and citations in the text manual."""
    parts = [(DOCS / "llms.txt").read_text(encoding="utf-8").strip()]
    pages = (DOCS / "orgmode").glob("*.org")
    for org in sorted(pages, key=lambda p: (p.stem != "index", p.name)):
        page = out_dir / org.with_suffix(".html").name
        url = urljoin(base_url.rstrip("/") + "/", page.name)
        soup = BeautifulSoup(page.read_text(encoding="utf-8"), "html.parser")
        article = soup.select_one("article[role=main]")
        if article is None or article.h1 is None:
            raise ValueError(f"Missing manual article in {page}")
        # Keep the citation card and the full bibliography once. Search, copy
        # and export controls only make sense in the interactive manual.
        for control in article.select(
            ".headerlink, .ookcite-widget, .ook-bib-head, .ook-card-head, "
            "script, style, button"
        ):
            control.decompose()
        for tag, attr in (("a", "href"), ("img", "src")):
            for element in article.select(f"{tag}[{attr}]"):
                element[attr] = urljoin(url, element[attr])
        # Pygments emits one span for each token. Flatten the spans before
        # conversion so that spaces and indentation survive a copy and paste.
        for code in article.select("code"):
            code.string = code.get_text().replace("\xa0", " ")
        for pre in article.select("pre"):
            block = pre.find_parent(class_=re.compile(r"^highlight-"))
            if block:
                lang = next(c[10:] for c in block["class"] if c.startswith("highlight-"))
            elif pre.find_parent(class_=["ookcite-card", "ookcite-bib-block"]):
                lang = "bibtex"
            else:
                lang = "text"
            # A language label makes Pandoc fence the block. Indented Markdown
            # would put four extra spaces on every copied line of output.
            code = soup.new_tag("code")
            code["class"] = ["language-text" if lang == "default" else f"language-{lang}"]
            code.string = pre.get_text().replace("\xa0", " ")
            pre.clear()
            pre.append(code)
        markdown = subprocess.run(
            [
                pypandoc.get_pandoc_path(),
                "--from=html+tex_math_single_backslash",
                "--to=gfm-raw_html+tex_math_dollars",
                "--wrap=none",
            ],
            input=str(article),
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        for code in article.select("pre code"):
            if code.get_text().strip() not in markdown:
                raise ValueError(f"Code block altered in text export of {page}")
        parts.append(f"{markdown}\n\n[Read this page]({url})")
    return "\n\n---\n\n".join(parts) + "\n"


def main():
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))[
        "package"
    ]["version"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", default=version, help="version label shown in the manual"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="HTML output directory"
    )
    parser.add_argument(
        "--base-url",
        default="https://landfold.rgoswami.me/",
        help="absolute documentation root for canonical URLs",
    )
    parser.add_argument(
        "--downloads", default=ROOT / "dist", type=Path,
        help="directory of versioned Linux releases (defaults to dist)",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="require local figures, downloads and bibliography",
    )
    args = parser.parse_args()
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
    )
    env = {**os.environ, "LANDFOLD_DOC_REF": head.stdout.strip() or f"v{version}"}
    with tempfile.TemporaryDirectory(prefix="landfold-docs-") as tmp:
        source = Path(tmp) / "source"
        source.mkdir()
        (source / "CITATION.cff").write_bytes((ROOT / "CITATION.cff").read_bytes())
        cache = DOCS / "_figures"
        fetch_figures(cache, offline=args.offline)
        (source / "_figures").symlink_to(cache, target_is_directory=True)
        for org in sorted((DOCS / "orgmode").glob("*.org")):
            subprocess.run(
                [
                    pypandoc.get_pandoc_path(),
                    "--from=org",
                    "--to=rst",
                    "--standalone",
                    "--wrap=none",
                    "--lua-filter",
                    DOCS / "links.lua",
                    "--output",
                    source / org.with_suffix(".rst").name,
                    org,
                ],
                env=env,
                check=True,
            )
        out_dir = args.output.resolve()
        stage_downloads(source, out_dir, args.downloads, offline=args.offline)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-W",
                "--keep-going",
                "-b",
                "html",
                "-c",
                DOCS,
                "-d",
                Path(tmp) / "doctrees",
                "-D",
                f"version={args.version}",
                "-D",
                f"ookcite_offline={int(args.offline)}",
                "-D",
                f"release={args.version}",
                "-D",
                f"html_title=landfold {args.version}",
                "-D",
                f"html_baseurl={args.base_url.rstrip('/')}/",
                source,
                out_dir,
            ],
            check=True,
        )
        (out_dir / "llms-full.txt").write_text(
            _build_full_manual(out_dir, args.base_url), encoding="utf-8"
        )
        base_url = args.base_url.rstrip("/")
        link_header = ", ".join(
            [
                '</llms.txt>; rel="alternate"; type="text/markdown"',
                '</llms-full.txt>; rel="alternate"; type="text/markdown"',
                '</.well-known/agent-skills/index.json>; rel="service-doc"; type="application/json"',
                '</sitemap.xml>; rel="sitemap"; type="application/xml"',
            ]
        )
        (out_dir / "_headers").write_text(
            "/*\n"
            "  Strict-Transport-Security: max-age=63072000; includeSubDomains; preload\n"
            "  X-Content-Type-Options: nosniff\n"
            "  X-Frame-Options: DENY\n"
            "  Referrer-Policy: strict-origin-when-cross-origin\n"
            "  Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=()\n"
            "  Cross-Origin-Opener-Policy: same-origin\n"
            "  Cross-Origin-Resource-Policy: same-origin\n"
            "  No-Vary-Search: params\n"
            "  Content-Signal: search=yes, ai-input=yes, ai-train=yes\n"
            "  Vary: Accept\n"
            f"  Link: {link_header}\n\n"
            "/llms.txt\n"
            "  Content-Type: text/markdown; charset=utf-8\n"
            "  Access-Control-Allow-Origin: *\n"
            "  ! Cross-Origin-Resource-Policy\n"
            "  Cross-Origin-Resource-Policy: cross-origin\n"
            "  Cache-Control: public, max-age=3600\n\n"
            "/llms-full.txt\n"
            "  Content-Type: text/markdown; charset=utf-8\n"
            "  Access-Control-Allow-Origin: *\n"
            "  ! Cross-Origin-Resource-Policy\n"
            "  Cross-Origin-Resource-Policy: cross-origin\n"
            "  Cache-Control: public, max-age=3600\n\n"
            "/.well-known/agent-skills/index.json\n"
            "  Content-Type: application/json; charset=utf-8\n"
            "  Access-Control-Allow-Origin: *\n"
            "  ! Cross-Origin-Resource-Policy\n"
            "  Cross-Origin-Resource-Policy: cross-origin\n"
            "  Cache-Control: public, max-age=3600\n\n"
            "/.well-known/agent-skills/landfold/SKILL.md\n"
            "  Content-Type: text/markdown; charset=utf-8\n"
            "  Access-Control-Allow-Origin: *\n"
            "  ! Cross-Origin-Resource-Policy\n"
            "  Cross-Origin-Resource-Policy: cross-origin\n"
            "  Cache-Control: public, max-age=3600\n\n"
            "/.well-known/security.txt\n"
            "  Content-Type: text/plain; charset=utf-8\n"
            "  Access-Control-Allow-Origin: *\n"
            "  ! Cross-Origin-Resource-Policy\n"
            "  Cross-Origin-Resource-Policy: cross-origin\n"
            "  Cache-Control: public, max-age=86400\n\n"
            "/_static/*\n"
            "  Cache-Control: public, max-age=86400, stale-while-revalidate=604800\n",
            encoding="utf-8",
        )
        (out_dir / "_routes.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "include": ["/*"],
                    "exclude": [
                        "/_static/*",
                        "/_images/*",
                        "/_sources/*",
                        "/_downloads/*",
                        "/downloads/*",
                        "/robots.txt",
                        "/sitemap.xml",
                        "/llms.txt",
                        "/llms-full.txt",
                        "/searchindex.js",
                        "/objects.inv",
                        "/*.css",
                        "/*.js",
                        "/*.png",
                        "/*.svg",
                        "/*.ico",
                        "/*.woff2",
                        "/.well-known/agent-skills/*",
                        "/.well-known/security.txt",
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        skill_slug = "landfold"
        skill_desc = (
            "Look up landfold CLI reference, sketch-map and PHATE embedding workflows, "
            "and manifold dimensionality reduction guides."
        )
        skill_md = "\n".join(
            [
                "---",
                f"name: {skill_slug}",
                f"description: {skill_desc}",
                "version: 1.0.0",
                "---",
                "",
                "# landfold Guide",
                "",
                "Use this skill when running sketch-map, PHATE, or manifold embedding workflows with landfold.",
                "",
                "## Discovery endpoints",
                "",
                f"- Concise guide: `{base_url}/llms.txt`",
                f"- Full manual: `{base_url}/llms-full.txt`",
                f"- Security contact (RFC 9116): `{base_url}/.well-known/security.txt`",
                f"- XML sitemap: `{base_url}/sitemap.xml`",
                "",
                "## Content negotiation",
                "",
                f"Request public pages on `{base_url}/` with `Accept: text/markdown` to receive Markdown with `x-markdown-tokens`, `Vary: Accept`, `Content-Signal`, and RFC 8288 `Link` headers.",
                "",
            ]
        )
        skills_dir = out_dir / ".well-known" / "agent-skills"
        skill_dir = skills_dir / skill_slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_path = skill_dir / "SKILL.md"
        skill_path.write_text(skill_md, encoding="utf-8")
        digest = hashlib.sha256(skill_path.read_bytes()).hexdigest()
        (skills_dir / "index.json").write_text(
            json.dumps(
                {
                    "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
                    "skills": [
                        {
                            "name": skill_slug,
                            "type": "skill-md",
                            "description": skill_desc,
                            "url": f"{base_url}/.well-known/agent-skills/{skill_slug}/SKILL.md",
                            "digest": f"sha256:{digest}",
                        }
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        security_lines = (
            [
                "-----BEGIN PGP SIGNED MESSAGE-----",
                "Hash: SHA512",
                "",
                "Contact: mailto:rgoswami@ieee.org",
                "Expires: 2027-12-31T23:59:59.000Z",
                "Encryption: openpgp4fpr:74b1f67d8e43a94a755407689ccce36402cb49a6",
                "Preferred-Languages: en",
                "Canonical: https://landfold.rgoswami.me/.well-known/security.txt",
                "",
                "-----BEGIN PGP SIGNATURE-----",
                "",
                "iHUEARYKAB0WIQTLWnIjE7Jxfx+YNxaG0nKo6W94UwUCazcNlAAKCRCG0nKo6W94",
                "UzuFAP91AjhmhpGvQJ9yFQ4gITIk4QxntgnQrLjhf3D0EarbQwD9H8OdV87p8rw9",
                "emp3NLMRGWNczyzrtEwGDtBHFt6F9gk=",
                "=RBZJ",
                "-----END PGP SIGNATURE-----",
                "",
            ]
            if base_url == "https://landfold.rgoswami.me"
            else [
                "Contact: mailto:rgoswami@ieee.org",
                "Expires: 2027-12-31T23:59:59.000Z",
                "Encryption: openpgp4fpr:74b1f67d8e43a94a755407689ccce36402cb49a6",
                "Preferred-Languages: en",
                f"Canonical: {base_url}/.well-known/security.txt",
                "",
            ]
        )
        (out_dir / ".well-known" / "security.txt").write_text(
            "\n".join(security_lines),
            encoding="utf-8",
        )
        check_links(out_dir)


if __name__ == "__main__":
    main()
