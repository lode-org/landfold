"""Sphinx configuration for the landfold Org-mode manual."""
import json
import re
import tomllib
from pathlib import Path

project = "landfold"
copyright = "2026--present, landfold developers"
author = "Rohit Goswami"
with (Path(__file__).resolve().parents[1] / "Cargo.toml").open("rb") as project_file:
    version = tomllib.load(project_file)["package"]["version"]
release = version

_snapshot = Path(__file__).parent / "_static" / "stats.json"
_usage = json.loads(_snapshot.read_text(encoding="utf-8"))
if _usage["github"]["repo"] != "lode-org/landfold" or _usage["github"]["status"] != "ok":
    raise ValueError("Meerkat needs a successful Landfold snapshot")
rst_epilog = f"""
.. |snapshot-date| replace:: {_usage["updated_utc"][:10]}
.. |asset-count| replace:: {_usage["github"]["release_downloads"]:,}
.. |release-count| replace:: {_usage["github"]["release_count"]:,}
"""

extensions = [
    "sphinx.ext.mathjax",
    "sphinx_ookcite",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_sitemap",
]

ookcite_collections = {"landfold": "DWWF4sclIj4O"}
ookcite_cache_dir = str(Path(__file__).resolve().parents[1] / "target" / "ookcite")
ookcite_strict = True
ookcite_timeout = 25.0

source_suffix = {".rst": "restructuredtext"}
templates_path = ["_templates"]
exclude_patterns = ["_build"]

copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

html_theme = "shibuya"
html_static_path = ["_static"]
html_css_files = ["figures.css", "services.css"]
html_js_files = ["reading.js"]
html_baseurl = "https://landfold.rgoswami.me/"
html_extra_path = ["robots.txt", "llms.txt"]
html_show_sourcelink = False
sitemap_url_scheme = "{link}"

html_theme_options = {
    "show_ai_links": False,
    "github_url": "https://github.com/lode-org/landfold",
    "accent_color": "teal",
    "dark_code": True,
    "og_image_url": "https://landfold.rgoswami.me/_images/lj38_committor-web.png",
    "nav_links": [
        {"title": "Getting started", "url": "getting-started"},
        {"title": "Specification", "url": "spec"},
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "eindir",
                    "url": "https://eindir.rgoswami.me",
                    "summary": "Typed primitives for ND objectives and sampling",
                },
                {
                    "title": "chemparseplot",
                    "url": "https://chemparseplot.rgoswami.me",
                    "summary": "Parsing and plotting chemical physics outputs",
                },
                {
                    "title": "readcon",
                    "url": "https://readcon.rgoswami.me",
                    "summary": "Fast CON/CONVEL chemical trajectory parser and writer",
                },
                {
                    "title": "rgpycrumbs",
                    "url": "https://rgpycrumbs.rgoswami.me",
                    "summary": "Pure-Python utilities and CLI plotting bridges",
                },
            ],
        },
    ],
}

html_context = {
    "source_type": "github",
    "source_user": "lode-org",
    "source_repo": "landfold",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
    "software_version": version,
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/edit-this-page.html",
        "sidebars/repo-stats.html",
    ],
}


def _edit_org_source(app, pagename, templatename, context, doctree):
    """Link 'Edit this page' to the Org source; RST is generated."""
    org = Path(__file__).resolve().parent / "orgmode" / f"{pagename}.org"
    if not org.is_file():
        context["edit_source_link"] = lambda filename: None
        return
    url = (
        "https://github.com/"
        f"{html_context['source_user']}/{html_context['source_repo']}/blob/"
        f"{html_context['source_version']}{html_context['source_docs_path']}"
        f"{pagename}.org"
    )
    context["edit_source_link"] = lambda filename: url


def _keep_content_ids(app, doctree, docname):
    """Keep permalinks on tables and equations inside Shibuya scroll containers."""
    from docutils import nodes

    for box in doctree.findall(nodes.container):
        if len(box) != 1 or not box["ids"]:
            continue
        if not {"table-wrapper", "math-wrapper"}.intersection(box["classes"]):
            continue
        child = box[0]
        if isinstance(child, (nodes.table, nodes.math_block)):
            box["ids"] = [key for key in box["ids"] if key not in child["ids"]]


def _register_previews(app, env):
    """Keep each preview beside its image, including Sphinx's numbered duplicates."""
    if app.builder.format != "html":
        return
    pin = Path(__file__).with_name("figures.pin")
    rows = pin.read_text(encoding="utf-8").splitlines()[1:]
    # The temporary Sphinx source links _figures to the verified download cache.
    root = Path(app.srcdir)
    figures = (root / "_figures").resolve()
    pinned = {figures / row.split()[1] for row in rows if row.strip()}
    for source, (_, name) in env.images.items():
        if not source.endswith(".png") or (root / source).resolve() not in pinned:
            continue
        for scheme in ("light", "dark"):
            variant = f"{source.removesuffix('.png')}-{scheme}.png"
            if (root / variant).resolve() in pinned:
                stem = name.removesuffix(".png")
                app.builder.images[variant] = f"{stem}-{scheme}.png"


def _preview_html(app, _page, _template, context, _tree):
    """Preserve the fallback image, its alternative text and the print link."""
    body = context.get("body", "")
    if "_images/" not in body:
        return
    choices = {}
    for source, name in app.builder.images.items():
        if "_figures/" not in source or not source.endswith(("-light.png", "-dark.png")):
            continue
        base, suffix = name.rsplit("-", 1)
        url = context["pathto"](f"{app.builder.imagedir}/{base}.png", resource=True)
        if url in body:
            preview = url.removesuffix(".png") + "-" + suffix
            choices[url] = (suffix.removesuffix(".png"), preview)

    def picture(match):
        url = match.group(1)
        if url not in choices:
            return match[0]
        scheme, variant = choices[url]
        return (
            f'<picture><source data-scheme="{scheme}" '
            f'media="(prefers-color-scheme: {scheme})" srcset="{variant}">'
            f"{match[0]}</picture>"
        )

    body = re.sub(r'<img\b[^>]*?\ssrc="([^"]+)"[^>]*>', picture, body)
    context["body"] = body


_DEFAULT_DESCRIPTION = (
    "landfold is a Rust library, CLI, and Python extension for sigmoid-distance "
    "sketch-map embedding of high-dimensional molecular data."
)
_DEFAULT_COVER = "https://landfold.rgoswami.me/_images/lj38_committor-web.png"


def _seo_defaults(app, pagename, templatename, context, doctree):
    """Populate default description and cover image so Shibuya emits large cards."""
    meta = dict(context.get("meta") or {})
    meta.setdefault("description", _DEFAULT_DESCRIPTION)
    meta.setdefault("cover", _DEFAULT_COVER)
    context["meta"] = meta


def setup(app):
    app.connect("env-updated", _register_previews)
    app.connect("html-page-context", _preview_html)
    app.connect("doctree-resolved", _keep_content_ids)
    app.connect("html-page-context", _edit_org_source, priority=900)
    app.connect("html-page-context", _seo_defaults, priority=900)
