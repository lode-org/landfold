# Copyright (c) landfold developers
project = "landfold"
copyright = "2026--present, landfold developers"
author = "Rohit Goswami"
version = "0.1.0"
release = "0.1.0"

extensions = [
    "myst_parser",
    "sphinx_sitemap",
    "sphinx.ext.mathjax",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = ["_build"]

html_theme = "shibuya"
html_baseurl = "https://landfold.rgoswami.me/"
html_extra_path = ["robots.txt", "llms.txt", "llms-full.txt"]
sitemap_url_scheme = "{link}"

html_theme_options = {
    "github_url": "https://github.com/lode-org/landfold",
    "accent_color": "teal",
    "dark_code": True,
    "nav_links": [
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
            ],
        },
    ],
}

html_context = {
    "source_type": "github",
    "source_user": "lode-org",
    "source_repo": "landfold",
    "source_version": "main",
    "source_docs_path": "/docs/source/",
}
