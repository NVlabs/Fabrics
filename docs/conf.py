"""Fabrics documentation; no simulator, GPU or fabric runtime is imported."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/docs"))

from build_site import repository_provider, repository_url, site_urls  # noqa: E402

project = "Fabrics"
author = "The Dex Team"
copyright = "2026, NVIDIA Corporation"
language = "en"
root_doc = "index"
source_suffix = {".md": "markdown"}
extensions = ["myst_parser", "sphinx_copybutton", "sphinx_design"]
exclude_patterns = []
nitpicky = True
myst_enable_extensions = ["colon_fence", "deflist", "substitution", "dollarmath"]
myst_heading_anchors = 6

html_theme = "sphinx_book_theme"
html_title = "Fabrics Documentation"
html_baseurl = os.environ.get("DOCS_SITE_URL", "")
if html_baseurl:
    site_url = urlsplit(html_baseurl)
    if (
        site_url.scheme not in {"http", "https"}
        or not site_url.netloc
        or site_url.query
        or site_url.fragment
    ):
        raise ValueError(
            "DOCS_SITE_URL must be an absolute HTTP(S) base URL without query or fragment"
        )
    html_baseurl = html_baseurl.rstrip("/") + "/"
html_logo = "assets/brand/fabrics-mark.svg"
html_favicon = "assets/brand/fabrics-mark.svg"
html_static_path = ["assets"]
html_css_files = ["stylesheets/theme.css"]
html_js_files = ["scripts/docs.js"]
templates_path = ["_templates"]
html_show_sourcelink = False
html_copy_source = False
html_show_sphinx = False
html_domain_indices = False
html_use_index = False
html_context = {
    "default_mode": "light",
    "dex_sites": site_urls(),
    "dex_description": "GPU-batched geometric fabrics for robot control. Reach targets while avoiding collisions and respecting joint limits, across thousands of environments at once.",
    "dex_share_image": "",
    "dex_share_image_alt": "",
}


html_theme_options = {
    "repository_url": repository_url(),
    "repository_provider": repository_provider(),
    "use_repository_button": True,
    "use_download_button": False,
    "use_fullscreen_button": True,
    "show_toc_level": 2,
    "show_navbar_depth": 1,
    "collapse_navigation": True,
    "secondary_sidebar_items": {"**": ["page-toc"], "index": []},
}
html_sidebars = {
    "**": [
        "navbar-logo.html",
        "search-button-field.html",
        "manual-nav.html",
        "related-documentation.html",
    ]
}
copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True
