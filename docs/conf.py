"""Sphinx configuration for the FigExtract documentation."""

project = "FigExtract"
author = "Teng-Jui Lin"
copyright = "2026, Teng-Jui Lin"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

autodoc_member_order = "bysource"
autodoc_default_options = {"members": True}
autodoc_typehints = "description"
add_module_names = False
default_role = "code"  # single backticks in docstrings render as code
highlight_language = "none"  # docstring literal blocks are plain text, not Python
autosummary_generate = False
napoleon_numpy_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
}

html_theme = "pydata_sphinx_theme"
html_title = "FigExtract"
html_static_path = ["_static"]
html_css_files = ["figextract.css"]
html_favicon = "_static/logo-icon.svg"
# Pages without subpages: no empty "Section Navigation" sidebar.
html_sidebars = {"examples/index": []}
html_context = {
    "github_user": "tengjuilin",
    "github_repo": "FigExtract",
    "github_version": "main",
    "doc_path": "docs",
}
html_theme_options = {
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "navbar_align": "left",
    "logo": {"image_light": "_static/logo.svg", "image_dark": "_static/logo-dark.svg", "alt_text": "FigExtract"},
    # Icon-only right side of the navbar: search, theme switcher, GitHub.
    "navbar_persistent": ["search-button"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/tengjuilin/FigExtract", "icon": "fa-brands fa-github", "type": "fontawesome"},
    ],
    "use_edit_page_button": True,
}
