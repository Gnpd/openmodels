# Configuration file for the Sphinx documentation builder.

from importlib.metadata import version as _package_version

project = "OpenModels"
copyright = "2026, Alejandro Gutierrez"
author = "Alejandro Gutierrez, Raúl Marín"
# The installed package's version (the docs build installs it), so it can't go stale.
release = _package_version("openmodels")
version = ".".join(release.split(".")[:2])
html_title = "OpenModels"
html_short_title = "OpenModels"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "numpydoc",
    "myst_parser",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

language = "en"

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# No autodoc_mock_imports: the docs build installs the real numpy, scipy and scikit-learn
# (`poetry install --with docs`), and openmodels computes values from them at import time
# (e.g. NumPy's scalar types), which fails on mocked modules.

# Disable translation/gettext support
gettext_auto_build = False
gettext_compact = False

# -- numpydoc configuration --------------------------------------------------

numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

# -- intersphinx configuration -----------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]

html_theme_options = {
    # Light and dark versions: the logos are black, so dark mode gets a white copy.
    "logo": {
        "image_light": "_static/logoOpenmodels_library.svg",
        "image_dark": "_static/logoOpenmodels_library_dark.svg",
        "text": "OpenModels",
        "alt_text": "OpenModels",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/openmodels-dev/openmodels",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/openmodels/",
            "icon": "fa-solid fa-box",
        },
    ],
    "navbar_align": "left",
    "show_toc_level": 2,
    "navigation_with_keys": False,
}
