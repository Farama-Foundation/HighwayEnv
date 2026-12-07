# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))

# -- Project information -----------------------------------------------------
import os
from typing import Any, Dict

import highway_env  # noqa: F401


project = "HighwayEnv"
copyright = "2023 Farama Foundation"
author = "Farama Foundation"

# The full version, including alpha/beta/rc tags
# release = highway_env.__version__
release = ""

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    "sphinx.ext.githubpages",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosectionlabel",
    "sphinxcontrib.bibtex",
    "jupyter_sphinx",
    "myst_parser",
    "sphinx_github_changelog",
]

autodoc_default_flags = [
    "members",
    "private-members",
    "undoc-members",
    "special-members",
]
autodoc_member_order = "bysource"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path .
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Napoleon settings
# napoleon_use_ivar = True
napoleon_use_admonition_for_references = True
# See https://github.com/sphinx-doc/sphinx/issues/9119
napoleon_custom_sections = [("Returns", "params_style")]

# Autodoc
autoclass_content = "both"
autodoc_preserve_defaults = True

# -- Auto Section Label configuration ----------------------------------------
autosectionlabel_prefix_document = True

# -- MyST configuration -----------------------------------------------------
myst_enable_extensions = [
    "dollarmath",
]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "celshast"
html_title = "HighwayEnv Documentation"
html_baseurl = "https://highway-env.farama.org"
html_copy_source = False
html_favicon = "_static/img/highway-favicon.svg"
html_theme_options = {
    "light_logo": "img/highway.svg",
    "dark_logo": "img/highway-white.svg",
    "image": "img/highway-github.png",
    "gtag": "G-1VN4SRX77Q",
    "description": "A collection of environments for autonomous driving and tactical decision-making tasks",
    "versioning": True,
    "source_repository": "https://github.com/Farama-Foundation/HighwayEnv/",
    "source_branch": "main",
    "source_directory": "docs/",
}
html_context: Dict[str, Any] = {}
html_context["conf_py_path"] = "/docs/"
html_context["display_github"] = False
html_context["github_user"] = "Farama-Foundation"
html_context["github_repo"] = "HighwayEnv"
html_context["github_version"] = "main"
html_context["slug"] = "HighwayEnv"

html_static_path = ["_static"]
html_css_files = []


# -- BibTeX -------------------------------------------------------------

bibtex_bibfiles = ["bibliography/biblio.bib"]
bibtex_encoding = "latin"
bibtex_default_style = "alpha"

# -- Generate Changelog -------------------------------------------------

sphinx_github_changelog_token = os.environ.get("SPHINX_GITHUB_CHANGELOG_TOKEN")


# -- Link check (`python docs/scripts/linkcheck.py`) ----------------------------

linkcheck_timeout = 30
linkcheck_retries = 2
# GitHub renders line and heading anchors with JavaScript, so they can't be checked
linkcheck_anchors_ignore_for_url = [r"https://github\.com/"]
# These sites block automated requests (403 or dropped connections), though the pages exist
linkcheck_ignore = [
    r"https://doi\.org/10\.3141/",
    r"https://stackoverflow\.com/",
    r"https://www\.academia\.edu/",
]
