import os
import sys

sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath("./_ext"))


def get_version():
    from discopy import __version__
    return __version__


# -- Project information -----------------------------------------------------

project = "DisCoPy"
author = "DisCoPy"
copyright = "2019, DisCoPy"

# The full version, including alpha/beta/rc tags
release = get_version()


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ["sphinx.ext.autodoc",
              "sphinx.ext.napoleon",
              "sphinx.ext.autosummary",
              "sphinx.ext.graphviz",
              "sphinx.ext.viewcode",
              "myst_nb",
              "sphinx.ext.mathjax",
              "youtube",
              "axioms",
              "bases",
              "members",
              "source_links",
              "typehints",
              "sphinxcontrib.bibtex",
              "sphinxcontrib.tikz",
              "IPython.sphinxext.ipython_console_highlighting"
              ]

bibtex_bibfiles = ["discopy.bib"]
graphviz_output_format = "svg"

autosummary_generate = True

# discopy.quantum.pennylane imports pennylane, which the docs extra does not
# install.
autodoc_mock_imports = ["pennylane"]

autodoc_typehints = "description"
autodoc_typehints_format = "short"
autodoc_inherit_docstrings = False

napoleon_use_admonition_for_examples = True

# "Contents" shows ``swap()`` rather than ``Diagram.swap()``.
toc_object_entries_show_parents = "hide"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_images_path and html_extra_path.
# The marimo notebooks under ``notebooks/`` and ``notebooks/photonic/`` are
# plain-text ``.md`` files; ``export_notebooks.py`` exports them to the
# ``.ipynb`` pages next to them, keeping a copy in ``_static/notebooks/``,
# so neither must be parsed as a Sphinx source page.
exclude_patterns = [
    "_build", "Thumbs.db", ".DS_Store", "notebooks/*.md",
    "notebooks/photonic/*.md", "_static/notebooks"]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_book_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static", "_style"]
html_css_files = ["custom.css"]
html_favicon = "_static/logo.svg"

html_title = "DisCoPy"

html_theme_options = {
    # The sidebar shows the branch of the current page alone: in full, it
    # is ~1,200 entries rendered into each of ~1,100 pages, which is most of
    # the build's time and timed Read the Docs out.
    "collapse_navbar": True,
    # "Contents" lists the members of a class, not the class alone.
    "show_toc_level": 2,
    # "extra_navbar": "",
}
myst_enable_extensions = ["attrs_block", "dollarmath"]
myst_heading_anchors = 3
myst_url_schemes = {
    "http": None,
    "https": None,
    "doi": "https://doi.org/{{path}}",
    "arXiv": "https://arxiv.org/abs/{{path}}",
}

# The notebook pages hold the outputs export_notebooks.py computed: myst-nb
# runs none, and renders the Markdown they output, e.g. tables, as MyST,
# leaving out what they write to stderr, e.g. a dependency's warnings.
nb_execution_mode = "off"
nb_render_markdown_format = "myst"
nb_output_stderr = "remove"

master_doc = "index"

html_baseurl = os.environ.get(
    "READTHEDOCS_CANONICAL_URL", "https://docs.discopy.org")


# Read the Docs runs no notebook, as a pull request's build does: run one
# after another they take longer than its 15-minute limit on their own. It
# shows instead the outputs the `build` workflow computed on `main` and
# pushed to the `rendered-notebooks` branch.
if os.environ.get("READTHEDOCS") == "True":
    import export_notebooks
    os.environ.setdefault(export_notebooks.SKIP, "1")
    os.environ.setdefault(
        export_notebooks.RENDERED, "{}/archive/refs/heads/{}.tar.gz".format(
            export_notebooks.REPOSITORY, export_notebooks.BRANCH))


def short_toctree_titles(_app, doctree):
    """
    Show an API page in a toctree, e.g. the sidebar, by its last name, e.g.
    ``symmetric`` under ``feedback.closed``, while its own page is titled
    ``feedback.closed.symmetric`` by ``_templates/module.rst``.
    """
    from sphinx import addnodes
    for toctree in doctree.findall(addnodes.toctree):
        toctree["entries"] = [
            (title, ref) if title or not ref.startswith("_api/")
            else (ref.rsplit(".", 1)[-1], ref)
            for title, ref in toctree["entries"]]


def setup(app):
    # Before the toctree collector, at the default priority 500, copies them.
    app.connect("doctree-read", short_toctree_titles, priority=400)
    # Run the marimo notebooks (docs/notebooks/*.md and
    # docs/notebooks/photonic/*.md) and export them to the .ipynb pages
    # myst-nb renders, before Sphinx reads the sources.
    import export_notebooks
    app.connect("builder-inited", lambda _app: export_notebooks.generate())
