"""Settings for the website: python -m sphinx docs docs/_build/html"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import ashmath               # noqa: E402
import make_reference        # noqa: E402

project = "ashmath"
author = "SailorEclipse314"
copyright = "2026, " + author
version = release = ashmath.__version__

extensions = ["sphinx.ext.autodoc", "sphinx.ext.viewcode", "numpydoc"]
exclude_patterns = ["_build"]
default_role = "py:obj"
smartquotes = False                      # so that code copied from the text works

autodoc_typehints = "none"
numpydoc_show_class_members = False      # autodoc lists the methods already
python_use_unqualified_type_names = True
add_module_names = False
toc_object_entries_show_parents = "hide"

html_theme = "pydata_sphinx_theme"
html_title = "ashmath"
html_static_path = ["_static"]
html_css_files = ["ashmath.css"]
html_show_sourcelink = False
html_theme_options = {
    "github_url": "https://github.com/SailorEclipse314/ashmath",
    "show_prev_next": False,
    "navigation_with_keys": False,
}
html_sidebars = {"index": [], "getting_started": [], "gallery": [], "whats_new": []}

make_reference.write_pages(os.path.join(HERE, "reference"))


def setup(app):
    # before numpydoc, which has the usual priority, 500
    app.connect("autodoc-process-docstring", make_reference.plain_to_rst, priority=400)
    app.connect("autodoc-process-signature", make_reference.without_slash, priority=400)
