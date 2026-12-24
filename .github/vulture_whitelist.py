"""Names vulture reports unused that were there when the check began.

Read by vulture alone, never imported: delete an entry with the code it
names, or once something uses it. Regenerate with
``vulture --make-whitelist`` only to drop entries, never to add one.
"""
# flake8: noqa

_.__signature__  # unused attribute (benchmark/config.py:34, discopy/abc.py:944, discopy/copydiscard.py:868)
collect_ignore  # unused variable (benchmark/conftest.py:4)
delaying  # unused function (discopy/abc.py:734)
ev_left  # unused function (discopy/abc.py:1445)
ev_right  # unused function (discopy/abc.py:1452)
comultiplication  # unused function (discopy/abc.py:2421)
multiplication  # unused function (discopy/abc.py:2531)
twisting  # unused function (discopy/abc.py:2607)
dagger_monoidality_monoidal  # unused variable (discopy/closed/copydiscard.py:331, discopy/closed/monoidal.py:478, discopy/pivotal.py:304)
dagger_contravariance_monoidal  # unused variable (discopy/closed/monoidal.py:474, discopy/pivotal.py:303)
_.is_progressive  # unused property (discopy/combinatorial.py:2322)
_.dagger_involution_rigid  # unused attribute (discopy/compact.py:258)
_.unary_head  # the checkpoint's parameter, which load_state_dict reads (discopy/lambek/spindle.py:204)
_.dagger_contravariance_rigid  # unused attribute (discopy/compact.py:260)
_.dagger_monoidality_symmetric  # unused attribute (discopy/compact.py:262)
IGNORE_WARNINGS  # unused variable (discopy/config.py:38)
dagger_involution_traced  # unused variable (discopy/feedback/__init__.py:549)
dagger_contravariance_traced  # unused variable (discopy/feedback/__init__.py:551)
from_spacy  # unused function (discopy/lambek/dependency.py:22)
_.infix_finditer  # unused attribute (discopy/lambek/tokenise.py:65)
set_backend  # unused function (discopy/matrix.py:1194)
dagger_monoidality_symmetric  # unused variable (discopy/symmetric.py:295)
CtrlX  # read by discopy/photonic/README.md, run by test/photonic/readme.py
_.strict_phase_types  # read by pyzx.utils, set by discopy/photonic/core/zx.py
dagger_involution_rigid  # unused variable (discopy/pivotal.py:288)
dagger_contravariance_rigid  # unused variable (discopy/pivotal.py:291)
rotate_contravariance_rigid  # unused variable (discopy/pivotal.py:297)
adjunction_rigid  # unused variable (discopy/pivotal.py:301)
_.return_value  # unused attribute (discopy/quantum/tk.py:435, discopy/quantum/tk.py:438, test/utils.py:23)
has_content  # unused variable (docs/_ext/youtube.py:98)
required_arguments  # unused variable (docs/_ext/youtube.py:99)
optional_arguments  # unused variable (docs/_ext/youtube.py:100)
final_argument_whitespace  # unused variable (docs/_ext/youtube.py:101)
option_spec  # unused variable (docs/_ext/youtube.py:102)
default_priority  # the order Sphinx runs a post-transform in (docs/_ext/typehints.py:100)
author  # unused variable (docs/conf.py:17)
copyright  # unused variable (docs/conf.py:18)
release  # unused variable (docs/conf.py:21)
extensions  # unused variable (docs/conf.py:29)
bibtex_bibfiles  # unused variable (docs/conf.py:43)
graphviz_output_format  # unused variable (docs/conf.py:44)
autosummary_generate  # unused variable (docs/conf.py:46)
autodoc_mock_imports  # unused variable (docs/conf.py:50)
autodoc_typehints  # unused variable (docs/conf.py:52)
autodoc_typehints_format  # unused variable (docs/conf.py:53)
autodoc_inherit_docstrings  # unused variable (docs/conf.py:54)
napoleon_use_admonition_for_examples  # unused variable (docs/conf.py:56)
toc_object_entries_show_parents  # read by sphinx (docs/conf.py)
templates_path  # unused variable (docs/conf.py:59)
exclude_patterns  # unused variable (docs/conf.py:68)
html_theme  # unused variable (docs/conf.py:78)
html_static_path  # unused variable (docs/conf.py:83)
html_css_files  # unused variable (docs/conf.py:84)
html_js_files  # unused variable (docs/conf.py:85)
html_favicon  # unused variable (docs/conf.py:86)
html_title  # unused variable (docs/conf.py:88)
html_theme_options  # unused variable (docs/conf.py:90)
myst_enable_extensions  # unused variable (docs/conf.py:100)
myst_heading_anchors  # unused variable (docs/conf.py:101)
myst_url_schemes  # unused variable (docs/conf.py:102)
nb_execution_mode  # read by myst-nb (docs/conf.py:111)
nb_render_markdown_format  # read by myst-nb (docs/conf.py:112)
nb_output_stderr  # read by myst-nb (docs/conf.py:113)
master_doc  # unused variable (docs/conf.py:109)
html_baseurl  # unused variable (docs/conf.py:111)
pytest_configure  # unused function (proptest/conftest.py:65)
pytest_addoption  # unused function (proptest/conftest.py:137, test/plugin.py:44)
pytest_terminal_summary  # unused function (proptest/conftest.py:178)
l0  # unused variable (test/drawing/nicer.py:24)
_.pre_tokenizer  # unused attribute (test/lambek/bobcat.py:108)
complicated_xor  # unused function (test/photonic/test_feed_forward.py:58)
double_precision  # unused function (test/photonic/test_sampling.py:22)
kron_truncation_Z  # unused function (test/photonic/test_zw_truncated_arrays.py:145)
pytest_ignore_collect  # unused function (test/plugin.py:57)
pytest_collect_file  # unused function (test/plugin.py:79)
pytest_collection_modifyitems  # unused function (test/plugin.py:94)
pytest_sessionfinish  # unused function (test/plugin.py:105)

# Live: Backend.draw_boxes calls each by name from its table of
# (draw_as_* attribute, method) pairs, getattr(self, method).
_.draw_dual_rail_cup  # unused method (discopy/drawing/backend.py:1135)
_.draw_dual_rail_cap  # unused method (discopy/drawing/backend.py:1159)
_.draw_discard  # unused method (discopy/drawing/backend.py:1475)
_.draw_loop  # unused method (discopy/drawing/backend.py:1490)
_.draw_measure  # unused method (discopy/drawing/backend.py:1528)
_.draw_dual_rail_braid  # unused method (discopy/drawing/backend.py:1539)
_.draw_dual_rail_twist  # unused method (discopy/drawing/backend.py:1565)
_.draw_brakets  # unused method (discopy/drawing/backend.py:1639)
invariance_gamma_gamma  # an axiom of interaction.Token, read by the property matrix
invariance_delta_delta  # an axiom of interaction.Token, read by the property matrix
invariance_epsilon_epsilon  # an axiom of interaction.Token, read by the property matrix
invariance_gamma_delta  # an axiom of interaction.Token, read by the property matrix
invariance_gamma_epsilon  # an axiom of interaction.Token, read by the property matrix
invariance_delta_epsilon  # an axiom of interaction.Token, read by the property matrix
invariance_delta_labels  # an axiom of interaction.Token, read by the property matrix
