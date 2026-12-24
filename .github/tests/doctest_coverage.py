"""Tests for the check that new public names of discopy/ have a doctest."""

BASE = '''
class Old:
    """>>> Old()"""
    def kept(self):
        pass
'''

HEAD = '''
class Old:
    """>>> Old()"""
    def kept(self):
        pass
    def added(self):
        """No example."""
    def shown(self):
        """>>> Old().shown()"""
    def _private(self):
        pass
    @axiom
    def law(cls):
        pass

class New:
    """>>> New()"""
    def method(self):
        pass

class Bare:
    pass

def function():
    pass

def _helper():
    pass
'''


def run(module, status="M", labels=()):
    return module.problems(
        [(status, "discopy/x.py", "discopy/x.py")], set(labels),
        lambda _: HEAD, lambda _: BASE)


def test_only_new_public_names_without_a_doctest_fail(doctest_coverage):
    found = {p.split(": ")[1].split(" ")[0] for p in run(doctest_coverage)}
    assert found == {"Old.added", "Bare", "function"}


def test_a_new_file_has_no_base(doctest_coverage):
    found = {p.split(": ")[1].split(" ")[0]
             for p in run(doctest_coverage, status="A")}
    assert found == {"Bare", "function"}


def test_the_label_opts_out(doctest_coverage):
    assert run(doctest_coverage, labels=["no-doctest"]) == []


def test_only_python_under_discopy_counts(doctest_coverage):
    assert doctest_coverage.problems(
        [("M", "test/x.py", "test/x.py"),
         ("M", "discopy/x.md", "discopy/x.md"),
         ("D", "discopy/y.py", "discopy/y.py")],
        set(), lambda _: HEAD, lambda _: "") == []


def test_a_moved_file_reads_its_old_path(doctest_coverage):
    read = {"discopy/old.py": BASE}.get
    found = doctest_coverage.problems(
        [("R087", "discopy/old.py", "discopy/pkg/new.py")], set(),
        lambda _: HEAD, lambda path: read(path, ""))
    assert {p.split(": ")[1].split(" ")[0] for p in found} \
        == {"Old.added", "Bare", "function"}


def test_a_setter_keeps_its_getter_doctest(doctest_coverage):
    source = """
class Old:
    @property
    def size(self):
        \""">>> Old().size\"""
    @size.setter
    def size(self, value):
        pass
"""
    assert doctest_coverage.names(source)["Old.size"] == (True, False)


def test_public_definitions_in_control_flow(doctest_coverage):
    source = '''
if backend:
    def available():
        def local():
            pass

class Adapter:
    try:
        async def connect(self):
            pass
    except ImportError:
        pass
'''
    assert set(doctest_coverage.names(source)) == {
        "available", "Adapter", "Adapter.connect"}
