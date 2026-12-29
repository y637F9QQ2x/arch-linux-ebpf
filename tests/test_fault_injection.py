"""Graceful per-element degradation, asserted globally (fake API).

Every Binary Ninja call the adapter makes on a view is listed in ``_FAULT_INJECTED`` with the tests that make it
raise; ``test_every_view_call_of_the_adapter_is_fault_injected`` reads the adapter's source, so a new call cannot
be added without such a test.  Every property read of a Binary Ninja object goes through ``bn_adapter.view_attr``
(one guard), which ``test_property_reads_go_through_the_one_guard`` asserts.
"""

from __future__ import annotations

import ast
import pathlib

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf import plugin
from arch_linux_ebpf.core.errors import BoundedNotes
from test_adapter import _COUNTERS, _VIEW_CALLS, _view


@pytest.fixture(autouse=True)
def _fresh_registration(monkeypatch):
    monkeypatch.setattr(adapter, "_STATE", adapter.Registration())
    monkeypatch.setattr(adapter, "_CALL_TARGETS", type(adapter._CALL_TARGETS)())


@pytest.fixture
def archs():
    state = adapter.register_architectures()
    return state.architectures[adapter.ARCH_LE], state.architectures[adapter.ARCH_BE]


def test_every_failing_write_skips_only_its_patch(archs):
    """Fault injection on ``write``: when every write raises, each patch is skipped with the reason, nothing else
    of the pass differs from a pass without the fault, and the pass is one undo step that is not reverted."""
    reference = adapter.annotate(_view(archs), adapter.AnnotateOptions()).summary
    view = _view(archs)

    def broken(*args, **kwargs):
        raise RuntimeError("write broke")

    view.write = broken
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert view.undo_groups == 1 and view.reverted == 0 and not summary.cancelled
    assert summary.patches_applied == 0 and reference.patches_applied > 0
    assert sum(why == "not written: write broke" for _w, why in summary.skipped) == reference.patches_applied
    for counter in _COUNTERS:
        if counter != "patches_applied":
            assert getattr(summary, counter) == getattr(reference, counter), counter


def test_a_failing_transaction_changes_nothing(archs):
    """``undoable_transaction`` is the one whole-pass boundary (not a per-element access): when it cannot be
    opened the pass raises before any change, so the view is left exactly as it was."""
    view = _view(archs)

    def broken():
        raise RuntimeError("no undo")

    view.undoable_transaction = broken
    with pytest.raises(RuntimeError, match="no undo"):
        adapter.annotate(view, adapter.AnnotateOptions())
    assert not view.functions and not view.writes and view.undo_groups == 0


#: Every Binary Ninja call the adapter makes on a view, with the tests that make it raise (fault injection).
#: ``test_every_view_call_of_the_adapter_is_fault_injected`` reads the adapter's source, so a new call cannot be
#: added without a test that shows a failure of it skips only the element it concerns.
_FAULT_INJECTED = {
    **{method: ("test_a_failing_view_call_skips_only_that_change",) for method in _VIEW_CALLS},
    "define_data_var": ("test_marking_before_annotation_degrades_per_global",),
    "get_next_data_var_after": ("test_sweep_r5.py::test_a_failing_next_variable_lookup_skips_only_that_global",),
    "write": ("test_every_failing_write_skips_only_its_patch", "test_refused_and_failing_writes_are_reported"),
    "undoable_transaction": ("test_a_failing_transaction_changes_nothing",),
    "update_analysis": ("test_a_failing_analysis_update_keeps_the_committed_annotation",),
    "show_markdown_report": ("test_plugin.py::test_a_failing_report_never_fails_a_finished_pass",),
}


_VIEW_NAMES = {"bv", "raw", "view", "parent"}
_SOURCES = ("bn_adapter.py", "bn_build.py", "plugin.py")
#: Functions that read view properties with a bare ``getattr`` on purpose, inside their own ``try``: the size of the
#: file (a failure is the plain "the file could not be read" ParseError) and the cache geometry (None, not 0).
_BARE_GETATTR_ALLOWED = {"read_object_bytes", "_geometry", "view_attr"}


def _functions(tree):
    """``(enclosing function name, node)`` for every node of ``tree``."""
    def walk(node, owner):
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else owner
            yield name, child
            yield from walk(child, name)
    yield from walk(tree, "")


def _view_calls_in(source: str):
    """``(method, line)`` of every call ``<view>.method(...)`` in ``source``."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) and node.func.value.id in _VIEW_NAMES:
            yield node.func.attr, node.lineno


def _bare_view_getattrs_in(source: str):
    """``(function, attribute, line)`` of every bare ``getattr(<view>, "...")`` in ``source``."""
    for owner, node in _functions(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
                and node.args and isinstance(node.args[0], (ast.Name, ast.Call)):
            first = node.args[0]
            while isinstance(first, ast.Call) and isinstance(first.func, ast.Name) and first.func.id == "getattr":
                first = first.args[0] if first.args else None
            if isinstance(first, ast.Name) and first.id in _VIEW_NAMES:
                yield owner, getattr(node.args[1], "value", "?") if len(node.args) > 1 else "?", node.lineno


def _source(name: str) -> str:
    return (pathlib.Path(adapter.__file__).parent / name).read_text(encoding="utf-8")


def test_every_view_call_of_the_adapter_is_fault_injected():
    """Invariant (graceful per-element degradation): every method the plugin calls on a view (or its raw parent)
    is listed in ``_FAULT_INJECTED`` with tests that make it raise, and those tests exist."""
    called = {}
    for name in _SOURCES:
        for method, line in _view_calls_in(_source(name)):
            called.setdefault(method, f"{name}:{line}")
    missing = {method: where for method, where in called.items() if method not in _FAULT_INJECTED}
    assert not missing, f"view calls without a fault-injection test: {missing}"
    tests_text = "\n".join(path.read_text(encoding="utf-8") for path in pathlib.Path(__file__).parent.glob("test_*.py"))
    for method, tests in _FAULT_INJECTED.items():
        for test in tests:
            assert f"def {test.rpartition('::')[2]}(" in tests_text, (method, test)
    assert {"read", "write", "define_data_var", "define_user_data_var", "store_metadata"} <= set(called)


def test_property_reads_go_through_the_one_guard():
    """Invariant: no property of a view is read with a bare ``getattr`` (which lets a raising property escape)
    outside the allow-listed functions; every other read goes through ``bn_adapter.view_attr``."""
    found = [(name, owner, attr, line) for name in _SOURCES for owner, attr, line in _bare_view_getattrs_in(_source(name))
             if owner not in _BARE_GETATTR_ALLOWED]
    assert not found, found
    assert "view_attr(bv, " in _source("bn_adapter.py") and "adapter.view_attr(" in _source("plugin.py")


def test_the_inventories_see_every_form():
    sample = ("def f(bv, raw):\n    bv.read(0, 1)\n    raw.write(0, b'')\n"
              "    getattr(getattr(bv, 'file', None), 'filename', '')\n    getattr(other, 'x', None)\n")
    assert sorted(name for name, _line in _view_calls_in(sample)) == ["read", "write"]
    assert [(owner, attr) for owner, attr, _l in _bare_view_getattrs_in(sample)] == [("f", "filename"), ("f", "file")]


class _Hostile:
    """A closing view: every property read raises."""

    def __getattr__(self, name):
        raise RuntimeError(f"{name} is gone")


def test_raising_properties_degrade_to_defaults():
    """Fault injection over every guarded property read: a view whose every property raises is not an eBPF view,
    has the name "view", a cache key, no platform, no abort flag and no patch record, and none of these raise."""
    view = _Hostile()
    assert adapter.view_attr(view, "file", "filename", default="x") == "x"
    assert adapter.view_source(view) == "view" and plugin._file_name(view) == "view"
    assert adapter.is_ebpf_view(view) is False and plugin._is_ebpf(view) is False
    assert adapter._cache_key(view)[0] == "object" and plugin._view_key(view) == ("object", id(view))
    assert adapter._platform_for(view) is None
    assert adapter._analysis_aborted(view)() is False
    assert adapter._patch_record(view, BoundedNotes()) is None
    assert adapter.view_attr(None, "arch", default=5) == 5 and adapter.view_attr(view) is view

    class BadName:
        def __str__(self):
            raise RuntimeError("no str")

    named = type("Named", (), {"file": type("F", (), {"filename": BadName()})()})()
    assert adapter.view_source(named) == "view"
