"""Load the repository's entry point the way Binary Ninja does: as a package with an arbitrary name."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import binaryninja as bn
import pytest

from golden_objects import object_bytes

ROOT = Path(__file__).resolve().parent.parent
MENU = "Linux eBPF Architecture"
EXPECTED_COMMANDS = [f"{MENU}\\Annotate eBPF Object", f"{MENU}\\Show eBPF Report (No Changes)"]


def load_entry_point(name=None):
    name = name or f"installed_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return name


@pytest.fixture
def unload():
    names = []
    yield names
    for name in names:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]


def test_commands_and_architectures_registered_under_a_random_package_name(unload):
    name = load_entry_point()
    unload.append(name)
    assert [c["name"] for c in bn.PluginCommand.registered] == EXPECTED_COMMANDS
    assert all(callable(c["action"]) and callable(c["is_valid"]) and c["description"]
               for c in bn.PluginCommand.registered)
    plugin = sys.modules[f"{name}.arch_linux_ebpf.plugin"]
    assert sys.modules[f"{name}.arch_linux_ebpf.bn_adapter"] is plugin.adapter
    assert f"{name}.arch_linux_ebpf.core.isa" in sys.modules  # relative imports resolved inside the package
    for key in ("applyRelocations", "createStubs", "showReport"):
        assert bn.Settings().contains(f"arch_linux_ebpf.{key}"), key
    assert "ebpf" in bn.Architecture and "ebpf_be" in bn.Architecture
    assert len(bn.BinaryViewType["ELF"].arch_registrations) == 2


def test_second_register_call_is_a_no_op(unload):
    name = load_entry_point()
    unload.append(name)
    plugin = sys.modules[f"{name}.arch_linux_ebpf.plugin"]
    assert plugin._REGISTERED is True
    before = list(bn.PluginCommand.registered)
    plugin.register()
    plugin.register()
    assert bn.PluginCommand.registered == before and len(before) == len(EXPECTED_COMMANDS)


def test_entry_point_is_silent_without_binary_ninja(unload, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)  # "import binaryninja" now raises ImportError
    name = load_entry_point()
    unload.append(name)
    assert bn.PluginCommand.registered == []
    assert f"{name}.arch_linux_ebpf.plugin" not in sys.modules


def test_import_errors_inside_the_plugin_are_not_hidden(unload, monkeypatch):
    name = f"installed_{uuid.uuid4().hex}"
    unload.append(name)
    monkeypatch.setitem(sys.modules, f"{name}.arch_linux_ebpf.core.report", None)
    with pytest.raises(ImportError, match="core.report"):
        load_entry_point(name)
    assert bn.PluginCommand.registered == []


def test_entry_point_imported_as_a_plain_module_is_silent():
    spec = importlib.util.spec_from_file_location("__init__", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert not module.__package__
    spec.loader.exec_module(module)
    assert bn.PluginCommand.registered == []


def test_registered_actions_work_through_the_wrappers(unload):
    name = load_entry_point()
    unload.append(name)
    commands = {c["name"]: c for c in bn.PluginCommand.registered}
    report = commands[f"{MENU}\\Show eBPF Report (No Changes)"]
    adapter = sys.modules[f"{name}.arch_linux_ebpf.bn_adapter"]
    views = __import__("views")
    view = views.object_view(object_bytes("el_v2"), arch=bn.Architecture["ebpf"],
                             platform=adapter.registration().platforms["ebpf"])
    assert report["is_valid"](view) is True and report["is_valid"](None) is False
    task = report["action"](view)
    assert task.completed and not view.functions
    broken = commands[f"{MENU}\\Annotate eBPF Object"]
    assert broken["action"](None) is None  # a failing action is logged, not raised
    assert any("annotate_command failed" in t for lvl, t, _g in bn.LOG if lvl == "error")


def test_a_second_copy_under_another_package_name_registers_nothing(unload):
    first = load_entry_point()
    second = load_entry_point()
    unload.extend([first, second])
    assert [c["name"] for c in bn.PluginCommand.registered] == EXPECTED_COMMANDS  # once, not twice
    assert getattr(bn, sys.modules[f"{first}.arch_linux_ebpf.plugin"].PROCESS_MARKER) == \
        f"{first}.arch_linux_ebpf.plugin"
    assert sys.modules[f"{second}.arch_linux_ebpf.plugin"]._REGISTERED is True
    assert any(level == "warn" and "is already loaded" in text and second in text for level, text, _l in bn.LOG)
    assert len(bn.BinaryViewType["ELF"].arch_registrations) == 2
