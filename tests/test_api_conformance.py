"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "arch_linux_ebpf"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "bn_build.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

LLIL_BUILDERS = ["__init__", "append", "nop", "set_reg", "reg", "const", "const_pointer", "load", "store", "add", "sub",
                 "mult", "div_unsigned", "div_signed", "mod_unsigned", "mod_signed", "and_expr", "or_expr",
                 "xor_expr", "shift_left", "logical_shift_right", "arith_shift_right", "neg_expr", "sign_extend",
                 "zero_extend", "low_part", "compare_equal", "compare_not_equal", "compare_signed_less_than",
                 "compare_unsigned_less_than", "compare_signed_less_equal", "compare_unsigned_less_equal",
                 "compare_signed_greater_equal", "compare_unsigned_greater_equal", "compare_signed_greater_than",
                 "compare_unsigned_greater_than", "jump", "call", "ret", "undefined", "unimplemented", "goto",
                 "if_expr", "mark_label", "get_label_for_address", "add_label_for_address"]
VIEW_METHODS = ["read", "write", "get_section_by_name", "get_address_for_data_offset", "add_user_segment",
                "add_user_section", "get_function_at", "create_user_function", "get_symbol_at", "define_user_symbol",
                "define_user_data_var", "get_comment_at", "set_comment_at", "get_tag_type", "create_tag_type",
                "add_tag", "add_user_data_ref", "store_metadata", "query_metadata", "undoable_transaction",
                "update_analysis", "show_markdown_report", "get_tags_at", "get_data_var_at", "define_data_var",
                "get_data_refs_from", "get_previous_data_var_before", "get_next_data_var_after"]
MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["show_message_box", "show_markdown_report"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register"],
    ("settings.py", "Settings"): ["register_group", "register_setting", "contains", "get_bool", "set_bool"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): VIEW_METHODS,
    ("binaryview.py", "BinaryViewType"): ["register_arch", "register_default_platform",
                                          "add_binaryview_finalized_event"],
    ("architecture.py", "Architecture"): ["register", "register_calling_convention", "get_instruction_info",
                                          "get_instruction_text", "get_instruction_low_level_il"],
    ("architecture.py", "InstructionInfo"): ["add_branch"],
    ("callingconvention.py", "CallingConvention"): ["__init__"],
    ("platform.py", "Platform"): ["__init__", "register", "register_calling_convention"],
    ("lowlevelil.py", "LowLevelILLabel"): ["__init__"],
    ("lowlevelil.py", "LowLevelILFunction"): LLIL_BUILDERS,
    ("types.py", "Symbol"): ["__init__"],
    ("types.py", "FunctionParameter"): ["__init__"],
    ("types.py", "Type"): ["void", "int", "pointer_of_width", "named_type_reference", "function", "array",
                           "mutable_copy", "immutable_copy"],
}
CLASS_ATTRIBUTES = {
    ("architecture.py", "Architecture"): ["name", "endianness", "address_size", "default_int_size", "instr_alignment",
                                          "max_instr_length", "opcode_display_length", "regs", "stack_pointer",
                                          "link_reg", "flags", "flag_write_types", "default_calling_convention"],
    ("architecture.py", "RegisterInfo"): ["full_width_reg", "size", "offset", "extend", "index"],
    ("architecture.py", "InstructionInfo"): ["length", "branches"],
    ("architecture.py", "InstructionTextToken"): ["type", "text", "value"],
    ("callingconvention.py", "CallingConvention"): ["name", "int_arg_regs", "int_return_reg", "caller_saved_regs",
                                                    "callee_saved_regs", "eligible_for_heuristics"],
    ("platform.py", "Platform"): ["name", "default_calling_convention"],
    ("binaryview.py", "BinaryView"): ["parent_view", "arch", "platform", "file", "start", "length",
                                      "analysis_is_aborted"],
    ("binaryview.py", "Section"): ["start", "length"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("types.py", "CoreSymbol"): ["name", "auto"],
    ("lowlevelil.py", "LowLevelILFunction"): ["source_function"],
    ("function.py", "Function"): ["view"],
    ("binaryview.py", "Tag"): ["type", "data"],
    ("binaryview.py", "TagType"): ["name"],
    ("binaryview.py", "CoreDataVariable"): ["type", "auto_discovered", "address"],
    ("types.py", "Type"): ["volatile"],
    ("types.py", "TypeBuilder"): ["volatile"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
}
ENUMS = ["Endianness", "SegmentFlag", "SectionSemantics", "SymbolType", "MessageBoxButtonSet", "MessageBoxIcon",
         "MessageBoxButtonResult", "NamedTypeReferenceClass", "BranchType", "ImplicitRegisterExtend",
         "InstructionTextTokenType", "SettingsScope", "TypeClass", "ReferenceType", "MetadataStoreFlag"]


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _method(module, cls, name):
    return next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)


def _defined(cls_node) -> set:
    names = {n.name for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    names |= {n.target.id for n in cls_node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    for node in cls_node.body:
        if isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = _method(module, cls, name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[:len(real_params)] == real_params, (cls, name, real_params)


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    assert name in _defined(_class(_tree(module), cls)), f"{cls}.{name} is not defined by the real API"
    fake_cls = getattr(fake, cls)
    source = inspect.getsource(fake_cls)
    assert hasattr(fake_cls, name) or name in getattr(fake_cls, "__annotations__", {}) or \
        f"self.{name} =" in source or f"self._{name} =" in source, name


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def _bn_attributes():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
    return used


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = _bn_attributes()
    assert {"Architecture", "CallingConvention", "Platform", "BinaryViewType", "LowLevelILLabel", "InstructionInfo",
            "InstructionTextToken", "RegisterInfo", "PluginCommand", "Settings", "BackgroundTaskThread", "Symbol",
            "Type", "FunctionParameter"} <= used
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def _calls_on(owner_names):
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            if isinstance(owner, ast.Name) and owner.id in owner_names:
                yield node.func.attr, node


def _fits(node, params, name):
    assert len(node.args) <= len(params), (name, params)
    assert all(k.arg in params for k in node.keywords), (name, params)


def test_view_methods_the_plugin_calls_exist_and_fit():
    view = _class(_tree("binaryview.py"), "BinaryView")
    defined = {n.name: n for n in view.body if isinstance(n, ast.FunctionDef)}
    called = set()
    for name, node in _calls_on({"bv"}):
        called.add(name)
        assert name in defined, name
        _fits(node, _real_params(defined[name]), name)
    assert called and called <= set(VIEW_METHODS)


def test_llil_builders_the_adapter_calls_exist():
    function = _class(_tree("lowlevelil.py"), "LowLevelILFunction")
    defined = {n.name for n in function.body if isinstance(n, ast.FunctionDef)}
    names = {name for name, _node in _calls_on({"il"})}
    # The unary, binary and comparison builders the adapter calls through the table of the lifting plan.
    from arch_linux_ebpf.core import lift_plan

    table = set(lift_plan.LLIL_METHODS.values())
    assert set(lift_plan.LLIL_METHODS) == set(lift_plan.BINARY_OPS + lift_plan.COMPARE_OPS + lift_plan.UNARY_OPS)
    names |= table
    assert names and names <= defined, names - defined
    assert names <= set(LLIL_BUILDERS)


def test_plugin_call_sites_fit_the_real_signatures():
    targets = {
        "log_debug": ("log.py", None, "log_debug"), "log_info": ("log.py", None, "log_info"),
        "log_warn": ("log.py", None, "log_warn"), "log_error": ("log.py", None, "log_error"),
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "Symbol": ("types.py", "Symbol", "__init__"), "Settings": ("settings.py", "Settings", "__init__"),
        "FunctionParameter": ("types.py", "FunctionParameter", "__init__"),
        "LowLevelILLabel": ("lowlevelil.py", "LowLevelILLabel", "__init__"),
    }
    seen = set()
    for name, node in _calls_on({"bn"}):
        if name not in targets:
            continue
        seen.add(name)
        module, cls, function = targets[name]
        body = _class(_tree(module), cls).body if cls else _tree(module).body
        real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
        _fits(node, [p for p in _real_params(real) if p != "handle"], name)
    assert {"show_message_box", "Symbol", "FunctionParameter", "Settings", "LowLevelILLabel"} <= seen


def test_type_constructor_call_sites_fit():
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                    isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "Type"):
                real = _method("types.py", "Type", node.func.attr)
                _fits(node, _real_params(real), node.func.attr)
                seen.add(node.func.attr)
    assert seen == {"void", "int", "pointer_of_width", "named_type_reference", "function", "array"}


def test_dataclass_records_the_adapter_builds():
    """RegisterInfo, InstructionTextToken and InstructionInfo are dataclasses whose field order the calls rely on."""
    for cls, fields in (("RegisterInfo", ["full_width_reg", "size", "offset", "extend"]),
                        ("InstructionTextToken", ["type", "text", "value"]),
                        ("InstructionInfo", ["length"])):
        real = _class(_tree("architecture.py"), cls)
        assert any(getattr(d, "id", getattr(getattr(d, "func", None), "id", "")) == "dataclass"
                   for d in real.decorator_list), cls
        annotated = [n.target.id for n in real.body if isinstance(n, ast.AnnAssign)]
        assert annotated[:len(fields)] == fields, (cls, annotated)


def test_architecture_registration_refuses_duplicates_like_the_fake():
    source = ast.unparse(_method("architecture.py", "Architecture", "register"))
    assert "is already registered" in source and "BNRegisterArchitecture" in source
    assert "ExternalSectionSemantics" in {m.name for m in fake.SectionSemantics}
    contains = _class(_tree("architecture.py"), "_ArchitectureMetaClass")
    assert {"__getitem__", "__contains__"} <= {n.name for n in contains.body if isinstance(n, ast.FunctionDef)}
