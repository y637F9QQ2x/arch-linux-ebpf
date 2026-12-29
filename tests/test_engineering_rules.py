"""Static checks of the repository's engineering rules (no plugin code is executed)."""

from __future__ import annotations

import ast
import fnmatch
import io
import os
import sys
import tokenize
import unicodedata

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "arch_linux_ebpf")


def _python_files(base: str) -> list:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = sorted(name for name in subdirectories if name not in ("__pycache__", ".pytest_cache"))
        found.extend(os.path.join(directory, name) for name in sorted(files) if name.endswith(".py"))
    return found


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))
TEST_FILES = _python_files(os.path.join(ROOT, "tests"))
BN_FILES = {os.path.join(PACKAGE, name) for name in ("bn_adapter.py", "bn_build.py", "plugin.py")}
CORE_MODULES = ("elf_records", "errors", "helpers", "isa", "lift_plan", "objfile", "provenance", "reader", "relocs",
                "report", "sections", "text")


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list:
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((0, alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return result


def test_the_required_layout_exists():
    names = {_rel(path) for path in PACKAGE_FILES}
    assert {"__init__.py", "arch_linux_ebpf/__init__.py", "arch_linux_ebpf/bn_adapter.py", "arch_linux_ebpf/bn_build.py",
            "arch_linux_ebpf/plugin.py",
            "arch_linux_ebpf/core/__init__.py"} | {f"arch_linux_ebpf/core/{m}.py" for m in CORE_MODULES} == names
    tests = {_rel(path) for path in TEST_FILES}
    assert {"tests/conftest.py", "tests/fake_binaryninja/binaryninja/__init__.py", "tests/test_adapter.py",
            "tests/test_plugin.py", "tests/test_manifest.py", "tests/test_registration.py",
            "tests/test_core_fuzz.py", "tests/test_api_conformance.py", "tests/test_engineering_rules.py",
            "tests/asm.py", "tests/elfgen.py", "tests/views.py", "tests/plan_eval.py", "tests/golden_objects.py",
            "tests/golden/pack.py"} <= tests
    for module in CORE_MODULES:
        assert f"tests/test_core_{module}.py" in tests, module


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_imports_only_the_standard_library(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            assert level == 1, f"{_rel(path)}: core modules import only their siblings"
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", f"{_rel(path)} imports binaryninja"
        assert top in sys.stdlib_module_names, f"{_rel(path)} imports the non-stdlib module {module}"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_never_mentions_binaryninja_imports(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    assert "import binaryninja" not in source and "from binaryninja" not in source


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_package_imports_are_relative(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "arch_linux_ebpf", f"{_rel(path)} imports its own package absolutely"
        if top == "binaryninja":
            assert path in BN_FILES, f"{_rel(path)} must not import binaryninja"
        else:
            assert top != "binaryninjaui", f"{_rel(path)} must not import binaryninjaui"
            assert top in sys.stdlib_module_names, f"{_rel(path)} imports {module}"


def test_entry_point_has_the_required_shape():
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1 and first.module == "arch_linux_ebpf.plugin"
    assert [(alias.name, alias.asname) for alias in first.names] == [("register", "_r")]
    call = handler.body[1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and call.value.func.id == "_r"
    (except_handler,) = handler.handlers
    assert isinstance(except_handler.type, ast.Name) and except_handler.type.id == "ImportError"


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {"subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc",
                     "requests", "pickle", "marshal", "shelve", "ctypes", "multiprocessing", "webbrowser", "asyncio"}
DANGEROUS_OS = {"system", "popen", "startfile", "remove", "unlink"}
#: Whole families: os.spawnl/spawnv/spawnle/..., os.execv/execvp/execle/..., os.posix_spawn(p), os.fork/forkpty.
DANGEROUS_OS_PREFIXES = ("spawn", "exec", "posix_spawn", "fork")


def _dangerous_os(name: str) -> bool:
    return name in DANGEROUS_OS or name.startswith(DANGEROUS_OS_PREFIXES)


def _forbidden(tree: ast.AST) -> list:
    """What in ``tree`` runs dynamic code, starts processes, deletes files or opens the network."""
    problems = []
    for level, module, names in _imports(tree):
        if not level and module.split(".")[0] in DANGEROUS_MODULES:
            problems.append(f"imports {module}")
        if not level and module == "os":
            problems += [f"imports os.{name}" for name in names if _dangerous_os(name)]
        if not level and module == "builtins":
            problems += [f"imports builtins.{name}" for name in names if name in DANGEROUS_CALLS]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in DANGEROUS_CALLS:
                problems.append(f"{node.lineno} calls {func.id}")
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id == "os" and _dangerous_os(func.attr):
                    problems.append(f"{node.lineno} calls os.{func.attr}")
                if func.value.id == "builtins" and func.attr in DANGEROUS_CALLS:
                    problems.append(f"{node.lineno} calls builtins.{func.attr}")
                if func.value.id == "importlib" and func.attr == "import_module":
                    problems.append(f"{node.lineno} calls importlib.import_module")
    return problems


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_network_or_telemetry(path):
    assert _forbidden(_tree(path)) == [], _rel(path)


def test_the_forbidden_call_check_catches_indirect_forms():
    snippet = ("from os import execvp, path\nfrom builtins import eval as run\nimport builtins, os\n"
               "builtins.eval(x)\nos.posix_spawnp(a, b, c, d)\nos.forkpty()\nos.spawnvpe(1, a, b, c)\n"
               "os.path.join(a)\n")
    problems = _forbidden(ast.parse(snippet))
    assert problems == ["imports os.execvp", "imports builtins.eval", "4 calls builtins.eval",
                        "5 calls os.posix_spawnp", "6 calls os.forkpty", "7 calls os.spawnvpe"]
    assert _forbidden(ast.parse("import os\nos.path.exists(p)\nos.getcwd()\n")) == []


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_does_no_file_io(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "open", f"{_rel(path)}:{node.lineno} opens a file"
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("write_text", "write_bytes", "read_text", "read_bytes", "mkdir"), _rel(path)


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_module_level_mutable_state(path):
    """Module-level names in the core are bound once to immutable values (or functions/classes)."""
    tree = _tree(path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        if names == ["__all__"]:
            continue
        assert not isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)), (
            f"{_rel(path)}:{node.lineno} binds a mutable container at module level")
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in {"list", "dict", "set", "bytearray", "defaultdict"}, f"{_rel(path)}:{node.lineno}"
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Global,)), f"{_rel(path)}:{node.lineno} uses global state"
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            raise AssertionError(f"{_rel(path)} extends __all__ at run time")


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_raises_only_its_own_errors_or_argument_errors(path):
    allowed = {"ParseError", "LimitError", "AnalysisCancelled", "TypeError", "ValueError"}
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            assert name in allowed, f"{_rel(path)}:{node.lineno} raises {name}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_sources_parse_with_the_python_310_grammar(path):
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path, feature_version=(3, 10))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Match)], "keep to if/elif"


NEWER_NAMES = {
    ("typing", "Self"), ("typing", "override"), ("typing", "Never"), ("typing", "LiteralString"),
    ("typing", "assert_never"), ("typing", "reveal_type"), ("typing", "TypeVarTuple"), ("typing", "Unpack"),
    ("typing", "TypeAliasType"), ("datetime", "UTC"), ("itertools", "batched"), ("enum", "StrEnum"),
    ("contextlib", "chdir"), ("hashlib", "file_digest"), ("asyncio", "TaskGroup"),
}


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_apis_newer_than_python_310(path):
    tree = _tree(path)
    for _, module, names in _imports(tree):
        assert module.split(".")[0] != "tomllib", f"{_rel(path)} imports tomllib"
        for name in names:
            assert (module, name) not in NEWER_NAMES, f"{_rel(path)} imports {module}.{name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in NEWER_NAMES, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), f"{_rel(path)}:{node.lineno} uses PEP 695 generics"
        assert type(node).__name__ not in {"TypeAlias", "TryStar"}, f"{_rel(path)}:{node.lineno}"


def _quote(token_text: str) -> str:
    return token_text.lstrip("rRbBuUfF")[:1]


@pytest.mark.skipif(not hasattr(tokenize, "FSTRING_START"),
                    reason="Python < 3.12 already refuses to compile PEP 701 f-strings")
@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_fstrings_are_python_310_compatible(path):
    """No PEP 701 f-strings: no reused quote character or backslash inside a replacement field."""
    problems = []
    quotes = []
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.FSTRING_START:
            if quotes and _quote(token.string) == quotes[-1]:
                problems.append((token.start, token.string))
            quotes.append(_quote(token.string))
        elif token.type == tokenize.FSTRING_END and quotes:
            quotes.pop()
        elif quotes and token.type == tokenize.STRING:
            if _quote(token.string) == quotes[-1] or "\\" in token.string:
                problems.append((token.start, token.string))
    assert not problems, problems


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_modules_with_code_postpone_annotations(path):
    tree = _tree(path)
    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
        return
    assert any(isinstance(node, ast.ImportFrom) and node.module == "__future__" and
               any(a.name == "annotations" for a in node.names) for node in tree.body), _rel(path)


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_invisible_or_bidi_characters_in_sources(path):
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert not [(i, hex(ord(c))) for i, c in enumerate(text) if unicodedata.category(c) == "Cf"]


def test_text_files_are_utf8_lf_without_bom():
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in ("__pycache__", ".pytest_cache", ".git")]
        for name in files:
            if name.endswith((".py", ".md", ".json", ".toml", ".yml")) or \
                    name in ("LICENSE", ".gitignore", ".gitattributes"):
                with open(os.path.join(directory, name), "rb") as handle:
                    raw = handle.read()
                assert not raw.startswith(b"\xef\xbb\xbf"), name
                assert b"\r" not in raw, f"{name} has CR line endings"
                raw.decode("utf-8")


#: Signs of a machine's paths (home directories, user profiles, a local checkout root) that no shipped file may contain;
#: spelled in pieces so that this file does not match itself.
MACHINE_PATHS = tuple(a + b for a, b in ((b"/ho", b"me/"), (b"/Us", b"ers/"), (b"/ro", b"ot/"), (b":\\Us", b"ers"),
                                         (b":/Us", b"ers"), (b"AppD", b"ata"), (b":/To", b"ols"),
                                         (b":\\To", b"ols")))
#: Every file the repository may hold, by extension or name: text only, so no binary fixture can be bundled.
TEXT_SUFFIXES = (".py", ".md", ".json", ".toml", ".yml", ".c", ".sh")
TEXT_NAMES = ("LICENSE", ".gitignore", ".gitattributes")
SKIPPED_DIRS = ("__pycache__", ".pytest_cache", ".git", "htmlcov")


def _ignored(root: str):
    """``(directory names, file patterns)`` that the checkout's ``.gitignore`` excludes (never shipped)."""
    with open(os.path.join(root, ".gitignore"), encoding="utf-8") as handle:
        entries = [line.strip() for line in handle if line.strip() and not line.startswith("#")]
    return {e.rstrip("/") for e in entries if e.endswith("/")}, [e for e in entries if not e.endswith("/")]


def _repository_files(root: str = ROOT) -> list:
    """Every file the repository would ship: what ``.gitignore`` excludes (a local ``uv.lock`` or ``.venv``) is
    left out, as git leaves it out."""
    directories, patterns = _ignored(root)
    found = []
    for directory, subdirectories, files in os.walk(root):
        subdirectories[:] = sorted(name for name in subdirectories
                                   if name not in SKIPPED_DIRS and name not in directories
                                   and not any(fnmatch.fnmatch(name, p) for p in patterns))
        found.extend(os.path.join(directory, name) for name in sorted(files)
                     if not any(fnmatch.fnmatch(name, p) for p in patterns))
    return found


def test_local_tool_files_are_ignored_not_shipped(tmp_path):
    """Running the suite with uv inside the checkout leaves ``uv.lock`` (and maybe ``.venv``): ignored, they
    neither ship nor fail the fixture check; anything else that is not text still does."""
    directories, patterns = _ignored(ROOT)
    assert ".venv" in directories and "uv.lock" in patterns
    with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as handle:
        (tmp_path / ".gitignore").write_text(handle.read(), encoding="utf-8")
    (tmp_path / "uv.lock").write_bytes(b"version = 1\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "python.exe").write_bytes(b"MZ\x00")
    (tmp_path / "blob.bin").write_bytes(b"\x00")
    assert sorted(os.path.basename(p) for p in _repository_files(str(tmp_path))) == [".gitignore", "blob.bin"]


def test_no_bundled_binary_fixtures():
    """Only text files of at most 64 KiB: the golden objects are compressed text in tests/golden_objects.py."""
    assert not os.path.exists(os.path.join(ROOT, "tests", "data"))
    files = _repository_files()
    assert len(files) >= 30
    for path in files:
        name = os.path.basename(path)
        assert name.endswith(TEXT_SUFFIXES) or name in TEXT_NAMES, f"{_rel(path)} is not a text source"
        assert os.path.getsize(path) <= 64 * 1024, _rel(path)
        with open(path, "rb") as handle:
            raw = handle.read()
        raw.decode("utf-8")
        assert b"\x00" not in raw, _rel(path)
    for path in TEST_FILES:
        name = os.path.basename(path)
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        for needle in ("tests" + "/" + "data", "tests" + "\\" + "data"):  # in pieces: this file names neither
            assert needle not in source, _rel(path)
        if name.startswith("test_core_") and name not in ("test_core_errors.py", "test_core_reader.py",
                                                          "test_core_helpers.py", "test_core_sections.py"):
            assert "from golden_objects import" in source or "from asm import" in source or \
                "from elfgen import" in source, f"{_rel(path)} builds or loads its fixtures"


def test_the_golden_sources_are_shipped_with_their_objects():
    with open(os.path.join(ROOT, "tests", "golden", "build.sh"), encoding="utf-8") as handle:
        script = handle.read()
    assert "llvm-objdump" in script and "python3 pack.py" in script and "golden.c" in script
    import golden_objects

    assert golden_objects.NAMES == ("el_v1", "el_v2", "el_v3", "el_v4", "eb_v2", "eb_v4")
    for name in golden_objects.NAMES:
        assert golden_objects.object_bytes(name)[:4] == b"\x7fELF"
        assert "file format elf64-bpf" in golden_objects.objdump_text(name)


#: The em-dash and the en-dash, built from their code points so that this file holds neither.
DASHES = (chr(0x2014), chr(0x2013))


def test_no_em_or_en_dashes_in_shipped_text():
    """README, plugin.json and every shipped .py and .md file use plain hyphens, commas and parentheses."""
    checked = 0
    for path in _repository_files():
        if not path.endswith((".py", ".md", ".json", ".yml", ".toml")):
            continue
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        for dash in DASHES:
            assert dash not in text, f"{_rel(path)} contains U+{ord(dash):04X}"
        checked += 1
    assert checked >= 30


def test_shipped_files_name_no_machine_paths():
    shipped = PACKAGE_FILES + TEST_FILES + [os.path.join(ROOT, name) for name in (
        "README.md", "plugin.json", "pyproject.toml", "LICENSE", ".gitignore", ".gitattributes",
        os.path.join(".github", "workflows", "ci.yml"), os.path.join(".github", "workflows", "release.yml"),
        os.path.join("tests", "golden", "golden.c"), os.path.join("tests", "golden", "build.sh"),
        os.path.join("tests", "golden", "PROVENANCE.md"))]
    for path in shipped:
        with open(path, "rb") as handle:
            raw = handle.read()
        for needle in MACHINE_PATHS:
            assert needle not in raw, (_rel(path), needle)


ATTRIBUTION_PHRASES = ("co-authored" + "-by", "generated " + "with cl" + "aude", "anthro" + "pic", "cl" + "aude" + ".ai")
"""Spelled in pieces so that this file does not match itself."""


def test_no_ai_attribution_anywhere():
    paths = PACKAGE_FILES + TEST_FILES + [os.path.join(ROOT, name) for name in ("README.md", "plugin.json",
                                                                             "pyproject.toml")]
    paths += [os.path.join(ROOT, ".github", "PROVENANCE.md"),
              os.path.join(ROOT, "tests", "fake_binaryninja", "PROVENANCE.md"),
              os.path.join(ROOT, "tests", "golden", "PROVENANCE.md"), os.path.join(ROOT, "tests", "golden", "golden.c")]
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            lowered = handle.read().lower()
        for phrase in ATTRIBUTION_PHRASES:
            assert phrase not in lowered, f"{_rel(path)} mentions {phrase!r}"


def test_no_author_byline_in_the_readme():
    """The author's name belongs in LICENSE and the plugin.json author field only, never in README prose."""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    assert "Kazuma Matsumoto" not in readme and "Matsumoto" not in readme
    assert "MIT, see [LICENSE](LICENSE)." in readme


def test_the_readme_credits_the_prior_art():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    prior_art = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    for project in ("github.com/riptl/binaryninja-ebpf", "github.com/otter-sec/bn-ebpf-solana",
                    "github.com/NationalSecurityAgency/ghidra", "github.com/cylance/eBPF_processor",
                    "github.com/libbpf/bpftool", "github.com/libbpf/libbpf"):
        assert project in prior_art, project
    for credit in ("riptl", "OtterSec", "National Security Agency", "Cylance", "BlackBerry", "llvm-objdump",
                   "Apache-2.0", "MIT license", "GPL-2.0-only OR BSD-2-Clause", "LGPL-2.1-only OR BSD-2-Clause",
                   "archived", "thanks"):
        assert credit in prior_art, credit
    assert "No code from these projects is used" in prior_art
    assert "Documentation/bpf/standardization/instruction-set.rst" in prior_art and "RFC 9669" in prior_art
    assert "include/uapi/linux/bpf.h" in prior_art
    assert "not affiliated with or endorsed by" in prior_art


THIRD_PARTY_NOTICES = {
    ".github/PROVENANCE.md": "Copyright (c) <year> <copyright holders>",
    "tests/fake_binaryninja/PROVENANCE.md": "Copyright (c) 2015-2026 Vector 35 Inc",
}


@pytest.mark.parametrize("path, copyright_line", sorted(THIRD_PARTY_NOTICES.items()))
def test_third_party_notices_are_kept_and_named_in_the_readme(path, copyright_line):
    with open(os.path.join(ROOT, *path.split("/")), encoding="utf-8") as handle:
        notice = handle.read()
    assert copyright_line in notice and "Permission is hereby granted, free of charge" in notice
    assert "not affiliated with or endorsed by Vector 35" in notice
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        license_section = handle.read().split("\n## License\n", 1)[1]
    assert f"`{path}`" in license_section and license_section.rstrip("\n").endswith("MIT, see [LICENSE](LICENSE).")
    assert "`tests/golden/PROVENANCE.md`" in license_section


def test_the_fake_api_is_the_one_under_test():
    import binaryninja

    assert getattr(binaryninja, "FAKE", False)
    assert os.path.abspath(binaryninja.__file__).startswith(os.path.join(ROOT, "tests", "fake_binaryninja"))


# no ungated wall-clock assertion

PERF_VARIABLE = "ARCH_LINUX_EBPF_PERF"
_CLOCKS = {"perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns", "process_time", "process_time_ns",
           "time", "time_ns", "thread_time", "thread_time_ns"}
_BUDGET_WORDS = ("BUDGET", "SECONDS")


def _is_clock_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr in _CLOCKS and isinstance(func.value, ast.Name) and func.value.id == "time"
    return isinstance(func, ast.Name) and func.id in _CLOCKS - {"time"}


def _ungated_clock_comparisons(source: str) -> list:
    """Lines of every comparison that involves a clock reading (directly, or through a name assigned from one, to a
    fixpoint) or an upper-case ``*BUDGET*``/``*SECONDS*`` constant and is not inside ``if os.environ.get(PERF_VARIABLE)``."""
    tree = ast.parse(source)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    tainted: set = set()
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None:
                dirty = any(_is_clock_call(n) or isinstance(n, ast.Name) and n.id in tainted
                            for n in ast.walk(node.value))
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for name in ast.walk(target):
                        if dirty and isinstance(name, ast.Name) and name.id not in tainted:
                            tainted.add(name.id)
                            changed = True

    def timed(node: ast.AST) -> bool:
        for part in ast.walk(node):
            if _is_clock_call(part):
                return True
            if isinstance(part, ast.Name) and (part.id in tainted or part.id.isupper()
                                               and any(word in part.id for word in _BUDGET_WORDS)):
                return True
        return False

    def gated(node: ast.AST) -> bool:
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.If, ast.IfExp)) and PERF_VARIABLE in ast.unparse(node.test):
                return True
        return False

    return sorted(node.lineno for node in ast.walk(tree)
                  if isinstance(node, ast.Compare) and timed(node) and not gated(node))


@pytest.mark.parametrize("path", TEST_FILES, ids=_rel)
def test_no_ungated_wall_clock_assertion(path):
    """Shared CI runners are several times slower than a dev box: every comparison of an elapsed time (or a time
    budget) in the default suite is gated behind the PERF variable, so only functional assertions run by default."""
    with open(path, encoding="utf-8") as handle:
        assert _ungated_clock_comparisons(handle.read()) == [], _rel(path)


def test_the_wall_clock_check_catches_every_form():
    bad = ("import time\nstart = time.perf_counter()\nwork()\nelapsed = time.perf_counter() - start\n"
           "assert elapsed < 5\nassert time.monotonic() - start < 1\nCASE_BUDGET = 3\nassert took < CASE_BUDGET\n"
           "spent = elapsed * 2\nassert spent <= 9\nassert used <= budget\nassert t < MAX_SECONDS\n")
    assert _ungated_clock_comparisons(bad) == [5, 6, 8, 10, 12]
    good = ("import os, time\nstart = time.perf_counter()\nelapsed = time.perf_counter() - start\n"
            f"if os.environ.get({PERF_VARIABLE!r}):\n    assert elapsed < 5\nassert count == 3\n")
    assert _ungated_clock_comparisons(good) == []


# no clock-bounded liveness assertion

#: Blocking calls whose timeout argument makes an assertion on their result depend on the clock.
_TIMED_WAITS = {"wait", "join", "acquire", "wait_for"}


def _timed_liveness_asserts(source: str) -> list:
    """Lines of every ``assert`` whose test calls ``<x>.wait/join/acquire/wait_for`` with a numeric (or ``timeout=``)
    deadline and is not inside ``if os.environ.get(PERF_VARIABLE)``: on a loaded runner the deadline passes
    although the code is correct, so the default suite waits without a deadline (or does not assert the wait)."""
    tree = ast.parse(source)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def deadline(call: ast.Call) -> bool:
        if any(keyword.arg == "timeout" for keyword in call.keywords):
            return True
        return any(isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float))
                   and not isinstance(arg.value, bool) or isinstance(arg, ast.Name) and arg.id.isupper()
                   and any(word in arg.id for word in ("SECONDS", "TIMEOUT", "BUDGET", "DEADLINE"))
                   for arg in call.args)

    def gated(node: ast.AST) -> bool:
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.If, ast.IfExp)) and PERF_VARIABLE in ast.unparse(node.test):
                return True
        return False

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and not gated(node):
            if any(isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute)
                   and part.func.attr in _TIMED_WAITS and deadline(part) for part in ast.walk(node.test)):
                found.append(node.lineno)
    return sorted(found)


@pytest.mark.parametrize("path", TEST_FILES, ids=_rel)
def test_no_clock_bounded_liveness_assertion(path):
    """A thread start or a lock asserted within a fixed number of seconds is a wall-clock assertion too: the
    default suite never asserts the result of a wait with a deadline."""
    with open(path, encoding="utf-8") as handle:
        assert _timed_liveness_asserts(handle.read()) == [], _rel(path)


def test_the_liveness_check_catches_every_form():
    bad = ("assert started.wait(10)\nassert lock.acquire(timeout=1)\nassert not t.join(2.5)\n"
           "assert cond.wait_for(ready, WAIT_SECONDS)\nassert ', '.join(names) == 'a'\nstarted.wait()\n"
           "assert done.wait()\nassert os.path.join(ROOT, 'x')\n")
    assert _timed_liveness_asserts(bad) == [1, 2, 3, 4]
    good = (f"import os\nif os.environ.get({PERF_VARIABLE!r}):\n    assert started.wait(10)\nstarted.wait(5)\n")
    assert _timed_liveness_asserts(good) == []
