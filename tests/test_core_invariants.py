"""Invariants that hold over the whole core: one cancellation check, polled passes, bounded "at least N" caps."""

from __future__ import annotations

import ast
import dataclasses
import pathlib

import pytest

from arch_linux_ebpf.core import elf_records, errors, objfile, provenance, relocs, report
from arch_linux_ebpf.core.errors import AnalysisCancelled
from golden_objects import object_bytes

CORE = pathlib.Path(errors.__file__).parent


def _trees():
    for path in sorted(CORE.glob("*.py")):
        yield path.name, ast.parse(path.read_text(encoding="utf-8"))


def test_the_cancellation_callback_is_called_only_by_the_one_poll():
    """Every pass polls through ``errors.poll`` (period ``errors.POLL_EVERY``): no other core code calls a
    ``cancelled`` callback itself, and every module period is the core-wide one."""
    calls = [(name, node.lineno) for name, tree in _trees() for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "cancelled"]
    assert calls == [("errors.py", calls[0][1])] if calls else False, calls
    assert elf_records.POLL_EVERY == objfile.POLL_EVERY == relocs.POLL_EVERY == errors.POLL_EVERY


def test_no_cancellation_parameter_is_dead():
    """A function that takes ``cancelled`` polls it or passes it on."""
    dead = []
    for name, tree in _trees():
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                params = [a.arg for a in node.args.args + node.args.kwonlyargs]
                if "cancelled" in params:
                    used = [n for n in ast.walk(node) if isinstance(n, ast.Name) and n.id == "cancelled"
                            and isinstance(n.ctx, ast.Load)]
                    if not used:
                        dead.append((name, node.name))
    assert not dead, dead


#: Every core pass whose work grows with the input (relocations, symbols, sites, record entries, code bytes).
_DATA = object_bytes("el_v4")
_ELF = elf_records.parse_elf(_DATA)
_SITES = relocs.join(_DATA, _ELF)[0]
_ADDRESS = {s.index: 0x1000 * (s.index + 1) for s in _ELF.sections}.get
_INFO = objfile.analyze(_DATA, _ELF)
_PATCHES = relocs.plan_patches(_DATA, _ELF, _SITES, _ADDRESS, {})[0]
_RECORD = relocs.merge_patch_record(None, [(relocs.patch_file_offset(_ELF, p), p.original, p.patched)
                                           for p in _PATCHES])[0]
_PASSES = {
    "parse_elf": lambda stop: elf_records.parse_elf(_DATA, stop),
    "analyze": lambda stop: objfile.analyze(_DATA, _ELF, stop),
    "scan_code": lambda stop: objfile.scan_code(b"\x95" + b"\0" * 7, False, cancelled=stop),
    "join": lambda stop: relocs.join(_DATA, _ELF, stop),
    "read_only_ranges": lambda stop: relocs.read_only_ranges(_SITES, _ELF, stop),
    "plan_patches": lambda stop: relocs.plan_patches(_DATA, _ELF, _SITES, _ADDRESS, {}, stop),
    "call_targets": lambda stop: relocs.call_targets(_SITES, _ADDRESS, stop),
    "load_targets": lambda stop: relocs.load_targets(_SITES, _ADDRESS, stop),
    "merge_patch_record": lambda stop: relocs.merge_patch_record(_RECORD, [(0, b"a", b"b")], stop),
    "restore_original": lambda stop: relocs.restore_original(_DATA, _RECORD, stop),
    "read_patch_record": lambda stop: relocs.read_patch_record(_RECORD, stop),
    # A fresh ElfFile each time: the symbol index is memoized per ElfFile (see test_the_symbol_index_is_memoized).
    "symbols_by_section": lambda stop: elf_records.symbols_by_section(elf_records.parse_elf(_DATA), stop),
    "names_at": lambda stop: elf_records.names_at(elf_records.symbols_by_section(elf_records.parse_elf(_DATA)), stop),
    "polled": lambda stop: list(errors.polled(range(3), stop, "iterating")),
    "extern_slots": lambda stop: relocs.extern_slots(_SITES, (), stop),
    "next_distinct": lambda stop: elf_records.next_distinct([1, 2, 2, 5], 9, stop),
    "markdown_report": lambda stop: report.markdown_report("t", "s", _INFO, _SITES, (), report.ApplySummary(),
                                                           cancelled=stop),
    "plaintext_report": lambda stop: report.plaintext_report("t", "s", _INFO, _SITES, (), report.ApplySummary(),
                                                             cancelled=stop),
    "uncertain_ranges": lambda stop: provenance.uncertain_ranges(
        dataclasses.replace(_ELF, incomplete=(_ELF.section_named(".text").index,)), _ADDRESS, stop),
    # A fresh ObjectInfo each time: the merged code statistics are memoized per object.
    "json_report": lambda stop: report.json_report("s", objfile.analyze(_DATA, _ELF), _SITES, (),
                                                   report.ApplySummary(), cancelled=stop),
    "merge_stats": lambda stop: objfile.merge_stats([objfile.CodeStats()] * 3, stop),
}


@pytest.mark.parametrize("name", sorted(_PASSES))
def test_every_input_sized_pass_polls_and_stops(name):
    assert _SITES and _PATCHES
    _PASSES[name](lambda: False)
    polls = []
    with pytest.raises(AnalysisCancelled, match="cancelled while"):
        _PASSES[name](lambda: polls.append(1) or True)
    assert polls == [1]


def test_every_cancellable_core_function_is_listed():
    """A new public pass that takes ``cancelled`` must be added to ``_PASSES`` (and so be shown to poll)."""
    public = {node.name for _n, tree in _trees() for node in tree.body
              if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
              and "cancelled" in [a.arg for a in node.args.args + node.args.kwonlyargs]}
    assert public - {"iter_patches", "poll"} == set(_PASSES), public ^ set(_PASSES)


def test_polling_is_periodic():
    counts = []
    for count in range(3 * errors.POLL_EVERY + 1):
        errors.poll(lambda: counts.append(count) or False, count, "x")
    assert counts == [0, errors.POLL_EVERY, 2 * errors.POLL_EVERY, 3 * errors.POLL_EVERY]
    errors.poll(None, 0, "x")


def _texts(tree):
    """The literal text of every string and f-string of ``tree`` (adjacent literals are one node), docstrings and
    the pieces inside an f-string left out."""
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            skip.update(id(v) for v in node.values)
        elif isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body \
                and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            skip.add(id(node.body[0].value))
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.JoinedStr):
            yield node.lineno, "".join(v.value for v in node.values if isinstance(v, ast.Constant))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value


#: Cap texts whose count is exact (nothing was left uncounted), so they need no "at least".
_EXACT_COUNTS = ("symbol tables; only the first", "more warnings are not listed",
                 "only the first relocation of each instruction")


def test_capped_warnings_say_at_least():
    """Invariant: every warning text in the core that says a cap cut the work ("only the first ...", "were not
    read", "were not decoded") also says "at least", because the true count is not known once a cap stops the
    count; only the texts in ``_EXACT_COUNTS`` carry an exact count."""
    capped, offenders = [], []
    for name, tree in _trees():
        for line, text in _texts(tree):
            if any(word in text for word in ("only the first", "were not read", "were not decoded")):
                capped.append((name, line))
                if "at least" not in text and not any(exact in text for exact in _EXACT_COUNTS):
                    offenders.append((name, line, text[:100]))
    assert not offenders, offenders
    assert len(capped) >= 4  # the check really sees the cap warnings


def test_the_at_least_check_catches_a_bare_cap():
    tree = ast.parse('w.append(f"the file holds {n} relocations; only the first "\n         f"{cap} are read")\n')
    assert [text for _l, text in _texts(tree) if "only the first" in text and "at least" not in text]


def test_the_record_cap_says_at_least(monkeypatch):
    monkeypatch.setattr(relocs, "MAX_RECORDED_PATCHES", 2)
    record = {"version": 1, "patches": [[0, "00", "01"], [1, "01", "02"], [2, "02", "03"]]}
    problems = relocs.restore_original(b"\x01\x02\x03", record)[1]
    assert any("at least 3" in p and "only the first 2 are used" in p for p in problems), problems


# fact provenance


@pytest.mark.parametrize("name", ["el_v1", "el_v2", "el_v3", "el_v4", "eb_v2", "eb_v4"])
def test_every_read_only_data_reference_is_marked_as_a_compiled_default(name):
    """Provenance: a value loaded through a relocated ``LD_IMM64`` from a non-writable data section can be set by
    the loader before load, so its site carries the "compiled default" note and its range is one the view marks
    volatile; a writable target carries no such note (its address, not its bytes, is the fact)."""
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    sites = relocs.join(data, elf)[0]
    ranges = relocs.read_only_ranges(sites, elf)
    kinds = [site.note == relocs.READ_ONLY_DATA_NOTE for site in sites if site.kind == "data"]
    assert True in kinds and False in kinds  # both provenances are exercised
    for site in sites:
        if site.kind != "data":
            assert site.note != relocs.READ_ONLY_DATA_NOTE
            continue
        writable = bool(elf.section(site.target_section).flags & elf_records.SHF_WRITE)
        assert (site.note == relocs.READ_ONLY_DATA_NOTE) == (not writable), site
        if not writable:
            assert any(s == site.target_section and o <= site.target_offset < o + n for s, o, n in ranges), site
    assert all(any(site.note == relocs.READ_ONLY_DATA_NOTE and site.target_section == s for site in sites)
               for s, _o, _n in ranges)


def test_a_scalar_is_never_shown_as_a_string():
    """Provenance of the shape: a 1/2/4/8-byte read-only range is a string only when its printable characters
    fill it up to one final NUL; every other value (NUL padded or not) stays an integer."""
    import random

    printable = set(range(0x20, 0x7F)) | {0x09, 0x0A, 0x0D}
    rng = random.Random(20261229)
    values = [12345, 20000, 30000, 0x4241, 0x7E20, 0x6968] + [rng.getrandbits(64) for _i in range(4000)]
    values += [int.from_bytes(bytes(rng.choice(sorted(printable)) for _i in range(k)) + b"\0", "little")
               for k in (1, 3, 7) for _j in range(50)]
    for value in values:
        for size in relocs.SCALAR_SIZES:
            raw = (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
            exact = raw[-1] == 0 and len(raw) - 1 >= relocs.MIN_STRING_CHARS and all(b in printable for b in raw[:-1])
            assert (relocs.read_only_shape(raw, size) == "string") == exact, (value, size, raw)
    assert relocs.read_only_shape(b"ab", 4) == "int"  # a short read is never a string
