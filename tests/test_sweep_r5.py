"""Invariants of the defect classes of the fifth full-sweep re-inspection, asserted globally (fake API).

* Fact provenance: every relocation target that is lifted, patched or referenced (map, data, function address,
  call) lies inside a real section of the object; one outside its section, or in a reserved section index, is an
  unresolved ``other`` site with a note (one rule, ``relocs._target``, which a source check pins); a read-only
  reference that no symbol covers is volatile up to the next symbol or the section's end.
* No overwrite on a read failure: a stored record of applied patches that cannot be read (another version, a
  corrupt shape, a failed query, more entries than a record holds) is never replaced, and no patch is applied
  without a record; malformed entries of a readable record are kept.
* Bounded: every exception text in a log line, note or message goes through ``report.describe`` (a source check
  pins it); a raw dump larger than the input cap is still a raw dump; nested read-only ranges cost no view call.
"""

from __future__ import annotations

import ast
import pathlib
import random

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf.core import elf_records, isa, provenance, relocs, report
from arch_linux_ebpf.core.errors import BoundedNotes, ParseError
from asm import call_local, exit_insn, insn, ld_imm64
from elfgen import ElfBuilder
from views import object_view, section_start


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(adapter, "_STATE", adapter.Registration())
    monkeypatch.setattr(adapter, "_CALL_TARGETS", type(adapter._CALL_TARGETS)())
    monkeypatch.setattr(adapter, "_ABORTED", type(adapter._ABORTED)())
    monkeypatch.setattr(adapter, "_FAILED", type(adapter._FAILED)())


@pytest.fixture
def archs():
    state = adapter.register_architectures()
    return state.architectures[adapter.ARCH_LE], state.architectures[adapter.ARCH_BE]


def _view_of(archs, data: bytes):
    arch = archs[0]
    return object_view(data, arch=arch, platform=adapter.registration().platforms[arch.name])


_PACKAGE = pathlib.Path(adapter.__file__).parent

# fact provenance: in-section targets


def _data_past_its_section() -> bytes:
    """The inspector's repro: ``r1 = .data+0x100 ll; r0 = *(u64 *)(r1 + 0); exit`` with an 8-byte writable .data
    followed by a 16-byte .rodata (the address would land in .rodata)."""
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0x100) + insn(0x79, 0, 1) + exit_insn())
    builder.section(".data", bytes(8), flags=3)
    builder.section(".rodata", bytes(range(16)), flags=2)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, builder.symbol(".data", ".data", 0, 0, type=3))
    return builder.build().data


def test_data_past_its_section_is_not_a_fact(archs):
    data = _data_past_its_section()
    elf = elf_records.parse_elf(data)
    sites, _others, warnings = relocs.join(data, elf)
    assert [(s.kind, s.target_section, s.target_offset, s.note) for s in sites] == [
        ("other", None, None, relocs.OUTSIDE_TARGET_NOTE)]
    assert any(w.startswith("1 relocations point outside their target section") for w in warnings)
    assert relocs.load_targets(sites, lambda index: 0x1000 * index) == {}
    assert relocs.read_only_ranges(sites, elf) == ()
    assert relocs.plan_patches(data, elf, sites, lambda index: 0x1000 * index, {})[0] == ()
    view = _view_of(archs, data)
    targets = adapter.relocated_call_targets(view)
    code = section_start(view, "xdp")
    assert code not in targets.loads and not targets.read_only and not targets.unknown
    found = provenance.resolve(isa.decode(ld_imm64(1, 0x100), code, False), targets, targets.loads, False,
                               targets.uncertain)
    assert found.provenance == "unresolved"
    annotation = adapter.annotate(view, adapter.AnnotateOptions())
    assert annotation.summary.patches_applied == 0 and annotation.summary.data_refs == 0
    assert relocs.OUTSIDE_TARGET_NOTE in view.get_comment_at(code)
    assert not view.data_vars  # .rodata is not marked as if the load reached it


def test_function_addresses_and_maps_past_their_section_are_not_facts():
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + ld_imm64(2, 0) + exit_insn())
    builder.section(".text", exit_insn())
    builder.section(".maps", bytes(32), flags=3)
    function = builder.symbol("f", ".text", 0, 8)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, function, 0x200)
    builder.rel("xdp", 16, relocs.R_BPF_64_64, builder.symbol("m", ".maps", 0x400, 32, type=1))
    data = builder.build().data
    sites, _o, warnings = relocs.join(data, elf_records.parse_elf(data))
    assert [(s.kind, s.target_offset, s.note) for s in sites] == [("other", None, relocs.OUTSIDE_TARGET_NOTE)] * 2
    assert any(w.startswith("2 relocations point outside") for w in warnings)


_FACT_KINDS = ("map", "data", "func_addr", "call")


def _random_object(rng: random.Random) -> bytes:
    """An object with one relocation of every kind, each target in or out of its section at random."""
    sizes = {name: rng.choice((8, 16, 24, 64)) for name in (".text", ".maps", ".data", ".rodata")}
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) * 3 + call_local(rng.randrange(-4, 8)) + ld_imm64(2, 0) + exit_insn())
    builder.section(".text", exit_insn() * (sizes[".text"] // 8))
    builder.section(".maps", bytes(sizes[".maps"]), flags=3)
    builder.section(".data", bytes(sizes[".data"]), flags=3)
    builder.section(".rodata", bytes(sizes[".rodata"]), flags=2)

    def offset(name: str) -> int:
        return rng.choice((0, 8, sizes[name] - 8, sizes[name], sizes[name] + 8, 0x1000, -8 % (1 << 32)))

    builder.rel("xdp", 0, relocs.R_BPF_64_64, builder.symbol("m", ".maps", offset(".maps") % (1 << 32), 8, type=1))
    builder.rel("xdp", 16, relocs.R_BPF_64_64, builder.symbol(".data", ".data", 0, 0, type=3), offset(".data"))
    builder.rel("xdp", 32, relocs.R_BPF_64_64, builder.symbol(".rodata", ".rodata", 0, 0, type=3),
                offset(".rodata"))
    builder.rel("xdp", 48, relocs.R_BPF_64_32, builder.symbol("sub", ".text", rng.choice((0, 8, 0x100)), 8))
    builder.rel("xdp", 56, relocs.R_BPF_64_64, builder.symbol("fn", ".text", 0, 8), offset(".text"))
    return builder.build().data


def test_every_rendered_target_lies_inside_a_real_section():
    """Property (fact provenance): over random objects, a site is rendered as a fact (kind map, data, function
    address or call, with a target) exactly when its target lies inside a real section of the object; every other
    site is ``other`` with no target and, when its target is outside, one of ``OUTSIDE_NOTES``.  Nothing derived
    from the sites (load values, call targets, patches, read-only ranges) names an address outside a section."""
    rng = random.Random(20261229)
    seen = {"inside": 0, "outside": 0}
    for _round in range(300):
        data = _random_object(rng)
        elf = elf_records.parse_elf(data)
        sites, _o, _w = relocs.join(data, elf)
        for site in sites:
            if site.kind in _FACT_KINDS:
                section = elf.section(site.target_section)
                assert section is not None and 0 <= site.target_offset < section.size, site
                assert site.note in ("", relocs.READ_ONLY_DATA_NOTE), site
                seen["inside"] += 1
            else:
                assert site.target_section is None and site.target_offset is None, site
                seen["outside"] += site.note in relocs.OUTSIDE_NOTES
        address = {s.index: 0x10000 * (s.index + 1) for s in elf.sections}.get
        spans = [(address(s.index), address(s.index) + s.size) for s in elf.sections if s.index]
        inside = lambda value: any(start <= value < end for start, end in spans)  # noqa: E731
        assert all(value is None or inside(value) for value in relocs.load_targets(sites, address).values())
        assert all(value == isa.UNRESOLVED_CALL or inside(value)
                   for value in relocs.call_targets(sites, address).values())
        for patch in relocs.plan_patches(data, elf, sites, address, {})[0]:
            assert patch.site.kind in _FACT_KINDS and patch.site.target_offset is not None
        for index, offset, size in relocs.read_only_ranges(sites, elf):
            assert 0 <= offset and 0 < size and offset + size <= elf.section(index).size
    assert seen["inside"] > 100 and seen["outside"] > 100  # both branches were exercised


def _calls_named(tree, name: str):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", None) == name]


def test_every_relocation_target_goes_through_the_one_rule():
    """Source invariant: in the core, a site gets a target only in ``relocs._target`` (the in-section rule), and no
    reader resolves a symbol's section with ``elf.section(symbol.shndx)`` (``elf_records.symbol_section`` is the
    one rule that excludes reserved indexes)."""
    source = (_PACKAGE / "core" / "relocs.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    owners = {}
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        for call in _calls_named(function, "RelocSite"):
            if any(k.arg == "target_offset" for k in call.keywords):
                owners.setdefault(function.name, 0)
                owners[function.name] += 1
    assert owners == {"_target": 1}, owners
    for path in sorted((_PACKAGE / "core").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "section" and node.args \
                    and isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "shndx":
                pytest.fail(f"{path.name}:{node.lineno} resolves a symbol section without symbol_section")


def _section(index: int, name: str, flags: int, offset: int = 0, size: int = 16) -> elf_records.Section:
    return elf_records.Section(index, name, elf_records.SHT_PROGBITS, flags, 0, offset, size, 0, 0, 0)


def test_a_reserved_section_index_is_never_a_real_section():
    """A file declaring at least 0xFFF3 sections: an absolute (``SHN_ABS``) or common (``SHN_COMMON``) symbol is not
    resolved against real section 0xFFF1 or 0xFFF2; an index read from the extended table (``SHN_XINDEX``) is."""
    code = ld_imm64(1, 0) * 3 + exit_insn()
    sections = [_section(0, "", 0, size=0), _section(1, "xdp", 6, offset=0, size=len(code))]
    sections += [_section(i, f"s{i}", 2) for i in range(2, 0xFFF3)]
    symbols = (elf_records.Symbol(0, "", 0, 0, 0, 0, 0),
               elf_records.Symbol(1, "abs", 0, 4, 1, 1, elf_records.SHN_ABS),
               elf_records.Symbol(2, "common", 0, 4, 1, 1, elf_records.SHN_COMMON),
               elf_records.Symbol(3, "far", 0, 4, 1, 1, elf_records.SHN_ABS, extended=True))
    relocations = tuple(elf_records.Relocation(1, 16 * n, relocs.R_BPF_64_64, n + 1) for n in range(3))
    elf = elf_records.ElfFile(64, False, 1, elf_records.EM_BPF, tuple(sections), symbols, relocations, ())
    sites, _o, _w = relocs.join(code, elf)
    assert [s.kind for s in sites] == ["other", "other", "data"]
    assert all("reserved" in s.note for s in sites[:2]) and sites[2].target_section == elf_records.SHN_ABS
    assert elf_records.symbol_section_index(symbols[1]) is None and elf_records.symbol_section(elf, symbols[1]) is None
    assert elf_records.symbol_section(elf, symbols[3]).index == elf_records.SHN_ABS
    assert elf_records.symbol_section_index(symbols[0]) is None
    grouped = elf_records.symbols_by_section(elf)
    assert set(grouped) == {elf_records.SHN_ABS} and [s.name for s in grouped[elf_records.SHN_ABS]] == ["far"]


# read-only ranges no symbol covers


def _uncovered(symbol_at=None, targets=(0,), size: int = 64) -> bytes:
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) * len(targets) + exit_insn())
    builder.section(".rodata", bytes(size), flags=2)
    section_symbol = builder.symbol(".rodata", ".rodata", 0, 0, type=3)
    if symbol_at is not None:
        builder.symbol("next", ".rodata", symbol_at, 8, type=1)
    for number, target in enumerate(targets):
        builder.rel("xdp", 16 * number, relocs.R_BPF_64_64, section_symbol, target)
    return builder.build().data


def test_an_uncovered_read_only_target_is_volatile_up_to_the_next_symbol_or_the_end(archs):
    """``r1 = .rodata+0 ll; r0 = *(u32 *)(r1 + 16)`` in a stripped object: bytes 16..20 are volatile too."""
    data = _uncovered()
    elf = elf_records.parse_elf(data)
    index = elf.section_named(".rodata").index
    sites = relocs.join(data, elf)[0]
    assert relocs.read_only_ranges(sites, elf) == ((index, 0, 64),)
    bounded = _uncovered(symbol_at=40)
    elf = elf_records.parse_elf(bounded)
    assert relocs.read_only_ranges(relocs.join(bounded, elf)[0], elf) == ((index, 0, 40),)
    view = _view_of(archs, data)
    adapter.mark_read_only_data_of_view(view)
    start = section_start(view, ".rodata")
    marked = view.get_data_var_at(start)
    assert marked is not None and marked.type.width == 64 and adapter._is_volatile(marked.type)


def test_nested_read_only_ranges_cost_no_view_call(archs):
    """Ranges that nest (each uncovered target runs to the section's end) are marked once: the pass reads at most
    ``MAX_SHAPE_BYTES`` for the first and makes no view call for the ones inside it (linear work)."""
    count = 64
    data = _uncovered(targets=tuple(range(0, 8 * count, 8)), size=8 * count + 8192)
    view = _view_of(archs, data)
    elf = elf_records.parse_elf(data)
    ranges = adapter._mapped_ranges(relocs.read_only_ranges(relocs.join(data, elf)[0], elf), adapter.SectionMap(
        view, elf))[0]
    assert len(ranges) == count
    calls = {"read": [], "get_data_var_at": 0}
    real_read, real_get = view.read, view.get_data_var_at
    view.read = lambda address, length: calls["read"].append(length) or real_read(address, length)

    def get(address):
        calls["get_data_var_at"] += 1
        return real_get(address)

    view.get_data_var_at = get
    summary = report.ApplySummary(report_only=False)
    adapter._mark_read_only_data(view, ranges, summary, None, adapter._Changes(summary, "t"), user=True)
    assert summary.read_only_marked == 1 and calls["get_data_var_at"] == 1
    assert calls["read"] == [adapter.MAX_SHAPE_BYTES]
    assert str(view.data_vars[ranges[0][0]]).startswith("volatile uint8_t")


def test_a_following_variable_is_never_displaced(archs):
    """An uncovered range is cut at a data variable that starts inside it (a user's, say): the guessed range never
    covers or displaces it, and the user's type stays."""
    view = _view_of(archs, _uncovered())
    start = section_start(view, ".rodata")
    mine = bn.Type.int(4, False)
    view.define_user_data_var(start + 24, mine)
    adapter.annotate(view, adapter.AnnotateOptions())
    assert view.get_data_var_at(start).type.width == 24 and view.data_vars[start + 24] is mine


def test_a_failing_next_variable_lookup_skips_only_that_global(archs):
    """Fault injection on ``get_next_data_var_after``: the global whose lookup raised is a listed failure and is not
    marked; every other read-only global is still marked (the lookup raises on every call, then on the first)."""
    for every, expected in ((True, 0), (False, 1)):
        view = _view_of(archs, _uncovered(symbol_at=40, targets=(0, 40)))
        real = view.get_next_data_var_after
        calls = []

        def broken(address, every=every, real=real, calls=calls):
            calls.append(address)
            if every or len(calls) == 1:
                raise RuntimeError("next broke")
            return real(address)

        view.get_next_data_var_after = broken
        summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
        assert summary.read_only_marked == expected and len(calls) == 2
        assert sum("next broke" in why for _w, why in summary.failed) == 2 - expected and view.undo_groups == 1


# the record of applied patches


def _golden_view(archs):
    from golden_objects import object_bytes
    return _view_of(archs, object_bytes("el_v4"))


@pytest.mark.parametrize("stored", [
    {"version": 2, "patches": [[64, "aa", "bb"]], "extra": {"from": "a newer plugin"}},
    {"version": 1, "patches": 5},
    "not a mapping",
])
def test_an_unreadable_record_is_never_replaced(archs, stored):
    """A record this version cannot read is kept exactly as it is and no patch is applied (each is listed as
    skipped), with a warning in the log and a note in the report; the other changes of the pass are made."""
    view = _golden_view(archs)
    reference = adapter.annotate(_golden_view(archs), adapter.AnnotateOptions()).summary
    view.store_metadata(adapter.PATCH_RECORD_KEY, stored)
    before = bytes(view._data)
    bn.LOG.clear()
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert view.query_metadata(adapter.PATCH_RECORD_KEY) == stored
    assert summary.patches_applied == 0 and bytes(view._data) == before
    assert sum("stored record of applied relocation patches is not readable" in why
               for _w, why in summary.skipped) == reference.patches_applied > 0
    assert any(note.startswith(relocs.RECORD_KEPT_NOTE) for note in summary.notes)
    assert any(level == "warn" and relocs.RECORD_KEPT_NOTE in text for level, text, _l in bn.LOG)
    assert summary.functions_created == reference.functions_created and summary.comments == reference.comments


def test_a_record_that_cannot_be_fetched_is_never_replaced(archs):
    view = _golden_view(archs)
    stores = []
    real_store = view.store_metadata

    def store(key, value, *args, **kwargs):
        stores.append(key)
        return real_store(key, value, *args, **kwargs)

    def broken(key):
        raise RuntimeError("closing " + "x" * 5_000_000)

    view.store_metadata, view.query_metadata = store, broken
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert adapter.PATCH_RECORD_KEY not in stores and summary.patches_applied == 0
    assert any(note.startswith(relocs.RECORD_KEPT_NOTE) for note in summary.notes)
    assert all(len(note) < 2000 for note in summary.notes)  # the exception's text is bounded
    notes = BoundedNotes()
    assert adapter._patch_record(view, notes) is relocs.UNREADABLE_RECORD
    assert "could not be read (closing" in notes.items[0] and len(notes.items[0]) < 500


def test_malformed_entries_of_a_readable_record_are_kept(archs):
    view = _golden_view(archs)
    adapter.annotate(view, adapter.AnnotateOptions())
    record = view.query_metadata(adapter.PATCH_RECORD_KEY)
    bad = ["x", "zz", ""]
    record = {"version": 1, "patches": list(record["patches"]) + [bad]}
    view.store_metadata(adapter.PATCH_RECORD_KEY, record)
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    again = view.query_metadata(adapter.PATCH_RECORD_KEY)
    assert again["patches"] == record["patches"]  # nothing dropped: the malformed entry is still there
    assert any("kept unchanged in the record" in note for note in summary.notes)


def test_the_record_merge_never_replaces_an_unwritable_record(monkeypatch):
    for unreadable in ({"version": 7}, relocs.UNREADABLE_RECORD, [1, 2]):
        parsed = relocs.read_patch_record(unreadable)
        assert not parsed.writable and parsed.entries == ()
        with pytest.raises(ParseError, match="kept as it is"):
            relocs.merge_patch_record(unreadable, [(0, b"a", b"b")])
    monkeypatch.setattr(relocs, "MAX_RECORDED_PATCHES", 2)
    oversized = {"version": 1, "patches": [[n, "00", "01"] for n in range(3)]}
    parsed = relocs.read_patch_record(oversized)
    assert not parsed.writable and len(parsed.entries) == 2 and "at least 3" in parsed.notes[-1]
    with pytest.raises(ParseError):
        relocs.merge_patch_record(oversized, [(9, b"a", b"b")])
    kept = {"version": 1, "patches": [[0, "00", "01"], "junk"]}
    record, dropped = relocs.merge_patch_record(kept, [(1, b"a", b"b"), (2, b"c", b"d")])
    assert record["patches"] == [[0, "00", "01"], "junk"] and dropped == 2  # the kept entry uses a slot
    assert relocs.read_patch_record(None) == relocs.PatchRecord()


# raw dumps over the input cap


class _HugeRaw:
    """A raw instruction dump larger than ``MAX_INPUT`` (only its first bytes exist)."""

    def __init__(self, head: bytes, fail: bool = False) -> None:
        self.parent_view = None
        self.length = elf_records.MAX_INPUT + 1
        self.start = 0
        self.file = None
        self._head, self._fail = head, fail

    def read(self, address, length):
        if self._fail:
            raise RuntimeError("gone")
        return self._head[address:address + length]


def test_a_raw_dump_over_the_cap_keeps_pc_relative_calls():
    bn.LOG.clear()
    targets = adapter._compute_call_targets(_HugeRaw(call_local(3) + exit_insn()))
    assert not targets.unknown and dict(targets) == {}
    assert not any("could not be read" in text for _l, text, _g in bn.LOG)
    insn_ = isa.decode(call_local(3), 0x40, False)
    # ENCODED: the lifter uses the instruction's own PC-relative target (0x40 + 8 * (3 + 1))
    assert provenance.resolve(insn_, targets, targets.loads, False, targets.uncertain) == provenance.ENCODED
    assert insn_.target == 0x40 + 32


@pytest.mark.parametrize("head, fail", [(b"\x7fELF" + bytes(60), False), (bytes(8), True)])
def test_an_object_or_an_unreadable_file_over_the_cap_is_unknown(head, fail):
    """Fault injection on the first-bytes read: an ELF object over the cap, or a file whose bytes cannot be read,
    is never taken for a raw dump; its relocations are unknown (not PC-relative)."""
    assert adapter._compute_call_targets(_HugeRaw(head, fail)).unknown


# bounded exception texts


_EXCEPTION_SOURCES = ("bn_adapter.py", "bn_build.py", "plugin.py")
_RENDERERS = {"describe", "_brief", "bounded_text"}


def _unbounded_exception_texts(source: str):
    """``(line, form)`` of every exception text interpolated or converted without ``describe``: ``{exc}`` in an
    f-string, ``str(exc)``, or ``traceback.format_exc()`` outside ``bounded_text``."""
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    names = {handler.name for handler in ast.walk(tree) if isinstance(handler, ast.ExceptHandler) and handler.name}

    def wrapped(node) -> bool:
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in _RENDERERS:
                return True
            if isinstance(node, ast.FunctionDef):
                return node.name in _RENDERERS
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.FormattedValue) and isinstance(node.value, ast.Name) and node.value.id in names:
            yield node.lineno, "f-string"
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "str" and node.args \
                and isinstance(node.args[0], ast.Name) and node.args[0].id in names and not wrapped(node):
            yield node.lineno, "str()"
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "format_exc" and not wrapped(node):
            yield node.lineno, "traceback"


def test_every_exception_text_is_bounded():
    found = {name: list(_unbounded_exception_texts((_PACKAGE / name).read_text(encoding="utf-8")))
             for name in _EXCEPTION_SOURCES}
    assert not any(found.values()), found
    sample = ("def f():\n    try:\n        g()\n    except E as exc:\n        log(f'{exc}')\n        str(exc)\n"
              "        describe(exc)\n        traceback.format_exc()\n        bounded_text(traceback.format_exc())\n")
    assert sorted(form for _l, form in _unbounded_exception_texts(sample)) == ["f-string", "str()", "traceback"]


def test_describe_bounds_and_survives_a_broken_exception():
    class Broken(Exception):
        def __str__(self):
            raise RuntimeError("no text")

    assert report.describe(Broken()) == "Broken"
    assert len(report.describe(ValueError("y" * 5_000_000))) == report.MAX_EXCEPTION_TEXT
    assert report.describe(ValueError("a\nb")) == "a b"
    assert report.bounded_text("a\nb") == "a\nb" and len(report.bounded_text("z" * 10**6)) == report.MAX_TRACEBACK_TEXT


def test_a_failing_change_logs_a_bounded_line(archs):
    summary = report.ApplySummary(report_only=False)
    bn.LOG.clear()
    changes = adapter._Changes(summary, "t")

    def boom():
        raise RuntimeError("q" * 3_000_000)

    assert not changes.run("here", "doing " + "w" * 1_000_000, boom)
    assert all(len(text) < 1000 for _level, text, _l in bn.LOG) and bn.LOG
    assert all(len(why) <= 300 for _w, why in summary.failed)
