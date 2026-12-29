"""Invariants of the defect classes found by the full-sweep re-inspection, asserted globally (fake API).

* Fact provenance: every relocation table is either read in full (against the symbol table it links to) or its
  target is uncertain (every executable section when the target is not known), so no encoded or relocated value
  of a lost relocation is a fact; a kfunc call into a module's BTF has no confident identity; the section-name
  defaults of a program are labelled as defaults wherever they are shown; read-only data outside its section is
  unresolved.
* Bounded and at-least-N: every list of the reports is exact only when everything it is derived from was read
  (``report.LIST_SOURCES``), else "at least N" and ``<list>_at_least``; an executable section whose code could
  not be read makes every code count a lower bound; no unnamed symbol is dropped silently; the slot and record
  passes poll.
* Graceful per-element degradation: a tag whose type cannot be read is one listed failure, never a duplicate.
"""

from __future__ import annotations

import dataclasses
import random
import struct
import types

import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf.core import elf_records, errors, isa, lift_plan, objfile, provenance, relocs, report, text
from arch_linux_ebpf.core.errors import AnalysisCancelled, BoundedNotes
from asm import call_helper, exit_insn, insn, ld_imm64
from elfgen import ElfBuilder
from golden_objects import NAMES, object_bytes
from test_adapter import _view
from views import section_start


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


def _address(index: int) -> int:
    return 0x1000 * index


def _resolve_at(data: bytes, section: str, offset: int, raw: bytes) -> provenance.Resolution:
    """The lifter's decision for the instruction ``raw`` at ``section+offset`` (sections mapped at 0x1000 x index)."""
    elf = elf_records.parse_elf(data)
    sites, _others, _w = relocs.join(data, elf)
    calls = relocs.call_targets(sites, _address)
    loads = relocs.load_targets(sites, _address)
    uncertain = provenance.AddressRanges(provenance.uncertain_ranges(elf, _address))
    decoded = isa.decode(raw, _address(elf.section_named(section).index) + offset, False)
    return provenance.resolve(decoded, calls, loads, False, uncertain)


# provenance: relocation tables


def _entry(name: int, info: int, shndx: int, value: int, size: int) -> bytes:
    return struct.pack("<IBBHQQ", name, info, 0, shndx, value, size)


def _two_symbol_tables() -> bytes:
    """The inspector's repro: a fake symbol table placed before .symtab, and .relxdp (linked to .symtab) with an
    R_BPF_64_64 against symbol 1 (``cfg`` at .rodata+0); symbol 1 of the fake table lies at .rodata+0x40."""
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + exit_insn())
    builder.section(".rodata", bytes(0x80), flags=2)
    rodata = builder.index(".rodata")
    builder.section(".fake_symtab", _entry(0, 0, 0, 0, 0) + _entry(1, 0x11, rodata, 0x40, 8), type=2, flags=0)
    fake = builder.sections[-1]
    fake.link, fake.entsize, fake.info = len(builder.sections) + 1, 24, 1  # the real .strtab
    builder.rel("xdp", 0, relocs.R_BPF_64_64, builder.symbol("cfg", ".rodata", 0, 8, type=1))
    return builder.build().data


def test_a_relocation_table_linked_to_an_unread_symbol_table_is_not_read():
    data = _two_symbol_tables()
    elf = elf_records.parse_elf(data)
    xdp = elf.section_named("xdp").index
    assert not elf.symbols_complete and not elf.relocations_complete
    assert elf.relocations == () and xdp in elf.incomplete
    assert any("linked to section" in w and "not to the symbol table that is read" in w for w in elf.warnings)
    sites, _o, _w = relocs.join(data, elf)
    assert sites == ()
    assert relocs.read_only_ranges(sites, elf) == ()  # nothing marked from a misresolved symbol
    found = _resolve_at(data, "xdp", 0, ld_imm64(1, 0))
    assert found.provenance == "unresolved"  # not the fake symbol's 0x40, not the encoded 0


def test_a_relocation_table_linked_to_the_read_symbol_table_is_still_read():
    """With several symbol tables, a table linked to the one that is read is read as before."""
    data = bytearray(_two_symbol_tables())
    elf = elf_records.parse_elf(bytes(data))
    fake = elf.section_named(".fake_symtab").index
    rel = elf.section_named(".relxdp")
    shoff = int.from_bytes(data[0x28:0x30], "little")
    data[shoff + rel.index * 64 + 40:shoff + rel.index * 64 + 44] = fake.to_bytes(4, "little")
    elf = elf_records.parse_elf(bytes(data))
    assert len(elf.relocations) == 1 and elf.section_named("xdp").index not in elf.incomplete


@pytest.mark.parametrize("how", ["info_out_of_range", "outside_input_invalid_target", "crel", "after_cap"])
def test_a_lost_relocation_with_an_unknown_target_makes_every_code_section_uncertain(how, monkeypatch):
    """The inspector's repro (sh_info 999) and its siblings: a table that is not read and whose target is not
    known makes every executable section uncertain, so the LD_IMM64 its relocation patched is never an encoded
    fact ("r1 = const 0")."""
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + exit_insn())
    builder.section("tc", ld_imm64(1, 0) + exit_insn())
    builder.section(".data", bytes(8), flags=3)
    symbol = builder.symbol("g", ".data", 0, 8, type=1)
    builder.rel("tc", 0, relocs.R_BPF_64_64, symbol)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, symbol)
    built = builder.build()
    data = bytearray(built.data)
    elf = elf_records.parse_elf(bytes(data))
    at = built.shoff + elf.section_named(".relxdp").index * 64
    if how == "crel":
        data[at + 4:at + 8] = (0x40000014).to_bytes(4, "little")
    data[at + 44:at + 48] = (999).to_bytes(4, "little")
    if how == "outside_input_invalid_target":
        data[at + 24:at + 32] = (len(data) + 64).to_bytes(8, "little")
    if how == "after_cap":
        monkeypatch.setattr(elf_records, "MAX_RELOCATIONS", 1)
    elf = elf_records.parse_elf(bytes(data))
    code = {s.index for s in elf.sections if s.executable}
    assert not elf.relocations_complete and code <= set(elf.incomplete)
    assert _resolve_at(bytes(data), "xdp", 0, ld_imm64(1, 0)).provenance == "unresolved"
    if how == "crel":
        assert any("SHT_CREL" in w and "not read" in w for w in elf.warnings)


def test_a_crel_table_with_a_known_target_makes_that_section_uncertain():
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + exit_insn())
    builder.section(".data", bytes(8), flags=3)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, builder.symbol("g", ".data", 0, 8, type=1))
    built = builder.build()
    data = bytearray(built.data)
    at = built.shoff + elf_records.parse_elf(bytes(data)).section_named(".relxdp").index * 64
    data[at + 4:at + 8] = (0x40000014).to_bytes(4, "little")
    elf = elf_records.parse_elf(bytes(data))
    assert elf.incomplete == (elf.section_named("xdp").index,) and not elf.relocations_complete
    assert _resolve_at(bytes(data), "xdp", 0, ld_imm64(1, 0)).provenance == "unresolved"


def _raw_tables(data: bytes, elf):
    """Every relocation-like table of ``data`` with its entries decoded independently of the module (ELF64 LE)."""
    unread_types = set(elf_records.UNREAD_RELOCATION_SECTION_TYPES)
    for table in elf.sections:
        if table.type not in (elf_records.SHT_REL, elf_records.SHT_RELA) and table.type not in unread_types:
            continue
        if not table.size:
            continue
        entries = None
        rela = table.type == elf_records.SHT_RELA
        entry = 24 if rela else 16
        if table.type in (elf_records.SHT_REL, elf_records.SHT_RELA) and table.entsize in (0, entry) \
                and table.offset + table.size <= len(data):
            entries = set()
            for at in range(table.offset, table.offset + table.size // entry * entry, entry):
                offset, info = struct.unpack_from("<QQ", data, at)
                entries.add((table.info, offset, info & 0xFFFF_FFFF, info >> 32))
        yield table, entries


def _mutations(seed: int, count: int):
    base = object_bytes("el_v4")
    elf = elf_records.parse_elf(base)
    shoff = int.from_bytes(base[0x28:0x30], "little")
    tables = [s.index for s in elf.sections if s.type in (2, 4, 9)]
    rng = random.Random(seed)
    fields = ((4, 4, (2, 4, 9, 19, 0x40000014)), (24, 8, None), (32, 8, None), (40, 4, None), (44, 4, None),
              (56, 8, (0, 8, 16, 24)))
    for _index in range(count):
        data = bytearray(base)
        for _change in range(rng.randrange(1, 4)):
            at = shoff + rng.choice(tables) * 64
            where, width, choices = rng.choice(fields)
            current = int.from_bytes(data[at + where:at + where + width], "little")
            value = rng.choice(choices) if choices else rng.choice(
                (0, 1, 2, 999, current + 8, max(0, current - 8), current * 2, rng.randrange(1 << 12)))
            data[at + where:at + where + width] = (value % (1 << (8 * width))).to_bytes(width, "little")
        yield bytes(data)


def test_every_relocation_table_is_read_in_full_or_its_target_is_uncertain():
    """Invariant (fact provenance), over 400 mutations of a real object's table headers (type, offset, size, link,
    target, entry size): every relocation table is read in full against the symbol table it links to, or its
    target section (every executable section when the target is not known) is uncertain and the relocations are
    marked incomplete.  So no encoded value of an instruction whose relocation was lost is shown as a fact."""
    checked = 0
    for data in _mutations(1234, 400):
        try:
            elf = elf_records.parse_elf(data)
        except errors.ParseError:
            continue
        read = {(r.section, r.offset, r.type, r.symbol) for r in elf.relocations}
        code = {s.index for s in elf.sections if s.executable}
        symtabs = [s.index for s in elf.sections if s.type == elf_records.SHT_SYMTAB]
        for table, entries in _raw_tables(data, elf):
            valid = 0 < table.info < len(elf.sections)
            misread = len(symtabs) > 1 and table.link != symtabs[0]
            if entries is not None and valid and not misread and entries <= read:
                continue  # read in full
            checked += 1
            assert not elf.relocations_complete, table
            if valid:
                assert table.info in elf.incomplete, table
            else:
                assert code <= set(elf.incomplete), table
    assert checked >= 50


# provenance: kfunc identity

_MODULE = bytes.fromhex("852001004d000000")  # call kfunc#77, off=1 (a module's BTF)
_VMLINUX = bytes.fromhex("852000004d000000")  # call kfunc#77, off=0 (vmlinux)


def test_a_module_kfunc_has_no_confident_identity():
    """The inspector's repro: off=1 and off=0 with the same imm are two different kernel functions."""
    module, vmlinux = isa.decode(_MODULE, 0, False), isa.decode(_VMLINUX, 0, False)
    assert not isa.kfunc_identity_known(module) and isa.kfunc_identity_known(vmlinux)
    assert text.text_of(vmlinux) == "call kfunc#77" and text.text_of(module) == "call kfunc#77 (module BTF 1)"
    assert not [t for t in text.tokens(module) if t.kind in provenance.ADDRESS_TOKEN_KINDS]
    assert lift_plan.plan(module) == (("call", ("constptr", 8, isa.UNRESOLVED_CALL)),)
    assert lift_plan.plan(vmlinux) == (("call", ("constptr", 8, isa.kfunc_address(77))),)
    stats = objfile.scan_code(_MODULE + _VMLINUX, False)
    assert stats.kfunc_calls == ((77, 1),) and stats.module_kfunc_calls == (((1, 77), 1),)
    merged = objfile.merge_stats([stats, stats])
    assert merged.kfunc_calls == ((77, 2),) and merged.module_kfunc_calls == (((1, 77), 2),)


def test_module_kfuncs_are_reported_apart_and_get_no_stub(archs):
    builder = ElfBuilder()
    builder.section("xdp", _MODULE + _VMLINUX + exit_insn())
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    markdown = report.markdown_report("t", "s", info, (), (), report.ApplySummary())
    assert "| kfunc#77 | kfunc call by BTF ID | 1 |" in markdown
    assert "| kfunc#77 (module BTF 1) | kfunc call by a module's BTF ID; which function is not known statically" \
        in markdown
    stored = report.json_report("s", info, (), (), report.ApplySummary())
    assert stored["kfuncs"] == [{"btf_id": 77, "calls": 1, "calls_at_least": False}]
    assert stored["module_kfuncs"][0]["identity_known"] is False and stored["module_kfuncs_note"]
    from views import object_view
    view = object_view(data, arch=archs[0])
    adapter.annotate(view, adapter.AnnotateOptions())
    assert view.get_symbol_at(isa.kfunc_address(77)).name == "kfunc_77"
    assert view.get_symbol_at(isa.kfunc_address(78)) is None  # one stub only, for the vmlinux kfunc


def test_every_kfunc_reader_goes_through_the_one_identity_rule():
    """Invariant: every core module that renders, lifts or counts kfunc calls uses ``isa.kfunc_identity_known``."""
    import inspect
    for module in (text, lift_plan, objfile):
        assert "kfunc_identity_known" in inspect.getsource(module), module.__name__


# provenance: section-name defaults


def test_program_fields_are_labelled_as_section_name_defaults():
    """Invariant over every golden object: wherever a program's type, attach type, attach target or sleepable flag
    is shown (Markdown table, JSON entry, view tag), it is labelled as a default the loader may change."""
    for name in NAMES:
        data = object_bytes(name)
        elf = elf_records.parse_elf(data)
        info = objfile.analyze(data, elf)
        markdown = report.markdown_report("t", "s", info, (), (), report.ApplySummary())
        stored = report.json_report("s", info, (), (), report.ApplySummary())
        programs = [p for p in info.programs if p.kind == "program"]
        if any(report.loader_settable_fields(p) for p in programs):
            assert "| Program type (default) | Attach target (default) |" in markdown
            assert report.PROGRAM_DEFAULT_NOTE in markdown and stored["programs_note"] == report.PROGRAM_DEFAULT_NOTE
        for entry, program in zip(stored["programs"], info.programs):
            shown = [f for f in report.LOADER_SETTABLE_PROGRAM_FIELDS if entry[f] not in ("", False)]
            if program.kind == "program":
                assert entry["section_name_defaults"] == shown
        for program in programs:
            assert report.program_tag_text(program).endswith(
                "(section-name defaults; user space may change them before load)")
    kprobe = objfile.Program("p", 1, "kprobe/" + "x" * 1000, 0, 8, "program", "KPROBE", "", "x" * 1000)
    assert len(report.program_tag_text(kprobe)) <= report.MAX_TAG_TEXT
    assert report.loader_settable_fields(kprobe) == ("prog_type", "attach_target")


def test_zero_map_fields_are_still_labelled_compiled_defaults():
    legacy = objfile.MapDef("m", 1, "maps", 0, 20, "legacy", "HASH", 0, 4, 0, 0)
    assert report.loader_settable_fields(legacy) == report.LOADER_SETTABLE_MAP_FIELDS


# provenance: read-only data outside


def test_read_only_data_outside_its_section_is_unresolved():
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0x100) + exit_insn())
    builder.section(".rodata", bytes(8), flags=2)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, builder.symbol(".rodata", ".rodata", 0, 0, type=3))
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    assert [(s.kind, s.note) for s in sites] == [("other", relocs.OUTSIDE_READ_ONLY_NOTE)]
    assert _resolve_at(data, "xdp", 0, ld_imm64(1, 0x100)).provenance == "unresolved"
    stray = dataclasses.replace(sites[0], kind="data", note=relocs.READ_ONLY_DATA_NOTE,
                                target_section=elf.section_named(".rodata").index, target_offset=0x100)
    problems = BoundedNotes()
    assert relocs.read_only_ranges((stray,), elf, problems=problems) == ()
    assert any("1 read-only data references point outside their section" in p for p in problems.items)


# at least N: every derived list


def _symbol_capped(monkeypatch):
    """The inspector's repro: MAX_SYMBOLS 3 with five function symbols, one .maps and one .data symbol."""
    monkeypatch.setattr(elf_records, "MAX_SYMBOLS", 3)
    builder = ElfBuilder()
    builder.section("xdp", exit_insn() * 5)
    builder.section(".maps", bytes(32), flags=3)
    builder.section(".data", bytes(8), flags=3)
    for index in range(5):
        builder.symbol(f"f{index}", "xdp", 8 * index, 8)
    builder.symbol("m", ".maps", 0, 32, type=1)
    builder.symbol("d", ".data", 0, 8, type=1)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    sites, others, _w = relocs.join(data, elf)
    return info, report.markdown_report("t", "s", info, sites, others, report.ApplySummary()), \
        report.json_report("s", info, sites, others, report.ApplySummary())


def test_lists_derived_from_capped_symbols_print_at_least(monkeypatch):
    info, markdown, stored = _symbol_capped(monkeypatch)
    assert not info.elf.symbols_complete
    assert report.LOWER_BOUND_SYMBOLS in markdown
    for confident in ("No maps.", "No global variables.", "No externs.", "No sub-programs."):
        assert confident not in markdown, confident
    assert "No maps among those read" in markdown and "No global variables among those read" in markdown
    for key in ("programs", "maps", "data", "externs"):
        assert stored[f"{key}_at_least"] is True, key
    assert stored["helpers_at_least"] is False and stored["relocations_at_least"] is False


_JSON_LISTS = ("programs", "maps", "data", "helpers", "kfuncs", "module_kfuncs", "externs", "relocations",
               "other_relocations")


@pytest.mark.parametrize("symbols, relocations, code", [(s, r, c) for s in (True, False) for r in (True, False)
                                                        for c in (True, False)])
def test_every_list_is_at_least_exactly_when_its_sources_were_not_all_read(symbols, relocations, code):
    """Invariant over every combination of incomplete input: each JSON list has ``<list>_at_least``, True exactly
    when one of its ``LIST_SOURCES`` was not read in full; each Markdown table derived from an incomplete source
    says "at least" or "among those read" and never states a confident count or a confident empty."""
    data = object_bytes("el_v4")
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    elf = dataclasses.replace(elf, symbols_complete=symbols, relocations_complete=relocations)
    info = dataclasses.replace(info, elf=elf, unscanned_sections=0 if code else 1)
    sites, others, _w = relocs.join(data, elf)
    stored = report.json_report("s", info, sites, others, report.ApplySummary())
    known = report.Completeness(symbols, relocations, code)
    for key in _JSON_LISTS:
        assert stored[f"{key}_at_least"] is (not known.covers(key)), key
    assert set(_JSON_LISTS) <= set(report.LIST_SOURCES)
    markdown = report.markdown_report("t", "s", info, sites, others, report.ApplySummary())
    sections = {block.split("\n", 1)[0]: block for block in markdown.split("## ")[1:]}
    derived = {"Programs": "programs", "Sub-programs": "subprograms", "Maps": "maps", "Global data": "data",
               "Helpers used": "helpers", "Kernel functions and externs": "extern_references",
               "Relocations": "relocations"}
    for heading, key in derived.items():
        block = sections[heading]
        if known.covers(key):
            continue
        assert "at least" in block or "among those read" in block, heading
        assert not any(line.startswith("No ") and line.endswith(".") and "among those read" not in line
                       for line in block.splitlines()), heading


def test_an_unreadable_executable_section_makes_code_counts_lower_bounds():
    """The inspector's repro: kprobe/x's size runs past the end of the input; its program is listed, so every
    code count says "at least" and the JSON flags them."""
    builder = ElfBuilder()
    builder.section("xdp", call_helper(1) * 4 + exit_insn())
    builder.section("kprobe/x", call_helper(1) * 2 + exit_insn())
    builder.symbol("p", "xdp", 0, 0)
    builder.symbol("q", "kprobe/x", 0, 0)
    built = builder.build()
    data = bytearray(built.data)
    at = built.shoff + 2 * 64 + 32
    data[at:at + 8] = len(data).to_bytes(8, "little")
    data = bytes(data)
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert not info.code_complete and info.unreadable_sections == 1 and info.sections_not_scanned == 1
    assert "q" in {p.name for p in info.programs}
    markdown = report.markdown_report("t", "s", info, (), (), report.ApplySummary())
    assert "- at least 5 instructions in 1 executable sections (1 more were not scanned, see Notes)" in markdown
    assert "| 1 | bpf_map_lookup_elem | at least 4 |" in markdown and "Every instruction decoded." not in markdown
    stored = report.json_report("s", info, (), (), report.ApplySummary())
    assert stored["helpers"][0]["calls_at_least"] is True and stored["unreadable_sections"] == 1
    assert any("1 executable sections could not be read" in w for w in info.warnings)


def test_unnamed_data_and_extern_symbols_are_counted():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.section(".data", bytes(8), flags=3)
    builder.symbol("", ".data", 0, 8, type=1)
    builder.symbol("", 0, 0, 0, type=2)
    builder.symbol("named", 0, 0, 0, type=2)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert [e.name for e in info.externs] == ["named"] and info.data_symbols == ()
    assert any(w.startswith("1 global data symbols have no name") for w in info.warnings)
    assert any(w.startswith("1 undefined (extern) symbols have no name") for w in info.warnings)


# bounded: the slot and record passes poll


def test_the_extern_slot_pass_polls_over_the_names():
    sites = tuple(types.SimpleNamespace(kind="extern_call", symbol_name=f"x{i}") for i in range(2 * errors.POLL_EVERY))
    polls = []
    slots = relocs.extern_slots(sites, (1, 2), lambda: polls.append(1) and False)
    assert len(slots) == 2 * errors.POLL_EVERY and 1 not in slots.values() and len(polls) >= 5
    with pytest.raises(AnalysisCancelled):
        relocs.extern_slots(sites, (), lambda: True)


def test_the_record_merge_polls_while_ordering():
    entries = [(8 * i, b"\0" * 8, b"\1" * 8) for i in range(2 * errors.POLL_EVERY)]
    polls = []
    record, dropped = relocs.merge_patch_record(None, entries, lambda: polls.append(1) and False)
    assert dropped == 0 and len(record["patches"]) == len(entries) and len(polls) >= 6


# graceful degradation: tags and records


def test_an_unreadable_tag_type_is_one_listed_failure_not_a_duplicate(archs):
    view = _view(archs)
    address = section_start(view, "kprobe/do_sys_open")
    real = view.get_tags_at

    def tags_at(where):
        if where == address:
            return [types.SimpleNamespace(type=None)]  # a tag whose type cannot be read
        return real(where)

    view.get_tags_at = tags_at
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert not [t for t in view.tags if t[0] == address]
    assert any("tagging the program" in what and "could not be read" in what for _w, what in summary.failed)
    assert summary.tags_added == 6  # the other programs are still tagged


def test_a_refused_first_record_is_retried_before_any_write(archs):
    view = _view(archs)
    events = []
    real_store, real_write = view.store_metadata, view.write

    def store(key, value, *args, **kwargs):
        if key == adapter.PATCH_RECORD_KEY and not any(e[0] == "refused" for e in events):
            events.append(("refused",))
            raise RuntimeError("busy")
        events.append(("store", key))
        return real_store(key, value, *args, **kwargs)

    def write(address, data, *args, **kwargs):
        events.append(("write",))
        return real_write(address, data, *args, **kwargs)

    view.store_metadata, view.write = store, write
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    first_write = events.index(("write",))
    assert events.index(("store", adapter.PATCH_RECORD_KEY)) < first_write and summary.patches_applied > 0
    assert not any("could not be stored before" in note for note in summary.notes)


def test_an_unknown_target_marks_each_code_section_once(monkeypatch):
    """Bounded: many tables with an unknown target mark the executable sections once (linear), not once per table."""
    calls = []
    sections = tuple(elf_records.Section(i, f"s{i}", 1, 6, 0, 0, 8, 0, 0, 0) for i in range(1, 50))

    class Counting(tuple):
        def __iter__(self):
            calls.append(1)
            return super().__iter__()

    unread = elf_records._Unread(set(), {}, Counting(sections))
    for _index in range(100):
        unread(None)
    assert len(calls) == 1 and unread.incomplete == set(range(1, 50))
