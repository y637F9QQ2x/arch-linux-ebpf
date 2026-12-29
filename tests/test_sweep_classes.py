"""Invariants of the defect classes found by the latest full-sweep inspection, asserted globally (fake API).

* Fact provenance: no disassembly token of an instruction a relocation may set carries an address; relocations
  that disagree at one instruction leave it unresolved; a name made up for an unreadable symbol name never
  replaces a symbol; bytes lifted without a function are unresolved; the patch record is stored before the first
  patch is written; an existing data variable is never split by the read-only pass.
* Bounded and at-least-N: every count of relocations, symbols, helper and kfunc calls that a cap, budget or
  ignored table cut is printed "at least N" and flagged in the stored report; the merged code statistics are
  memoized and every input-sized pass polls.
* Graceful per-element degradation: a failing command registration or architecture lookup skips only that one.
"""

from __future__ import annotations

import dataclasses
import random
import types

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf import plugin
from arch_linux_ebpf.core import elf_records, errors, isa, objfile, provenance, relocs, report, text
from arch_linux_ebpf.core.errors import AnalysisCancelled
from asm import call_helper, call_local, exit_insn, insn, ld_imm64
from elfgen import ElfBuilder
from golden_objects import NAMES, object_bytes
from test_adapter import _filter_pid_address, _lift_at, _view
from views import object_view, section_start


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(adapter, "_STATE", adapter.Registration())
    monkeypatch.setattr(adapter, "_CALL_TARGETS", type(adapter._CALL_TARGETS)())
    monkeypatch.setattr(adapter, "_ABORTED", type(adapter._ABORTED)())
    monkeypatch.setattr(adapter, "_FAILED", type(adapter._FAILED)())
    monkeypatch.setattr(plugin, "_REGISTERED", False)


@pytest.fixture
def archs():
    state = adapter.register_architectures()
    return state.architectures[adapter.ARCH_LE], state.architectures[adapter.ARCH_BE]


# provenance: disassembly tokens

_ADDRESS_TYPES = {bn.InstructionTextTokenType.PossibleAddressToken,
                  bn.InstructionTextTokenType.CodeRelativeAddressToken}


def _instructions(big: bool):
    """Every opcode with assorted fields, every LD_IMM64 pseudo source, and random bytes."""
    rng = random.Random(4242 + big)
    for opcode in range(256):
        for src in range(16):
            for dst, off in ((0, 0), (1, 0), (1, 3)):
                for imm in (0, 1, -1, 0x10, 0x7FFF_FFFF):
                    yield insn(opcode, dst, src, off, imm, big_endian=big) + insn(0, big_endian=big)
    for src in range(7):
        yield ld_imm64(1, 0x10, src=src, big_endian=big)
    for _index in range(3000):
        yield bytes(rng.getrandbits(8) for _byte in range(16))


@pytest.mark.parametrize("big", [False, True], ids=["le", "be"])
def test_no_token_of_a_relocation_sensitive_instruction_carries_an_address(archs, big):
    """Invariant over every decodable instruction: where a relocation may set the value (a local call, a plain or
    function-reference LD_IMM64), neither the core's display tokens nor the adapter's text carries an address;
    everywhere else the display tokens are exactly the verifier-style tokens."""
    arch = archs[1] if big else archs[0]
    sensitive = 0
    for data in _instructions(big):
        decoded = isa.decode(data, 0x40, big)
        shown = provenance.display_tokens(decoded)
        assert text.render(shown) == text.text_of(decoded)
        if provenance.relocation_role(decoded) is None:
            assert shown == text.tokens(decoded)
            continue
        sensitive += 1
        assert not [t for t in shown if t.kind in provenance.ADDRESS_TOKEN_KINDS], (data.hex(), shown)
        rendered, _length = arch.get_instruction_text(data, 0x40)
        assert not [t for t in rendered if t.type in _ADDRESS_TYPES], (data.hex(), rendered)
    assert sensitive >= 20


def test_the_inspectors_ld_imm64_repro_is_a_plain_integer(archs):
    decoded = isa.decode(ld_imm64(1, 0x10), 0x40, False)
    assert [(t.kind, t.text, t.value) for t in text.tokens(decoded)][-1] == ("addr", "0x10", 0x10)
    assert [(t.kind, t.text, t.value) for t in provenance.display_tokens(decoded)] == [
        ("reg", "r1", 0), ("text", " = ", 0), ("int", "0x10", 0x10)]
    rendered, _length = archs[0].get_instruction_text(ld_imm64(1, 0x10), 0x40)
    assert rendered[-1].type == bn.InstructionTextTokenType.IntegerToken and rendered[-1].value == 0x10
    helper, _length = archs[0].get_instruction_text(call_helper(1), 0x40)  # a fact: the helper stub's address
    assert helper[-1].type == bn.InstructionTextTokenType.PossibleAddressToken


# provenance: conflicting relocations


def _conflicting(identical: bool = False):
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + call_local(-1) + exit_insn())
    builder.section(".text", exit_insn() + exit_insn())
    builder.section(".data", bytes(16), flags=3)
    a = builder.symbol("a", ".data", 0, 8, type=1)
    c = a if identical else builder.symbol("c", ".data", 8, 8, type=1)
    f1 = builder.symbol("f1", ".text", 0, 8)
    f2 = f1 if identical else builder.symbol("f2", ".text", 8, 8)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, a)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, c)
    builder.rel("xdp", 16, relocs.R_BPF_64_32, f1)
    builder.rel("xdp", 16, relocs.R_BPF_64_32, f2)
    return builder.build().data


def test_relocations_that_disagree_leave_the_instruction_unresolved():
    """The inspector's repro: two R_BPF_64_64 at one LD_IMM64 (``a`` and ``c``) and two R_BPF_64_32 at one call
    (``f1`` and ``f2``).  libbpf would apply both, so neither value is a fact: both sites are ``other`` with the
    conflict note, the lifter's rule gives unresolved, no patch is planned, and a warning counts them."""
    data = _conflicting()
    elf = elf_records.parse_elf(data)
    sites, _others, warnings = relocs.join(data, elf)
    assert [(s.offset, s.kind, s.note) for s in sites] == [(0, "other", relocs.CONFLICT_NOTE),
                                                            (16, "other", relocs.CONFLICT_NOTE)]
    assert any("2 relocations name another symbol or target" in w and "unresolved" in w for w in warnings)
    calls = relocs.call_targets(sites, lambda index: 0x1000 * index)
    loads = relocs.load_targets(sites, lambda index: 0x1000 * index)
    xdp = 0x1000 * elf.section_named("xdp").index
    load = isa.decode(ld_imm64(1, 0), xdp, False)
    call = isa.decode(call_local(-1), xdp + 16, False)
    assert provenance.resolve(load, calls, loads).provenance == "unresolved"
    assert provenance.resolve(call, calls, loads) == provenance.Resolution(call_target=isa.UNRESOLVED_CALL)
    assert not [p for p, _s, _w in relocs.iter_patches(data, elf, sites, lambda i: 0x1000 * i, {}) if p is not None]


def test_identical_repeats_are_still_collapsed():
    data = _conflicting(identical=True)
    elf = elf_records.parse_elf(data)
    sites, _others, warnings = relocs.join(data, elf)
    assert [(s.offset, s.kind) for s in sites] == [(0, "data"), (16, "call")]
    assert any("2 relocations repeat an instruction" in w for w in warnings)
    assert not any("name another symbol" in w for w in warnings)


@pytest.mark.parametrize("order", ["valid_first", "other_first"])
def test_a_usable_and_an_unusable_relocation_at_one_instruction_conflict(order):
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + exit_insn())
    builder.section(".data", bytes(8), flags=3)
    good = builder.symbol("g", ".data", 0, 8, type=1)
    pairs = [(relocs.R_BPF_64_64, good), (relocs.R_BPF_64_64, 0)]  # symbol 0: names no symbol ("other")
    for rtype, symbol in (pairs if order == "valid_first" else pairs[::-1]):
        builder.rel("xdp", 0, rtype, symbol)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, good)  # a third one: the instruction stays unresolved
    data = builder.build().data
    sites, _others, _warnings = relocs.join(data, elf_records.parse_elf(data))
    assert [s.kind for s in sites] == ["other"]


def test_a_conflicting_view_lifts_unresolved(archs):
    little = archs[0]
    view = object_view(_conflicting(), arch=little)
    start = section_start(view, "xdp")
    assert "unimplemented" in str(_lift_at(little, view, start))
    assert _lift_at(little, view, start + 16) == [("call", ("const_pointer", 8, isa.UNRESOLVED_CALL))]
    result = adapter.annotate(view, adapter.AnnotateOptions())
    assert result.summary.patches_applied == 0
    assert relocs.CONFLICT_NOTE in view.get_comment_at(start)


# provenance: placeholder names


def _unnamed_function_object(alias: str = ""):
    builder = ElfBuilder()
    builder.section("xdp", exit_insn() + exit_insn())
    builder.symbol("", "xdp", 0, 16)  # no name: a placeholder is made up
    if alias:
        builder.symbol(alias, "xdp", 0, 16)
    return builder.build().data


def _corrupt_name(data: bytes, name: str) -> bytes:
    """``data`` with the st_name of the symbol ``name`` pointing far outside the string table."""
    elf = elf_records.parse_elf(data)
    table = next(s for s in elf.sections if s.type == 2)
    index = next(s.index for s in elf.symbols if s.name == name)
    at = table.offset + index * 24
    out = bytearray(data)
    out[at:at + 4] = (0x7FFF_FFFF).to_bytes(4, "little")
    return bytes(out)


def test_an_unreadable_symbol_name_is_a_flagged_placeholder():
    """The inspector's repro: ``prog_main``'s st_name corrupted to 0x7fffffff gives the placeholder ``xdp_0``,
    flagged on the program, warned about, and marked in the stored report."""
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.symbol("prog_main", "xdp", 0, 8)
    data = _corrupt_name(builder.build().data, "prog_main")
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    assert [(p.name, p.from_symbol, p.placeholder) for p in info.programs] == [("xdp_0", True, True)]
    assert any("could not be read" in w and "placeholder" in w for w in info.warnings)
    stored = report.json_report("x", info, (), (), report.ApplySummary())
    assert stored["programs"][0]["name_placeholder"] is True
    assert "| xdp_0 (name not read) | xdp |" in report.markdown_report("t", "x", info, (), (), report.ApplySummary())
    assert adapter._may_name(types.SimpleNamespace(auto=True, name="prog_main"), "xdp_0", (), True) is False
    assert adapter._may_name(None, "xdp_0", (), True) is True


@pytest.mark.parametrize("data_name", ["unnamed", "section_program"])
def test_a_placeholder_never_replaces_a_loader_symbol(archs, data_name):
    """Invariant over every made-up name (an unreadable symbol name, a section without function symbols): it names
    an address that has no symbol, and never replaces the loader's (export) name."""
    little = archs[0]
    if data_name == "unnamed":
        data = _unnamed_function_object()
    else:
        builder = ElfBuilder()
        builder.section("xdp", exit_insn())
        data = builder.build().data
    for loader_name in (None, "prog_main"):
        view = object_view(data, arch=little)
        address = section_start(view, "xdp")
        if loader_name:
            view.define_auto_symbol_for_test(bn.SymbolType.FunctionSymbol, address, loader_name)
        result = adapter.annotate(view, adapter.AnnotateOptions())
        program = next(p for p in result.info.programs if p.kind == "program")
        assert program.placeholder
        assert view.get_symbol_at(address).name == (loader_name or program.name)


def test_a_named_alias_is_preferred_over_an_unreadable_name():
    data = _unnamed_function_object(alias="real_name")
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert [(p.name, p.placeholder, p.aliases) for p in info.programs] == [("real_name", False, ())]


# provenance: lifts and records


def test_bytes_lifted_without_a_function_are_unresolved(archs):
    for arch in archs:
        big = arch.name == adapter.ARCH_BE
        detached = bn.LowLevelILFunction(arch)
        arch.get_instruction_low_level_il(call_local(4, big_endian=big), 0x40, detached)
        assert detached.instructions == [("call", ("const_pointer", 8, isa.UNRESOLVED_CALL))]
        detached = bn.LowLevelILFunction(arch)
        arch.get_instruction_low_level_il(ld_imm64(1, 0x10, big_endian=big), 0x40, detached)
        assert "unimplemented" in str(detached.instructions) and "0x10" not in str(detached.instructions)
        detached = bn.LowLevelILFunction(arch)  # not relocation-sensitive: still the encoded fact
        arch.get_instruction_low_level_il(insn(0xB7, 1, 0, 0, 7, big_endian=big), 0x40, detached)
        assert "7" in str(detached.instructions)


def test_the_patch_record_is_stored_before_the_first_patch_is_written(archs):
    """A lift during the pass never sees patched bytes without a record: the record of every planned patch is
    stored before the first write, and a pass whose patches all went in stores it only that once."""
    view = _view(archs)
    events = []
    real_store, real_write = view.store_metadata, view.write

    def store(key, value, *args, **kwargs):
        events.append(("store", key))
        return real_store(key, value, *args, **kwargs)

    def write(address, data, *args, **kwargs):
        events.append(("write", address))
        return real_write(address, data, *args, **kwargs)

    view.store_metadata, view.write = store, write
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert summary.patches_applied > 0
    first_write = next(i for i, e in enumerate(events) if e[0] == "write")
    records = [i for i, e in enumerate(events) if e == ("store", adapter.PATCH_RECORD_KEY)]
    assert records and records[0] < first_write and len(records) == 1
    assert len(view.query_metadata(adapter.PATCH_RECORD_KEY)["patches"]) == summary.patches_applied


def test_a_refused_first_record_is_stored_after_the_patches(archs):
    """Fault injection on the first record store only: the patches still go in, the record is stored afterwards,
    and the refusal is a listed failure (nothing is written back)."""
    view = _view(archs)
    real_store = view.store_metadata
    refused = []

    def store(key, value, *args, **kwargs):
        if key == adapter.PATCH_RECORD_KEY and not refused:
            refused.append(1)
            raise RuntimeError("busy")
        return real_store(key, value, *args, **kwargs)

    view.store_metadata = store
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert summary.patches_applied > 0 and refused
    assert len(view.query_metadata(adapter.PATCH_RECORD_KEY)["patches"]) == summary.patches_applied
    assert any("busy" in what for _w, what in summary.failed)
    assert not any("written back" in note for note in summary.notes)


def test_a_skipped_patch_is_dropped_from_the_record(archs):
    """A planned patch that is not written (the view's bytes differ) is not left in the stored record."""
    view = _view(archs)
    sites = adapter.annotate(view, adapter.AnnotateOptions(), apply=False).sites
    site = next(s for s in sites if s.kind == "map")
    address = section_start(view, site.section_name) + site.offset
    view.write(address + 4, b"\x99\x99\x99\x99")  # the user changed these bytes
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert any("differ" in why for _w, why in summary.skipped)
    assert len(view.query_metadata(adapter.PATCH_RECORD_KEY)["patches"]) == summary.patches_applied


# provenance: covering variables


def test_a_variable_covering_a_read_only_global_is_never_split(archs):
    """A user (or debug-info) variable that starts before a read-only global and covers it is kept whole by both
    passes, and a note counts the global; a volatile one needs no note."""
    for owner in ("user", "auto"):
        for volatile in (False, True):
            view = _view(archs)
            address = _filter_pid_address(view)
            outer = bn.Type.array(bn.Type.int(1, False), 16)
            if volatile:
                builder = outer.mutable_copy()
                builder.volatile = True
                outer = builder.immutable_copy()
            if owner == "user":
                view.define_user_data_var(address - 4, outer)
            else:
                view.define_auto_data_var_for_test(address - 4, outer)
            opened = adapter.mark_read_only_data_of_view(view)
            annotated = adapter.annotate(view, adapter.AnnotateOptions()).summary
            assert view.get_data_var_at(address) is None, (owner, volatile)
            assert view.get_data_var_at(address - 4).type == outer
            noted = [n for n in opened.notes + annotated.notes if "lie inside a data variable" in n]
            assert bool(noted) == (not volatile), (owner, volatile, noted)


def test_the_covering_decision():
    def var(var_type, auto, address=0):
        return types.SimpleNamespace(type=var_type, auto_discovered=auto, address=address)

    struct = bn.Type.named_type_reference(bn.NamedTypeReferenceClass.StructNamedTypeClass, "config", width=16)
    read = lambda: b"\x01\0\0\0"  # noqa: E731
    assert adapter.read_only_type_decision(None, 4, read, covering=var(struct, False)) == ("keep_covered", struct)
    assert adapter.read_only_type_decision(None, 4, read, covering=var(None, True))[0] == "keep_covered"
    view = types.SimpleNamespace(get_previous_data_var_before=lambda address: var(struct, False, 0x100))
    assert adapter._covering_var(view, 0x104) is not None and adapter._covering_var(view, 0x110) is None
    unknown = types.SimpleNamespace(get_previous_data_var_before=lambda address: types.SimpleNamespace())
    assert adapter._covering_var(unknown, 0x104) is not None  # an extent that cannot be read: kept whole
    assert adapter._covering_var(types.SimpleNamespace(get_previous_data_var_before=lambda a: None), 4) is None


# bounded: at least N


def _two_overlapping_tables(monkeypatch):
    monkeypatch.setattr(elf_records, "RELOCATION_TABLE_BYTES_PER_INPUT_BYTE", 0)
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + call_helper(1) + exit_insn())
    builder.section(".data", bytes(8), flags=3)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, builder.symbol("g", ".data", 0, 8, type=1))
    return builder.build().data


def _reports(data, info=None):
    elf = elf_records.parse_elf(data)
    info = info or objfile.analyze(data, elf)
    sites, others, _w = relocs.join(data, elf)
    markdown = report.markdown_report("t", "s", info, sites, others, report.ApplySummary())
    return info, markdown, report.json_report("s", info, sites, others, report.ApplySummary())


def test_unread_relocations_make_every_relocation_count_a_lower_bound(monkeypatch):
    info, markdown, stored = _reports(_two_overlapping_tables(monkeypatch))
    assert not info.elf.relocations_complete and info.elf.symbols_complete
    assert "at least 0 relocations" in markdown and report.LOWER_BOUND_RELOCATIONS in markdown
    assert "No code relocations among those read" in markdown and "No code relocations." not in markdown
    assert stored["elf"]["relocations_complete"] is False and stored["relocations_at_least"] is True
    assert report.LOWER_BOUND_EXTERNS in markdown


def test_capped_symbols_print_at_least(monkeypatch):
    monkeypatch.setattr(elf_records, "MAX_SYMBOLS", 2)
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    for index in range(5):
        builder.symbol(f"s{index}", "xdp", 0, 0, type=1)
    info, markdown, stored = _reports(builder.build().data)
    assert not info.elf.symbols_complete and f"at least {len(info.elf.symbols)} symbols" in markdown
    assert stored["elf"]["symbols_complete"] is False


def test_unscanned_code_makes_helper_and_kfunc_counts_lower_bounds():
    builder = ElfBuilder()
    builder.section("xdp", call_helper(1) * 3 + insn(0x85, 0, 2, 0, 77) + exit_insn())
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    partial = dataclasses.replace(info, unscanned_sections=1, unscanned_bytes=8)
    _info, markdown, stored = _reports(data, partial)
    assert report.LOWER_BOUND_CODE in markdown
    assert "| 1 | bpf_map_lookup_elem | at least 3 |" in markdown
    assert "| kfunc#77 | kfunc call by BTF ID | at least 1 |" in markdown
    assert stored["helpers"][0]["calls_at_least"] is True and stored["kfuncs"][0]["calls_at_least"] is True
    _info, complete, stored = _reports(data)
    assert "at least" not in complete and stored["helpers"][0]["calls_at_least"] is False


@pytest.mark.parametrize("name", NAMES)
def test_a_complete_object_prints_exact_counts(name):
    """Invariant: when everything was read, no count says "at least" and every completeness flag is set."""
    info, markdown, stored = _reports(object_bytes(name))
    assert info.elf.symbols_complete and info.elf.relocations_complete and info.code_complete
    assert "at least" not in markdown.split("## Notes")[0]
    assert stored["elf"]["symbols_complete"] and stored["elf"]["relocations_complete"]
    assert not stored["relocations_at_least"]


def test_no_code_relocations_is_said_once():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    _info, markdown, _stored = _reports(builder.build().data)
    assert markdown.count("No code relocations.") == 1


def test_every_count_text_goes_through_the_one_rule():
    assert report.count_text(5, True) == "5" and report.count_text(5, False) == "at least 5"
    known = report.Completeness(relocations=False)
    assert not known.externs and report.Completeness().externs


# bounded: memoized and polled


def test_the_merged_statistics_are_memoized_per_object():
    data = object_bytes("el_v4")
    info = objfile.analyze(data, elf_records.parse_elf(data))
    with pytest.raises(AnalysisCancelled):
        info.stats(lambda: True)  # a cancelled merge stores nothing
    first = info.stats()
    assert info.stats(lambda: True) is first  # memoized: no rework, no poll
    assert info == objfile.analyze(data, elf_records.parse_elf(data))  # the memo is not part of the value


def test_next_distinct_polls_both_passes():
    values = list(range(3 * errors.POLL_EVERY))
    polls = []
    elf_records.next_distinct(values, len(values), lambda: polls.append(1) and False)
    assert len(polls) >= 6  # each of its two passes polls about once per POLL_EVERY values


def test_the_json_report_polls_over_the_maps():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.section(".maps", bytes(8), flags=3)
    for index in range(2 * errors.POLL_EVERY):
        builder.symbol(f"m{index}", ".maps", 0, 8, type=1)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    info.stats()
    polls = []
    report.json_report("s", info, (), (), report.ApplySummary(), cancelled=lambda: polls.append(1) and False)
    assert len(polls) >= 2


# graceful per-element degradation


def test_a_failing_command_registration_skips_only_that_command(monkeypatch):
    """Fault injection on each command registration in turn: the other command and the view event are still
    registered, and the failure is logged at warning level."""
    for broken_index, (broken, *_rest) in enumerate(plugin.COMMANDS):
        bn.PluginCommand.reset()
        bn.BinaryViewType.finalized_events = []
        bn.__dict__.pop(plugin.PROCESS_MARKER, None)
        monkeypatch.setattr(plugin, "_REGISTERED", False)
        real = bn.PluginCommand.register.__func__

        def register(cls, name, *args, broken=broken, real=real):
            if name.endswith(broken):
                raise RuntimeError("menu refused")
            return real(cls, name, *args)

        monkeypatch.setattr(bn.PluginCommand, "register", classmethod(register))
        plugin.register()
        names = [c["name"] for c in bn.PluginCommand.registered]
        expected = [f"{plugin.MENU}\\{n}" for i, (n, *_r) in enumerate(plugin.COMMANDS) if i != broken_index]
        assert names == expected
        assert bn.BinaryViewType.finalized_events
        assert any(level == "warn" and "menu refused" in text for level, text, _g in bn.LOG)
        monkeypatch.undo()
        monkeypatch.setattr(adapter, "_STATE", adapter.Registration())


def test_a_raising_architecture_lookup_skips_only_that_byte_order(monkeypatch):
    meta = type(bn.Architecture)
    real = meta.__contains__

    def contains(cls, name):
        if name == adapter.ARCH_LE:
            raise RuntimeError("lookup broke")
        return real(cls, name)

    monkeypatch.setattr(meta, "__contains__", contains)
    state = adapter.register_architectures()
    assert adapter.ARCH_LE not in state.architectures  # unknown whether the name is taken: not replaced
    assert adapter.ARCH_BE in state.architectures and adapter.ARCH_BE in state.platforms
    assert any("lookup broke" in note for note in state.notes)
    assert any(level == "warn" and "lookup broke" in text for level, text, _g in bn.LOG)
