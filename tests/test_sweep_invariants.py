"""Invariants of the defect classes found by the full-sweep inspection, asserted globally (fake API).

* Fact provenance: no existing data-variable type is replaced by a guess (only ``volatile`` is added), a value the
  loader may change is labelled a compiled default in every report, and unreadable relocations lift as unresolved.
* Bounded and cancellable: every symbol-sized prelude polls periodically, the symbol index is memoized per
  ELF file, and an oversized patch record is never copied in full.
* Graceful per-element degradation: a failing registration step skips only what depends on it.
"""

from __future__ import annotations

import itertools

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf.core import elf_records, errors, isa, objfile, relocs, report
from arch_linux_ebpf.core.errors import AnalysisCancelled
from asm import exit_insn, insn
from elfgen import ElfBuilder
from golden_objects import object_bytes
from test_adapter import _filter_pid_address, _lift_at, _view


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


# fact provenance: types


def _volatile(var_type):
    builder = var_type.mutable_copy()
    builder.volatile = True
    return builder.immutable_copy()


_STRUCT = bn.Type.named_type_reference(bn.NamedTypeReferenceClass.StructNamedTypeClass, "config", width=4)
_TYPES = {
    "signed int": bn.Type.int(4, True),
    "struct": _STRUCT,
    "char array": bn.Type.array(bn.Type.int(1, True, "char"), 4),
    "narrow": bn.Type.int(1, False),
}
_CASES = list(itertools.product(["auto", "user"], sorted(_TYPES), [False, True], ["open", "annotate", "both"]))


@pytest.mark.parametrize("owner,name,volatile,passes", _CASES)
def test_no_existing_type_is_ever_replaced_by_a_guess(archs, owner, name, volatile, passes):
    """Invariant over every kind of existing variable (auto from the loader, debug info or analysis, or the
    user's), every type (signed scalar, struct, array, narrower scalar), volatile or not, and every pass order:
    the variable afterwards has exactly its own type, or its own type with only ``volatile`` added."""
    view = _view(archs)
    address = _filter_pid_address(view)
    before = _volatile(_TYPES[name]) if volatile else _TYPES[name]
    if owner == "auto":
        view.define_auto_data_var_for_test(address, before)
    else:
        view.define_user_data_var(address, before)
    if passes in ("open", "both"):
        adapter.mark_read_only_data_of_view(view)
    if passes in ("annotate", "both"):
        adapter.annotate(view, adapter.AnnotateOptions())
    after = view.get_data_var_at(address)
    assert after.type in (before, _volatile(before)), (str(before), str(after.type))
    if owner == "user":
        assert after.type == before and not after.auto_discovered  # the user's own type is never touched
    elif volatile:
        assert after.type == before  # already volatile: the debug-info type is kept exactly
    else:
        assert after.type == _volatile(before)  # only the qualifier is added


def test_the_reported_debug_info_cases_keep_their_types(archs):
    """The inspector's repro: an auto ``volatile struct config`` and an auto ``volatile int32_t`` survive the
    open-time pass and Annotate with their struct and signedness."""
    for kept in (_volatile(_STRUCT), _volatile(bn.Type.int(4, True))):
        view = _view(archs)
        address = _filter_pid_address(view)
        view.define_auto_data_var_for_test(address, kept)
        adapter.mark_read_only_data_of_view(view)
        assert view.get_data_var_at(address).type == kept
        adapter.annotate(view, adapter.AnnotateOptions())
        assert view.get_data_var_at(address).type == kept and str(kept) != "volatile uint32_t"


def test_the_type_decision_covers_every_state():
    """The one rule every global goes through, state by state (no view needed)."""
    def var(var_type, auto):
        return type("Var", (), {"type": var_type, "auto_discovered": auto})()

    plain_int, struct = bn.Type.int(4, True), _STRUCT
    read = lambda: b"\x01\0\0\0"  # noqa: E731
    assert adapter.read_only_type_decision(None, 4, read)[0] == "define"
    assert adapter.read_only_type_decision(var(_volatile(struct), True), 4, read) == ("keep", _volatile(struct))
    assert adapter.read_only_type_decision(var(_volatile(struct), True), 4, read, user=True) == (
        "promote", _volatile(struct))
    assert adapter.read_only_type_decision(var(_volatile(plain_int), False), 4, read, True)[0] == "keep"
    assert adapter.read_only_type_decision(var(plain_int, False), 4, read)[0] == "keep_user"
    assert adapter.read_only_type_decision(var(struct, True), 4, read) == ("qualify", _volatile(struct))
    with pytest.raises(ValueError, match="could not be read"):
        adapter.read_only_type_decision(var(None, True), 4, read)


def test_a_narrower_automatic_type_is_kept_and_noted(archs):
    view = _view(archs)
    address = _filter_pid_address(view)
    view.define_auto_data_var_for_test(address, bn.Type.int(1, False))
    summary = adapter.mark_read_only_data_of_view(view)
    assert view.get_data_var_at(address).type == _volatile(bn.Type.int(1, False))
    assert any("narrower than the global" in note for note in summary.notes), summary.notes


# fact provenance: map fields


def _legacy_object() -> bytes:
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.section("maps", b"".join(v.to_bytes(4, "little") for v in (2, 4, 8, 1024, 1)), flags=3)
    builder.symbol("counts", "maps", 0, 20, type=1)
    builder.section(".maps", bytes(8), flags=3)
    builder.symbol("btf_map", ".maps", 0, 8, type=1)
    return builder.build().data


def _rendered(entry: dict):
    return [k for k in report.LOADER_SETTABLE_MAP_FIELDS if k in entry and entry[k] not in (-1, "", None)]


@pytest.mark.parametrize("name", ["legacy", "el_v1", "el_v4", "eb_v4"])
def test_every_loader_settable_map_value_is_labelled_a_compiled_default(name):
    """Invariant: every map field the loader may change before load (type, key, value, max entries, flags) that a
    report renders is labelled a compiled default, in the JSON entry itself and in the Markdown table."""
    data = _legacy_object() if name == "legacy" else object_bytes(name)
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    sites, others, _w = relocs.join(data, elf)
    stored = report.json_report("x", info, sites, others, report.ApplySummary())
    shown = [entry for entry in stored["maps"] if _rendered(entry)]
    for entry in stored["maps"]:
        assert set(_rendered(entry)) <= set(entry["compiled_defaults"]), entry
    markdown = report.markdown_report("t", "x", info, sites, others, report.ApplySummary())
    if shown:
        assert stored["maps_note"] == report.COMPILED_DEFAULT_NOTE
        assert "Compiled defaults: " + report.COMPILED_DEFAULT_NOTE in markdown
        assert "| Max entries (default) |" in markdown
    else:
        assert "maps_note" not in stored and "Compiled defaults" not in markdown
    if name == "legacy":
        entry = next(e for e in stored["maps"] if e["name"] == "counts")
        assert (entry["max_entries"], entry["map_flags"]) == (1024, 1) and len(shown) == 1
        assert entry["compiled_defaults"] == list(report.LOADER_SETTABLE_MAP_FIELDS)
        assert next(e for e in stored["maps"] if e["name"] == "btf_map")["compiled_defaults"] == []


# fact provenance: unreadable relocations


def test_unreadable_relocations_lift_as_unresolved_and_are_read_again(archs, monkeypatch):
    """A failed read of the relocations never shows a relocated call's PC-relative misreading (or a load's
    encoded constant) as a fact, and is not cached for good: a later lift reads the file again."""
    view = _view(archs)
    little = archs[0]
    call = view.get_section_by_name("kprobe/do_sys_open").start + 0xF8
    real_read = view.parent_view.read
    fail = [True]

    def flaky(address, length):
        if fail[0]:
            raise OSError("transient")
        return real_read(address, length)

    view.parent_view.read = flaky
    assert _lift_at(little, view, call) == [("call", ("const_pointer", 8, isa.UNRESOLVED_CALL))]
    targets = adapter.relocated_call_targets(view)
    assert targets.unknown and adapter._cache_key(view) not in adapter._CALL_TARGETS
    load = next(address for address in targets.loads) if targets.loads else None
    assert load is None  # nothing is known
    fail[0] = False
    text = view.get_section_by_name(".text").start
    assert _lift_at(little, view, call) == [("call", ("const_pointer", 8, text + 0x20))]
    assert not adapter._FAILED and not adapter.relocated_call_targets(view).unknown


def test_unreadable_relocations_are_retried_a_bounded_number_of_times(archs, monkeypatch):
    view = _view(archs)
    reads = []

    def broken(address, length):
        reads.append(address)
        raise OSError("gone")

    view.parent_view.read = broken
    for _attempt in range(adapter.MAX_READ_ATTEMPTS + 5):
        assert adapter.relocated_call_targets(view).unknown
    assert len(reads) == adapter.MAX_READ_ATTEMPTS  # then cached until forgotten
    assert sum("could not be read in" in text for _l, text, _g in bn.LOG) == 1
    adapter.forget_relocated_targets(view)
    assert not adapter._FAILED


def test_an_unknown_load_lifts_as_unimplemented(archs, monkeypatch):
    view = _view(archs)
    little = archs[0]
    sites = adapter.annotate(view, adapter.AnnotateOptions(), apply=False).sites
    site = next(s for s in sites if s.kind == "map")
    address = view.get_section_by_name(site.section_name).start + site.offset
    known = _lift_at(little, view, address)
    assert "const_pointer" in str(known)  # the relocated address, when the relocations are known
    monkeypatch.setattr(adapter, "relocated_call_targets", lambda bv, cancelled=None: adapter.RelocatedTargets(
        unknown=True))
    lifted = _lift_at(little, view, address)
    assert "unimplemented" in str(lifted) and "const" not in str(lifted), lifted


def test_an_aborted_read_is_unknown_not_pc_relative(archs):
    view = _view(archs)
    view.analysis_aborted = True
    targets = adapter.relocated_call_targets(view)
    assert targets == {} and targets.unknown
    assert adapter.relocated_call_targets(view).unknown  # still aborted: not read again, still unknown


# bounded and cancellable


def _symbol_heavy(count: int) -> bytes:
    builder = ElfBuilder()
    builder.section("xdp", insn(0x95))
    builder.section(".rodata", bytes(64), flags=2)
    builder.section("maps", bytes(40), flags=3)
    for index in range(count):
        if index % 3 == 0:
            builder.symbol(f"u{index}", 0, 0, 0, type=1)  # undefined: an extern
        elif index % 3 == 1:
            builder.symbol(f"r{index}", ".rodata", index % 64, 0, type=1)
        else:
            builder.symbol(f"m{index}", "maps", 0, 4, type=1)
    return builder.build().data


_HEAVY_COUNT = 3 * errors.POLL_EVERY + 7
_HEAVY = _symbol_heavy(_HEAVY_COUNT)


@pytest.mark.parametrize("name", ["analyze", "join", "read_only_ranges", "symbols_by_section", "names_at",
                                  "restore_original"])
def test_symbol_sized_passes_poll_periodically(name):
    """Every pass over the symbols polls about once per ``POLL_EVERY`` symbols (not once, or never, as the
    preludes did), on a fresh ELF file (the symbol index is memoized per file)."""
    elf = elf_records.parse_elf(_HEAVY)
    polls = []
    stop = lambda: polls.append(1) and False  # noqa: E731
    record = {"version": 1, "patches": [[0, "00", "00"]] * _HEAVY_COUNT}
    run = {
        "analyze": lambda: objfile.analyze(_HEAVY, elf, stop),
        "join": lambda: relocs.join(_HEAVY, elf, stop),
        "read_only_ranges": lambda: relocs.read_only_ranges((), elf, stop),
        "symbols_by_section": lambda: elf_records.symbols_by_section(elf, stop),
        "names_at": lambda: elf_records.names_at(elf_records.symbols_by_section(elf), stop),
        "restore_original": lambda: relocs.restore_original(bytes(8), record, stop),
    }[name]
    run()
    assert len(polls) >= _HEAVY_COUNT // errors.POLL_EVERY, (name, len(polls))
    polls.clear()
    with pytest.raises(AnalysisCancelled):
        stop_now = lambda: polls.append(1) is None and len(polls) > 2  # noqa: E731
        {"analyze": lambda: objfile.analyze(_HEAVY, elf_records.parse_elf(_HEAVY), stop_now),
         "join": lambda: relocs.join(_HEAVY, elf_records.parse_elf(_HEAVY), stop_now),
         "read_only_ranges": lambda: relocs.read_only_ranges((), elf_records.parse_elf(_HEAVY), stop_now),
         "symbols_by_section": lambda: elf_records.symbols_by_section(elf_records.parse_elf(_HEAVY), stop_now),
         "names_at": lambda: elf_records.names_at(elf_records.symbols_by_section(elf_records.parse_elf(_HEAVY)),
                                                  stop_now),
         "restore_original": lambda: relocs.restore_original(bytes(8), record, stop_now)}[name]()


def test_the_symbol_index_is_memoized_per_elf_file():
    """The analysis, the join and the read-only ranges share one symbol index per ELF file: a second request
    does no work (it does not even poll), and a cancelled build stores nothing."""
    elf = elf_records.parse_elf(_HEAVY)
    with pytest.raises(AnalysisCancelled):
        elf_records.symbols_by_section(elf, lambda: True)
    first = elf_records.symbols_by_section(elf)
    assert elf_records.symbols_by_section(elf, lambda: True) is first  # memoized: no rework, no poll
    assert elf_records.parse_elf(_HEAVY) == elf  # the memo is not part of the file's value


def test_an_oversized_record_is_never_copied_in_full(monkeypatch):
    """The record conversion takes at most one entry more than the cap from the stored list (islice), polls,
    and says "at least"."""
    monkeypatch.setattr(relocs, "MAX_RECORDED_PATCHES", 3)
    taken = []

    class Huge:
        def __iter__(self):
            for index in range(10_000_000):
                taken.append(index)
                yield [index, "00", "01"]

    data, problems = relocs.restore_original(bytes(8), {"version": 1, "patches": Huge()})
    assert len(taken) == 4 and data == bytes([0, 0, 0, 0, 0, 0, 0, 0])
    assert any("at least 4" in text for text in problems), problems
    with pytest.raises(AnalysisCancelled):
        relocs.restore_original(bytes(8), {"version": 1, "patches": Huge()}, lambda: True)


def test_the_lifting_path_passes_the_abort_flag_to_the_record_restore(archs, monkeypatch):
    """The patch-record restore of the lifting path (no task flag) polls Binary Ninja's abort flag."""
    view = _view(archs)
    adapter.annotate(view, adapter.AnnotateOptions())  # stores a patch record
    seen = []
    real = relocs.restore_original

    def spy(data, record, cancelled=None):
        seen.append(cancelled)
        return real(data, record, cancelled)

    monkeypatch.setattr(adapter.relocs, "restore_original", spy)
    view.analysis_aborted = True
    assert adapter.relocated_call_targets(view).unknown
    assert seen and seen[0] is not None and seen[0]() is True
    assert adapter._cache_key(view) in adapter._ABORTED


# graceful per-element degradation


def _breaker(step: str, monkeypatch):
    """Make one registration step raise for the little-endian architecture only."""
    def only_le(original):
        def broken(self, *args, **kwargs):
            if getattr(getattr(self, "arch", self), "name", None) == adapter.ARCH_LE or \
                    any(getattr(a, "name", None) == adapter.ARCH_LE for a in args):
                raise RuntimeError(f"{step} broke")
            return original(self, *args, **kwargs)
        return broken

    if step == "architecture":
        real = adapter.EbpfArchitecture.register.__func__
        monkeypatch.setattr(adapter.EbpfArchitecture, "register",
                            classmethod(lambda cls: (_ for _ in ()).throw(RuntimeError("architecture broke"))
                                        if cls.name == adapter.ARCH_LE else real(cls)))
    elif step == "convention":
        monkeypatch.setattr(bn.Architecture, "register_calling_convention",
                            only_le(bn.Architecture.register_calling_convention))
    elif step == "platform":
        monkeypatch.setattr(adapter.EbpfPlatform, "register", only_le(bn.Platform.register))
    elif step == "elf":
        monkeypatch.setattr(bn.BinaryViewType, "register_arch", only_le(bn.BinaryViewType.register_arch))
    else:
        monkeypatch.setattr(bn.BinaryViewType, "register_default_platform",
                            only_le(bn.BinaryViewType.register_default_platform))


@pytest.mark.parametrize("step", ["architecture", "convention", "platform", "elf", "default_platform"])
def test_a_failing_registration_step_skips_only_what_depends_on_it(step, monkeypatch):
    """Fault injection over every registration call: each failure is noted and logged, the other byte order is
    registered in full, and the steps that do not depend on the failed one still run."""
    _breaker(step, monkeypatch)
    state = adapter.register_architectures()
    assert adapter.ARCH_BE in state.architectures and adapter.ARCH_BE in state.platforms
    assert any("broke" in note for note in state.notes), state.notes
    assert any(level == "warn" and "broke" in text for level, text, _g in bn.LOG)
    if step == "architecture":
        assert adapter.ARCH_LE not in state.architectures
    else:
        assert adapter.ARCH_LE in state.architectures
    if step in ("convention", "elf", "default_platform"):
        assert adapter.ARCH_LE in state.platforms
    big = state.architectures[adapter.ARCH_BE]
    assert any(arch is big for _i, _e, arch in bn.BinaryViewType.elf.arch_registrations)
