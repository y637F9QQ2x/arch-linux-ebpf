"""Fact provenance, bounded passes and per-element degradation of the adapter and the commands (fake API).

* Fact provenance: every lifted value of a relocation-sensitive instruction (local calls, plain and function
  ``LD_IMM64``) is the relocated value or unresolved, never the encoded bytes where a relocation exists or may
  have been lost, also when any view call of the lifting path raises; an export name is never replaced by an alias.
* Bounded and cancellable: the report is rendered once per command, builds only the rows it lists and polls the
  task's flag; the adapter's section and range passes poll.
* Concurrency: the open-time read-only pass and the commands share the one per-view guard.
"""

from __future__ import annotations

import types

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf import plugin
from arch_linux_ebpf.core import elf_records, errors, isa, objfile, relocs, report
from arch_linux_ebpf.core.errors import AnalysisCancelled
from asm import exit_insn, ld_imm64
from elfgen import ElfBuilder
from golden_objects import object_bytes
from test_adapter import _lift_at
from test_core_provenance import _bad_table_object, _func_object
from views import object_view, section_start


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(adapter, "_STATE", adapter.Registration())
    monkeypatch.setattr(adapter, "_CALL_TARGETS", type(adapter._CALL_TARGETS)())
    monkeypatch.setattr(adapter, "_ABORTED", type(adapter._ABORTED)())
    monkeypatch.setattr(adapter, "_FAILED", type(adapter._FAILED)())
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin._RUNNING.clear()
    yield
    plugin._RUNNING.clear()


@pytest.fixture
def archs():
    state = adapter.register_architectures()
    return state.architectures[adapter.ARCH_LE], state.architectures[adapter.ARCH_BE]


def _object_view(archs, data: bytes, big_endian: bool = False, **kwargs):
    arch = archs[1] if big_endian else archs[0]
    return object_view(data, arch=arch, platform=adapter.registration().platforms[arch.name], **kwargs), arch


def _pointer(value: int) -> str:
    return str(("const_pointer", 8, value))


# fact provenance: function references


@pytest.mark.parametrize("write_through", [False, True])
@pytest.mark.parametrize("big_endian", [False, True])
def test_a_relocated_function_reference_lifts_to_its_callback_before_and_after_annotation(archs, big_endian,
                                                                                         write_through):
    """Blocker: ``r2 = func(cb)`` (BPF_PSEUDO_FUNC, as for bpf_loop callbacks) lifts as the address of ``cb``,
    before the annotation and after it patched the instruction; its text shows no wrong code address."""
    view, arch = _object_view(archs, _func_object(4, big_endian), big_endian, write_through=write_through)
    site = section_start(view, "xdp")
    callback = section_start(view, ".text") + 8
    lifted = _lift_at(arch, view, site)
    assert _pointer(callback) in str(lifted) and len(lifted) == 1, lifted
    tokens, length = arch.get_instruction_text(view.read(site, 16), site)
    assert length == 16
    assert not any(t.type == bn.InstructionTextTokenType.CodeRelativeAddressToken for t in tokens), tokens
    result = adapter.annotate(view, adapter.AnnotateOptions())
    assert result.summary.patches_applied == 1 and not result.summary.skipped
    patched = isa.decode(view.read(site, 16), site, big_endian)
    assert (patched.op, patched.target) == ("func", callback)  # the patched bytes mean the same address
    assert _lift_at(arch, view, site) == lifted
    assert callback in view.get_data_refs_from(site)


def test_a_relocation_without_a_usable_target_lifts_as_unimplemented(archs):
    """Major (a): an LD_IMM64 relocated against an SHN_ABS symbol (an ``other`` site) is not ``r1 = 0``."""
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + ld_imm64(1, 8) + exit_insn())
    builder.rel("xdp", 0, relocs.R_BPF_64_64, builder.symbol("abs", 0xFFF1, 0, 0, type=1))
    view, arch = _object_view(archs, builder.build().data)
    xdp = section_start(view, "xdp")
    assert _lift_at(arch, view, xdp) == [("set_reg", 8, "r1", ("unimplemented",))]
    assert _lift_at(arch, view, xdp + 16) == [("set_reg", 8, "r1", ("const", 8, 8))]  # no relocation: a fact


def test_sites_of_a_section_whose_relocations_were_not_read_lift_as_unresolved(archs):
    """Major (c): an ignored relocation table leaves its section's loads and calls unresolved, not read from
    their encoded bytes, and the log says so."""
    view, arch = _object_view(archs, _bad_table_object())
    xdp = section_start(view, "xdp")
    assert _lift_at(arch, view, xdp) == [("set_reg", 8, "r1", ("unimplemented",))]
    assert _lift_at(arch, view, xdp + 16) == [("call", ("const_pointer", 8, isa.UNRESOLVED_CALL))]
    assert any(level == "warn" and "lift as unresolved" in text for level, text, _g in bn.LOG)


def test_a_failing_name_lookup_falls_back_to_the_file_offset(archs):
    """Major (b): a raising ``get_section_by_name`` no longer aborts the lookup before its file-offset fallback;
    the targets stay known (and are cached as such)."""
    view, arch = _object_view(archs, object_bytes("el_v4"))
    reference = adapter.relocated_call_targets(view)
    adapter.forget_relocated_targets(view)
    view.get_section_by_name = lambda name: (_ for _ in ()).throw(RuntimeError("closing"))
    targets = adapter.relocated_call_targets(view)
    assert not targets.unknown and dict(targets) == dict(reference)
    # A section without file data (.bss) has no fallback: loads into it are unresolved, every other one known.
    assert targets.loads.keys() == reference.loads.keys()
    assert all(targets.loads[a] in (value, None) for a, value in reference.loads.items())
    assert sum(value is not None for value in targets.loads.values()) >= 3


def test_a_section_that_cannot_be_placed_makes_the_targets_unknown_and_retried(archs):
    """Major (b): when no lookup can place a section because the view raised, its sites are not "unmapped and
    known": every relocated value is unknown, and the result is not cached (a later lift reads it again)."""
    view, arch = _object_view(archs, object_bytes("el_v4"))
    call = section_start(view, "kprobe/do_sys_open") + 0xF8
    real_name, real_offset = view.get_section_by_name, view.get_address_for_data_offset
    broken = [True]

    def by_name(name):
        if broken[0]:
            raise RuntimeError("closing")
        return real_name(name)

    def by_offset(offset):
        if broken[0]:
            raise RuntimeError("closing")
        return real_offset(offset)

    view.get_section_by_name, view.get_address_for_data_offset = by_name, by_offset
    targets = adapter.relocated_call_targets(view)
    assert targets.unknown and adapter._cache_key(view) not in adapter._CALL_TARGETS
    assert any(level == "warn" and "section mappings could not be read" in text for level, text, _g in bn.LOG)
    broken[0] = False
    assert _lift_at(archs[0], view, call) == [("call", ("const_pointer", 8, section_start(view, ".text") + 0x20))]


_LIFTING_CALLS = ("parent.read", "query_metadata", "get_section_by_name", "get_address_for_data_offset")


@pytest.mark.parametrize("method", _LIFTING_CALLS)
def test_every_view_call_of_the_lifting_path_degrades_to_unresolved_never_to_encoded(archs, method):
    """Fault injection over every view call of the lifting path: whichever raises, every relocated site lifts to
    its correct value or as unresolved, never from its encoded bytes, and no lift raises."""
    reference_view, arch = _object_view(archs, object_bytes("el_v4"))
    sites = adapter.annotate(reference_view, adapter.AnnotateOptions(), apply=False).sites
    addresses = [section_start(reference_view, s.section_name) + s.offset for s in sites
                 if s.kind in ("call", "map", "data", "func_addr", "extern_var")]
    reference = {address: _lift_at(arch, reference_view, address) for address in addresses}
    adapter._CALL_TARGETS.clear()
    view, arch = _object_view(archs, object_bytes("el_v4"))
    owner, name = (view.parent_view, "read") if method == "parent.read" else (view, method)
    setattr(owner, name, lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError(f"{method} broke")))
    unresolved = ([("call", ("const_pointer", 8, isa.UNRESOLVED_CALL))],)
    for address in addresses:
        lifted = _lift_at(arch, view, address)
        assert lifted == reference[address] or lifted in unresolved or "unimplemented" in str(lifted), (
            method, hex(address), lifted, reference[address])


def test_an_alias_name_never_replaces_the_loaders_export_name():
    """Minor: the loader may have named an aliased function after any of its symbols; that name is kept."""
    auto = types.SimpleNamespace(name="second", auto=True)
    assert adapter._may_name(auto, "first", ("second", "third")) is False
    assert adapter._may_name(auto, "first") is True and adapter._may_name(None, "first") is True
    assert adapter._may_name(types.SimpleNamespace(name="x", auto=False), "first") is False
    assert adapter._may_name(types.SimpleNamespace(auto=True), "first") is False  # unreadable name: kept


def test_annotation_keeps_an_alias_symbol_of_the_loader(archs):
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.symbol("first", "xdp", 0, 8)
    builder.symbol("second", "xdp", 0, 8)
    view, _arch = _object_view(archs, builder.build().data)
    xdp = section_start(view, "xdp")
    view.define_auto_symbol_for_test(bn.SymbolType.FunctionSymbol, xdp, "second")
    adapter.annotate(view, adapter.AnnotateOptions())
    assert view.get_symbol_at(xdp).name == "second"


# bounded and cancellable


def _many_sites(count: int):
    return tuple(relocs.RelocSite(1, "xdp", 8 * i, 1, "R_BPF_64_64", 1, f"s{i % 7}", "extern_call" if i % 2 else
                                  "map", target_name=f"t{i}") for i in range(count))


def test_the_report_builds_only_the_listed_rows_and_polls():
    """The Markdown report over more sites than ``POLL_EVERY`` polls periodically, lists ``MAX_ROWS`` rows with
    the total, and stops when cancelled."""
    data = object_bytes("el_v4")
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    sites = _many_sites(3 * errors.POLL_EVERY + 5)
    polls = []
    text = report.markdown_report("t", "s", info, sites, (), report.ApplySummary(),
                                  cancelled=lambda: polls.append(1) and False)
    assert len(polls) >= 3 * 3  # the kinds tally, the externs and the listed rows each poll per POLL_EVERY
    assert f"{len(sites)} code relocations in total; the first {report.MAX_ROWS} are listed" in text
    assert text.count("| R_BPF_64_64 |") == report.MAX_ROWS
    with pytest.raises(AnalysisCancelled, match="writing the report"):
        report.markdown_report("t", "s", info, sites, (), report.ApplySummary(), cancelled=lambda: True)
    rows, total = report._first_rows(range(10_000), lambda item: (item,), None, "x", lambda item: item % 2)
    assert total == 5000 and len(rows) == report.MAX_ROWS


def test_the_command_renders_the_report_once_and_a_cancel_stops_only_the_report(archs, monkeypatch):
    view, _arch = _object_view(archs, object_bytes("el_v4"))
    rendered = []
    real = plugin.markdown_report
    monkeypatch.setattr(plugin, "markdown_report", lambda *a, **k: rendered.append(k) or real(*a, **k))
    monkeypatch.setattr(adapter, "ui_enabled", lambda: True)
    shown = []
    monkeypatch.setattr(adapter, "show_report", lambda bv, title, markdown, plaintext: shown.append(
        (markdown, plaintext)))
    task = plugin.AnnotateTask(view, apply=False)
    task.start()
    assert task.completed and len(rendered) == 1 and shown and shown[0][1] == shown[0][0].replace("`", "")
    task.cancelled = True  # the pass is done: cancelling now stops only the rendering of the report
    assert task._show_safely(task.result, "the report") is False
    assert any(level == "warn" and "showing the report was cancelled" in text for level, text, _g in bn.LOG)
    shown.clear()
    task._report_cancelled(task.result)  # the report of a cancelled pass is still shown in full
    assert shown


def test_the_adapter_section_and_range_passes_poll():
    count = 3 * errors.POLL_EVERY + 1
    polls = []
    stop = lambda: polls.append(1) and False  # noqa: E731
    sections = tuple(types.SimpleNamespace(name=f"s{i}", index=i) for i in range(count))
    adapter.SectionMap(None, types.SimpleNamespace(sections=sections), stop)
    assert len(polls) >= 3
    polls.clear()
    assert adapter._mapped_ranges([(1, 0, 4)] * count, lambda index: 0x100, stop)[0][0] == (0x100, 4)
    assert len(polls) >= 3
    polls.clear()
    assert adapter._read_only_data_sites(_many_sites(count), stop) == 0 and len(polls) >= 3
    with pytest.raises(AnalysisCancelled):
        adapter._mapped_ranges([(1, 0, 4)], lambda index: 0, lambda: True)


# one task per view


def test_the_open_time_pass_never_runs_beside_an_annotation(archs):
    """Minor (concurrency): the read-only pass started on view finalization takes the same per-view guard as
    the commands: it is skipped (and logged) while a command runs, and releases the guard when it ends."""
    view, _arch = _object_view(archs, object_bytes("el_v4"))
    key = plugin._view_key(view)
    plugin._RUNNING.add(key)
    bn.TASKS.clear()
    plugin._on_view_finalized(view)
    assert not any(isinstance(task, plugin.ReadOnlyDataTask) and task.started for task in bn.TASKS)
    assert any(level == "warn" and "another" in text and "task runs on this view" in text
               for level, text, _g in bn.LOG)
    assert not any(isinstance(m, tuple) and "already running" in str(m) for m in getattr(bn, "MESSAGES", ()))
    plugin._RUNNING.discard(key)
    plugin._on_view_finalized(view)
    task = bn.TASKS[-1]
    assert isinstance(task, plugin.ReadOnlyDataTask) and task.finished and task.guard == key
    assert key not in plugin._RUNNING  # released after the run
    started = []

    class Spy(plugin.ReadOnlyDataTask):
        def _run(self):
            started.append(key in plugin._RUNNING)  # holds the guard while it runs

    plugin._launch(view, lambda: Spy(view), quiet=True)
    assert started == [True] and key not in plugin._RUNNING


def test_the_readme_states_the_function_reference_and_unresolved_behaviour():
    import pathlib

    text = (pathlib.Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "BPF_PSEUDO_FUNC" in text and "bpf_loop" in text
    assert "lifted from their encoded bytes" not in text  # the old, wrong promise about partial failures
    assert "lift as unresolved" in text and "one-task-per-view" in text
