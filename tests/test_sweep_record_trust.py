"""Invariants of the full-sweep findings about the record of applied patches and read-only ranges (fake API).

* Fact provenance: bytes read back through the record of applied patches are the file's own bytes for certain,
  or they carry a ``doubt`` (:func:`relocs.restore_original` is the one place that decides it, and
  :func:`relocs.join` the one place that reads it): then no value computed from instruction bytes (a call's
  immediate, a REL addend) is lifted, reported, annotated or patched as a fact.  Asserted for every way the record
  can fail (unreadable, another version, a corrupt shape, a failed query, malformed entries kept, a changed site,
  entries past the cap, a failed write-back), and as a property: no confident site of doubtful bytes changes when
  the relocated instructions' immediates change.
* Bounded, cancellable, at-least-N, graceful: a read-only range that no symbol covers is walked past the
  variables inside it (each made volatile or kept and noted, each gap marked), at most ``MAX_VARS_PER_RANGE``
  steps ("at least N" past that), polling cancellation; a failing step is listed and ends only that walk.
"""

from __future__ import annotations

import random

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf import bn_build
from arch_linux_ebpf.core import elf_records, isa, relocs, report
from arch_linux_ebpf.core.errors import AnalysisCancelled, BoundedNotes
from asm import call_local, exit_insn, insn, ld_imm64, mov64_imm
from elfgen import ElfBuilder
from golden_objects import NAMES, object_bytes
from views import object_view, section_start


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(adapter, "_STATE", adapter.Registration())
    monkeypatch.setattr(adapter, "_CALL_TARGETS", type(adapter._CALL_TARGETS)())
    monkeypatch.setattr(adapter, "_ABORTED", type(adapter._ABORTED)())
    monkeypatch.setattr(adapter, "_FAILED", type(adapter._FAILED)())
    monkeypatch.setattr(adapter, "_UNRECORDED", type(adapter._UNRECORDED)())


@pytest.fixture
def archs():
    state = adapter.register_architectures()
    return state.architectures[adapter.ARCH_LE], state.architectures[adapter.ARCH_BE]


def _same_section_call() -> bytes:
    """The inspector's repro: ``f`` in .text calls ``g`` (.text+0x20) through an R_BPF_64_32 against the .text
    section symbol (imm 3: 0 + (3 + 1) * 8), plus an xdp program.  Once patched, the immediate is PC-relative (2),
    which read as an addend would give .text+0x18: a wrong target inside the section."""
    builder = ElfBuilder()
    builder.section(".text", mov64_imm(0, 0) + call_local(3) + exit_insn() + exit_insn() + mov64_imm(0, 1) +
                    exit_insn())
    builder.section("xdp", mov64_imm(0, 2) + exit_insn())
    section_symbol = builder.symbol(".text", ".text", 0, 0, type=3, bind=0)
    builder.symbol("f", ".text", 0, 0x20, type=2)
    builder.symbol("g", ".text", 0x20, 0x10, type=2)
    builder.symbol("prog", "xdp", 0, 0x10, type=2)
    builder.rel(".text", 8, relocs.R_BPF_64_32, section_symbol)
    return builder.build().data


def _patched_view(archs, data: bytes = None):
    arch = archs[0]
    view = object_view(data or _same_section_call(), arch=arch, platform=adapter.registration().platforms[arch.name],
                       write_through=True)
    return view


def _call_site(view) -> int:
    return section_start(view, ".text") + 8


def _break_record(view, how: str) -> None:
    """Make the record of applied patches unusable in one of the ways the inspector listed."""
    if how == "query_raises":
        real = view.query_metadata

        def broken(key):
            if key == adapter.PATCH_RECORD_KEY:
                raise RuntimeError("closing")
            return real(key)
        view.query_metadata = broken
    elif how == "version":
        view.store_metadata(adapter.PATCH_RECORD_KEY, {"version": 7})
    elif how == "junk":
        view.store_metadata(adapter.PATCH_RECORD_KEY, "junk")
    elif how == "malformed_kept":
        record = dict(view.query_metadata(adapter.PATCH_RECORD_KEY))
        view.store_metadata(adapter.PATCH_RECORD_KEY, dict(record, patches=list(record["patches"]) + [["x", "", ""]]))
    elif how == "incomplete":
        record = dict(view.query_metadata(adapter.PATCH_RECORD_KEY))
        view.store_metadata(adapter.PATCH_RECORD_KEY, dict(record, patches=[], incomplete=1))
    elif how == "changed_site":
        record = view.query_metadata(adapter.PATCH_RECORD_KEY)
        offset, original, _patched = record["patches"][0]
        view.parent_view.write(offset + 4, b"\x05")  # the user's edit of the patched call: neither patch nor file
    else:  # pragma: no cover - a test typo
        raise AssertionError(how)


_BROKEN = ["version", "junk", "query_raises", "malformed_kept", "incomplete", "changed_site"]


def test_a_clean_record_gives_the_true_target(archs):
    view = _patched_view(archs)
    site = _call_site(view)
    assert adapter.relocated_call_targets(view)[site] == section_start(view, ".text") + 0x20
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert summary.patches_applied >= 1 and bytes(view.parent_view.read(0, 4)) == b"\x7fELF"
    adapter.forget_relocated_targets(view)
    assert adapter.relocated_call_targets(view)[site] == section_start(view, ".text") + 0x20
    assert not relocs.bytes_doubt(adapter.read_object_bytes(view))


@pytest.mark.parametrize("how", _BROKEN)
def test_a_patched_call_is_never_read_back_as_a_fact(archs, how):
    """The inspector's repro and its siblings: once the record cannot vouch for the bytes, the lifter's target of
    the patched call is unresolved (never .text+0x18), and a second Annotate stores no wrong target and adds no
    second, wrong comment."""
    view = _patched_view(archs)
    site, text = _call_site(view), section_start(view, ".text")
    adapter.annotate(view, adapter.AnnotateOptions())
    _break_record(view, how)
    adapter.forget_relocated_targets(view)
    targets = adapter.relocated_call_targets(view)
    assert targets[site] == isa.UNRESOLVED_CALL and targets[site] != text + 0x18
    data = adapter.read_object_bytes(view, BoundedNotes())
    assert relocs.bytes_doubt(data)
    second = adapter.annotate(view, adapter.AnnotateOptions())
    call = next(s for s in second.sites if s.offset == 8)
    assert call.kind == "other" and call.note == relocs.UNTRUSTED_BYTES_NOTE and call.target_offset is None
    assert ".text+0x18" not in view.get_comment_at(site)
    stored = view.query_metadata(adapter.METADATA_KEY)
    assert all(".text+0x18" not in entry["target"] for entry in stored["relocations"])
    assert any("left unresolved" in w and "may still hold a patch" in w for w in second.warnings)
    markdown = report.markdown_report("t", "s", second.info, second.sites, second.others, second.summary)
    assert "take their value from instruction bytes" in markdown and ".text+0x18" not in markdown
    assert second.summary.patches_applied == 0
    assert any(relocs.UNTRUSTED_BYTES_NOTE in why or "not readable and is kept" in why
               for _w, why in second.summary.skipped)


def test_a_failed_write_back_distrusts_the_bytes_in_this_session(archs):
    """Neither the record nor the write-back is accepted: the patch stays without any record, so this session's
    later reads distrust the bytes (the in-memory note) and the lifter's target is unresolved."""
    view = _patched_view(archs)
    site = _call_site(view)
    stores = []
    real_store = view.store_metadata

    def refuse(key, value, *args, **kwargs):
        stores.append(key)
        if key == adapter.PATCH_RECORD_KEY:
            raise RuntimeError("no metadata")
        return real_store(key, value, *args, **kwargs)

    view.store_metadata = refuse
    real_write = view.write
    writes = []

    def write(address, data, *args, **kwargs):
        writes.append(address)
        return 0 if len(writes) > 1 else real_write(address, data, *args, **kwargs)  # the write-back is refused

    view.write = write
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert summary.patches_applied == 1
    assert any("at least 1 stay patched" in note for note in summary.notes)
    assert any(what.startswith("marking the record") for _w, what in summary.failed)  # tried, refused
    assert adapter._unrecorded_patches(view) == 1
    adapter.forget_relocated_targets(view)
    assert adapter.relocated_call_targets(view)[site] == isa.UNRESOLVED_CALL
    notes = BoundedNotes()
    assert "could neither record nor write back" in relocs.bytes_doubt(adapter.read_object_bytes(view, notes))
    assert any("left unresolved" in text for text in notes.items)
    other = _patched_view(archs)
    assert adapter._unrecorded_patches(other) == 0  # another view is not affected


def test_a_failed_write_back_marks_a_storable_record_incomplete(archs):
    """When only the full record is refused, the pass still marks the stored record incomplete, so a later session
    (no in-memory note) distrusts the bytes too."""
    view = _patched_view(archs)
    real_store = view.store_metadata

    def refuse_full(key, value, *args, **kwargs):
        if key == adapter.PATCH_RECORD_KEY and value.get("patches"):
            raise RuntimeError("too big")
        return real_store(key, value, *args, **kwargs)

    view.store_metadata = refuse_full
    real_write = view.write
    writes = []
    view.write = lambda a, d, *x, **k: writes.append(a) or (0 if len(writes) > 1 else real_write(a, d, *x, **k))
    adapter.annotate(view, adapter.AnnotateOptions())
    assert view.query_metadata(adapter.PATCH_RECORD_KEY) == {"version": 1, "patches": [], "incomplete": 1}
    adapter._UNRECORDED.clear()  # a later session
    adapter.forget_relocated_targets(view)
    assert adapter.relocated_call_targets(view)[_call_site(view)] == isa.UNRESOLVED_CALL


def test_entries_past_the_record_cap_mark_it_incomplete(archs, monkeypatch):
    """Patches beyond ``MAX_RECORDED_PATCHES`` are counted as ``incomplete`` in the stored record, and later reads
    leave every value taken from instruction bytes unresolved."""
    monkeypatch.setattr(relocs, "MAX_RECORDED_PATCHES", 0)
    view = _patched_view(archs)
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert any("at least 1 applied relocation patches are not in the stored record" in n for n in summary.notes)
    assert view.query_metadata(adapter.PATCH_RECORD_KEY)["incomplete"] >= 1
    adapter.forget_relocated_targets(view)
    assert adapter.relocated_call_targets(view)[_call_site(view)] == isa.UNRESOLVED_CALL


# core: the one decision and the one rule


def _good_record(data: bytes):
    return {"version": 1, "patches": [[0, data[0:4].hex(), "00000000"]]}


@pytest.mark.parametrize("record,doubted", [
    (None, False), ("good", False), (relocs.UNREADABLE_RECORD, True), ({"version": 2}, True), ("junk", True),
    ({"version": 1, "patches": [["x", "", ""]]}, True), ({"version": 1, "patches": [], "incomplete": 2}, True),
    ({"version": 1, "patches": [], "incomplete": -1}, True), ({"version": 1, "patches": [], "incomplete": True}, True),
    ("changed", True),
])
def test_restore_original_decides_whether_the_bytes_are_certain(record, doubted):
    data = object_bytes("el_v4")
    if record == "good":
        record = _good_record(data)
    elif record == "changed":
        record = {"version": 1, "patches": [[0, "00000000", "11111111"]]}  # neither original nor patch at 0
    restored, notes = relocs.restore_original(data, record)
    assert isinstance(restored, relocs.ObjectData) and bytes(restored) == data
    assert bool(relocs.bytes_doubt(restored)) == doubted
    assert bool(notes) == (doubted and record is not relocs.UNREADABLE_RECORD)  # the caller notes a failed query


def test_the_incomplete_count_round_trips_through_a_merge():
    record, dropped = relocs.merge_patch_record(None, [(0, b"\x01", b"\x02")], unrecorded=2)
    assert dropped == 0 and record["incomplete"] == 2
    again, _dropped = relocs.merge_patch_record(record, [(8, b"\x03", b"\x04")])
    assert again["incomplete"] == 2 and relocs.read_patch_record(again).incomplete == 2
    clean, _dropped = relocs.merge_patch_record(None, [(0, b"\x01", b"\x02")])
    assert "incomplete" not in clean and not relocs.read_patch_record(clean).doubt()
    assert relocs.bytes_doubt(b"plain") == "" and relocs.bytes_doubt(relocs.ObjectData(b"x", "why")) == "why"


def _relocated_immediates(data: bytes, elf, rng: random.Random) -> bytes:
    """``data`` with the immediate of every relocated instruction (and an LD_IMM64's second half) replaced by a
    random value: what an earlier pass's patches could have left there."""
    buffer = bytearray(data)
    order = "big" if elf.big_endian else "little"
    for reloc in elf.relocations:
        section = elf.section(reloc.section)
        if section is None or not section.executable or not section.has_file_data:
            continue
        at = section.offset + reloc.offset
        for imm in (at + 4, at + 12):
            if imm + 4 <= section.offset + section.size:
                buffer[imm:imm + 4] = rng.getrandbits(32).to_bytes(4, order)
    return bytes(buffer)


@pytest.mark.parametrize("name", NAMES)
def test_no_confident_site_of_doubtful_bytes_depends_on_the_bytes(name):
    """Property (fact provenance): with doubtful bytes, every site that still has a target is the same site the
    clean bytes give, and stays the same whatever the relocated instructions' immediates hold; no call site keeps
    a target at all."""
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    clean = {(s.section_index, s.offset): s for s in relocs.join(data, elf)[0]}
    rng = random.Random(name)
    seen = None
    for _round in range(8):
        mutated = relocs.ObjectData(_relocated_immediates(data, elf, rng), "a test's doubt")
        sites, _others, warnings = relocs.join(mutated, elf_records.parse_elf(mutated))
        confident = {(s.section_index, s.offset): s for s in sites if s.target_offset is not None}
        assert all(s.kind != "call" for s in sites)
        for key, site in confident.items():
            assert site == clean[key], (key, site, clean[key])
        assert seen is None or confident == seen
        seen = confident
        untrusted = sum(s.note == relocs.UNTRUSTED_BYTES_NOTE for s in sites)
        assert untrusted == 0 or any(f"{untrusted} relocations take their value" in w for w in warnings)
        patched = relocs.plan_patches(mutated, elf, sites, lambda index: 0x1000 * index, {})
        assert not any(p.site.note == relocs.UNTRUSTED_BYTES_NOTE for p in patched[0])


# read-only ranges past a variable


def _stripped_rodata() -> bytes:
    """An xdp LD_IMM64 against the .rodata section symbol (offset 0, no sized symbol), .rodata 32 bytes."""
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + exit_insn())
    builder.section(".rodata", bytes(range(32)), flags=2)
    section_symbol = builder.symbol(".rodata", ".rodata", 0, 0, type=3, bind=0)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, section_symbol, 0)
    return builder.build().data


def _rodata_view(archs):
    arch = archs[0]
    view = object_view(_stripped_rodata(), arch=arch, platform=adapter.registration().platforms[arch.name])
    return view, section_start(view, ".rodata")


@pytest.mark.parametrize("user_pass", [True, False])
def test_an_automatic_variable_inside_an_uncovered_range_is_made_volatile(archs, user_pass):
    """The inspector's repro: an automatic variable at .rodata+4 (made by analysis) no longer cuts the range off
    silently; it gets ``volatile`` on its own type, the bytes after it are marked, and a note counts it."""
    view, ro = _rodata_view(archs)
    view.define_data_var(ro + 4, bn.Type.int(4, False))
    if user_pass:
        summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    else:
        summary = adapter.mark_read_only_data_of_view(view)
    first, inside = view.get_data_var_at(ro), view.get_data_var_at(ro + 4)
    assert first.type.width == 4 and first.type.volatile
    assert inside.type.volatile and inside.type.width == 4
    rest = view.get_data_var_at(ro + 8)
    assert rest is not None and rest.type.volatile and rest.type.width == 0x18
    assert any("1 data variables lie inside read-only ranges that no symbol covers" in n for n in summary.notes)
    assert any(level == "warn" and "lie inside read-only ranges" in text for level, text, _l in bn.LOG)


def test_a_user_variable_inside_an_uncovered_range_is_kept_and_the_rest_marked(archs):
    view, ro = _rodata_view(archs)
    mine = bn.Type.int(4, False)
    view.define_user_data_var(ro + 8, mine)
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert view.data_vars[ro + 8] is mine
    assert view.get_data_var_at(ro).type.width == 8 and view.get_data_var_at(ro + 12).type.volatile
    assert any("keep a type the user set" in n for n in summary.notes)


def test_the_walk_is_capped_with_at_least_n(archs, monkeypatch):
    monkeypatch.setattr(bn_build, "MAX_VARS_PER_RANGE", 2)
    view, ro = _rodata_view(archs)
    for offset in (4, 12, 20, 28):
        view.define_data_var(ro + offset, bn.Type.int(2, False))
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert any(n.startswith("at least 1 read-only ranges that no symbol covers hold more than 2") for n in
               summary.notes)
    assert not view.get_data_var_at(ro + 20).type.volatile  # past the cap: not marked, and said so


def test_the_walk_polls_cancellation(archs):
    view, ro = _rodata_view(archs)
    view.define_data_var(ro + 4, bn.Type.int(4, False))
    polls = []

    def cancelled() -> bool:
        polls.append(1)
        return len(polls) > 1  # the range loop polls first, the walk next

    summary = report.ApplySummary(report_only=False)
    with pytest.raises(AnalysisCancelled):
        adapter._mark_read_only_data(view, ((ro, 32),), summary, cancelled, adapter._Changes(summary, "t"), True)
    assert len(polls) == 2


@pytest.mark.parametrize("method", ["get_data_var_at", "get_next_data_var_after", "define_user_data_var"])
def test_a_failing_step_of_the_walk_ends_only_that_walk(archs, method):
    """Fault injection inside the walk: the step whose view call raises is a listed failure, the walk of that
    range stops (counted in a note), and the pass completes as one undo step."""
    view, ro = _rodata_view(archs)
    view.define_data_var(ro + 4, bn.Type.int(4, False))
    real = getattr(view, method)
    calls = []
    fail_at = {"get_data_var_at": 2, "get_next_data_var_after": 2, "define_user_data_var": 2}[method]

    def broken(*args, **kwargs):
        calls.append(args)
        if len(calls) == fail_at:
            raise RuntimeError(f"{method} broke")
        return real(*args, **kwargs)

    setattr(view, method, broken)
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert view.undo_groups == 1 and view.reverted == 0
    assert any(f"{method} broke" in why for _w, why in summary.failed)
    assert any("1 read-only ranges that no symbol covers could not be walked to their end" in n
               for n in summary.notes)
    assert view.get_data_var_at(ro).type.volatile  # the part before the failing step is marked


def test_a_variable_of_unreadable_extent_stops_the_walk(archs):
    view, ro = _rodata_view(archs)
    view.define_data_var(ro + 4, bn.Type.int(4, False))
    real = view.get_data_var_at

    def opaque(address):
        found = real(address)
        if address == ro + 4 and found is not None:
            return type("Var", (), {"type": None, "auto_discovered": True, "address": address})()
        return found

    view.get_data_var_at = opaque
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert any("extent of a data variable inside the range" in why for _w, why in summary.failed)
    assert any("1 read-only ranges that no symbol covers could not be walked" in n for n in summary.notes)


def test_untouched_instructions_lift_as_before(archs):
    """No collateral: an object never annotated (plain bytes, no record) keeps every relocated target."""
    view = _patched_view(archs)
    assert adapter.relocated_call_targets(view)[_call_site(view)] == section_start(view, ".text") + 0x20
    assert insn(0x95) == exit_insn()


# centralization


def _calls_by_function(path) -> dict:
    """``{function name: {called attribute or name}}`` of a source file."""
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            names = set()
            for call in ast.walk(node):
                if isinstance(call, ast.Call):
                    func = call.func
                    if isinstance(func, ast.Attribute):
                        owner = getattr(func.value, "id", "")
                        names.add(f"{owner}.{func.attr}" if owner == "relocs" else func.attr)
                    else:
                        names.add(getattr(func, "id", ""))
            found[node.name] = names
    return found


def test_object_bytes_are_read_and_trusted_in_one_place():
    """Invariant (centralization): the bytes every relocation join reads come from the one reader
    (``read_object_bytes``, which alone restores the recorded patches and attaches the doubt), and the doubt is
    decided by ``restore_original`` alone."""
    import pathlib
    package = pathlib.Path(adapter.__file__).parent
    for name in ("bn_adapter.py", "bn_build.py", "plugin.py"):
        for function, calls in _calls_by_function(package / name).items():
            if "relocs.join" in calls:
                assert "read_object_bytes" in calls, (name, function)
            if "relocs.restore_original" in calls:
                assert (name, function) == ("bn_adapter.py", "read_object_bytes")
            assert "relocs.ObjectData" not in calls or (name, function) == ("bn_adapter.py", "read_object_bytes")
    core = _calls_by_function(package / "core" / "relocs.py")
    assert [f for f, calls in core.items() if "ObjectData" in calls] == ["restore_original"]
    assert [f for f, calls in core.items() if "bytes_doubt" in calls] == ["join"]
