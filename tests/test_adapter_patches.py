"""The record of relocation patches (so that patched bytes never feed back into the relocations) and the typing of
read-only strings, under both models of a parsed view's writes (fake API)."""

from __future__ import annotations

import types

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf.core import elf_records, isa
from golden_objects import object_bytes
from views import object_view, section_start

#: Whether the views of this test share their bytes with their raw parent (see the ``bytes_model`` fixture).
_WRITE_THROUGH = [False]


@pytest.fixture(autouse=True)
def _fresh_registration(monkeypatch):
    monkeypatch.setattr(adapter, "_STATE", adapter.Registration())
    monkeypatch.setattr(adapter, "_CALL_TARGETS", type(adapter._CALL_TARGETS)())


@pytest.fixture(autouse=True, params=["own-copy", "write-through"])
def bytes_model(request):
    """Each test runs under both models: the view's writes stay in the view, or they reach its raw parent."""
    _WRITE_THROUGH[0] = request.param == "write-through"
    yield request.param
    _WRITE_THROUGH[0] = False


@pytest.fixture
def archs():
    state = adapter.register_architectures()
    return state.architectures[adapter.ARCH_LE], state.architectures[adapter.ARCH_BE]


def _view(archs, name="el_v4"):
    arch = archs[1] if name.startswith("eb") else archs[0]
    platform = adapter.registration().platforms[arch.name]
    return object_view(object_bytes(name), arch=arch, platform=platform, write_through=_WRITE_THROUGH[0])


def _lift_at(arch, view, address: int):
    il = bn.LowLevelILFunction(arch, bn.Function(view, address))
    arch.get_instruction_low_level_il(view.read(address, 16), address, il)
    return il.instructions


def _filter_pid_address(view) -> int:
    elf = elf_records.parse_elf(object_bytes("el_v4"))
    symbol = next(s for s in elf.symbols if s.name == "filter_pid")
    return section_start(view, elf.section(symbol.shndx).name) + symbol.value



def _relocated_lifts(arch, view, sites):
    """The LLIL of every relocated call and LD_IMM64 site of ``sites`` (address -> instructions)."""
    lifted = {}
    for site in sites:
        if site.kind in ("call", "map", "data", "func_addr"):  # an extern call becomes a kfunc stub call
            address = section_start(view, site.section_name) + site.offset
            lifted[address] = _lift_at(arch, view, address)
    return lifted


@pytest.mark.parametrize("name", ["el_v4", "eb_v4"])
def test_patched_bytes_never_feed_back_into_the_relocations(archs, name):
    """The pass writes relocated values into the view; when those writes reach the bytes the plugin reads the file
    from (the ``write-through`` model), the lifter, a second pass and the report must still join the relocations
    against the file's original bytes: every relocated call and load lifts to the same target after the pass,
    and a second pass plans nothing new and changes no byte."""
    view = _view(archs, name)
    arch = archs[1] if name.startswith("eb") else archs[0]
    first = adapter.annotate(view, adapter.AnnotateOptions(), apply=False).sites
    before = _relocated_lifts(arch, view, first)
    assert before and any(lifted[0][0] == "call" for lifted in before.values())
    assert not any(lifted == [("call", ("const_pointer", 8, isa.UNRESOLVED_CALL))]
                   for address, lifted in before.items()
                   if any(s.kind == "call" and section_start(view, s.section_name) + s.offset == address
                          for s in first))
    applied = adapter.annotate(view, adapter.AnnotateOptions())
    assert applied.summary.patches_applied > 0 and applied.sites == first
    raw = bytes(view.parent_view.read(0, view.parent_view.length))
    assert (raw != object_bytes(name)) == _WRITE_THROUGH[0]  # the model under test really is in force
    assert adapter.read_object_bytes(view) == object_bytes(name)
    assert _relocated_lifts(arch, view, first) == before
    patched = bytes(view._data)
    again = adapter.annotate(view, adapter.AnnotateOptions())
    assert again.sites == first and again.summary.patches_applied == 0 and not again.summary.skipped
    assert bytes(view._data) == patched != object_bytes(name)
    assert bytes(view.parent_view.read(0, view.parent_view.length)) == raw
    assert adapter.annotate(view, adapter.AnnotateOptions(), apply=False).sites == first
    adapter.forget_relocated_targets(view)
    assert _relocated_lifts(arch, view, first) == before


def test_the_patch_record_lists_the_patches_the_view_holds(archs):
    view = _view(archs)
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    record = view.query_metadata(adapter.PATCH_RECORD_KEY)
    assert record["version"] == 1 and len(record["patches"]) == summary.patches_applied > 0
    data = object_bytes("el_v4")
    for offset, original, _patched in record["patches"]:
        assert data[offset:offset + len(bytes.fromhex(original))] == bytes.fromhex(original)
    adapter.annotate(view, adapter.AnnotateOptions())
    assert view.query_metadata(adapter.PATCH_RECORD_KEY) == record  # a second pass records the same patches


def test_without_a_stored_record_the_patches_are_written_back(archs):
    """Fault injection: Binary Ninja refuses only the record of applied patches.  The pass then writes its patches
    back (a later read would take the patched values for addends), says so in the report and the log, and every
    relocated call and load still lifts to its target."""
    view = _view(archs)
    arch = archs[0]
    sites = adapter.annotate(view, adapter.AnnotateOptions(), apply=False).sites
    before = _relocated_lifts(arch, view, sites)
    original = view.store_metadata

    def refuse_record(key, value, *args, **kwargs):
        if key == adapter.PATCH_RECORD_KEY:
            raise RuntimeError("metadata refused")
        return original(key, value, *args, **kwargs)

    view.store_metadata = refuse_record
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert summary.patches_applied == 0 and view.undo_groups == 1 and view.reverted == 0
    assert bytes(view._data) == object_bytes("el_v4")
    assert any("could not be recorded" in note and "written back" in note for note in summary.notes)
    assert any(what.startswith("recording the applied relocations") for _w, what in summary.failed)
    assert any(level == "warn" and "could not be recorded" in text for level, text, _l in bn.LOG)
    assert view.query_metadata(adapter.METADATA_KEY)["changes"]["patches_applied"] == 0
    adapter.forget_relocated_targets(view)
    assert _relocated_lifts(arch, view, sites) == before


def test_a_failing_write_back_is_listed(archs):
    """Neither the record nor the write-back is accepted: each refused write-back is a listed failure, the patches
    stay counted, and the note says how many stay patched."""
    view = _view(archs)
    original_write = view.write
    view.store_metadata = lambda key, value, *a, **k: (_ for _ in ()).throw(RuntimeError("no metadata"))
    writes = []

    def write(address, data, *args, **kwargs):
        writes.append(address)
        if len(writes) > 3:  # three patches go in; every later write (patch or write-back) is refused
            return 0
        return original_write(address, data, *args, **kwargs)

    view.write = write
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert summary.patches_applied == 3
    assert sum(what == "writing back the original bytes: the view refused the write"
               for _w, what in summary.failed) == 3
    assert any("0 of the 3 patches" in note and "at least 3 stay patched" in note for note in summary.notes)


def test_an_unreadable_or_stale_patch_record_is_reported(archs):
    view = _view(archs)
    view.store_metadata(adapter.PATCH_RECORD_KEY, {"version": 99, "patches": []})
    result = adapter.annotate(view, adapter.AnnotateOptions(), apply=False)
    assert any("record of applied relocation patches is not readable" in n for n in result.summary.notes)
    assert any("record of applied relocation patches is not readable" in n for n in result.warnings)
    bn.LOG.clear()
    adapter.read_object_bytes(view)  # no problems list: logged at warning level
    assert any(level == "warn" and "not readable" in text for level, text, _l in bn.LOG)
    data = object_bytes("el_v4")
    view.store_metadata(adapter.PATCH_RECORD_KEY, {"version": 1, "patches": [
        [0x40, data[0x40:0x44].hex(), "00000000"], ["x", "", ""], [0x50, "ff", "ee"]]})
    notes = adapter.BoundedNotes()
    assert adapter.read_object_bytes(view, notes) == data
    assert sum("malformed" in text for text in notes.items) == 1
    assert sum("changed after a relocation patch" in text for text in notes.items) == 1

    def broken(key):
        raise RuntimeError("closing")

    view.query_metadata = broken
    notes = adapter.BoundedNotes()
    assert adapter.read_object_bytes(view, notes) == data
    assert any("could not be read (closing)" in text for text in notes.items)
    nameless = types.SimpleNamespace(file=None, parent_view=None, length=3, start=0, read=lambda a, n: b"abc")
    assert adapter.read_object_bytes(nameless) == b"abc"  # no metadata API at all: the bytes as they are


def test_a_printk_format_string_stays_a_string(archs):
    """`static const char fmt[] = "pid %d\\n"` is 8 bytes of .rodata that an LD_IMM64 points at: it is typed a
    volatile char array (still a string), not a volatile 64-bit integer; a scalar global stays an integer."""
    view = _view(archs)
    elf = elf_records.parse_elf(object_bytes("el_v4"))
    fmt = next(s for s in elf.symbols if s.size and section_start(view, elf.section(s.shndx).name) + s.value
               and bytes(view.read(section_start(view, elf.section(s.shndx).name) + s.value, s.size)) ==
               b"pid %d\n\x00")
    address = section_start(view, elf.section(fmt.shndx).name) + fmt.value
    adapter.mark_read_only_data_of_view(view)
    assert str(view.data_vars[address]) == "volatile char[0x8]" and view.get_data_var_at(address).auto_discovered
    adapter.annotate(view, adapter.AnnotateOptions())
    assert str(view.data_vars[address]) == "volatile char[0x8]"
    assert str(view.data_vars[_filter_pid_address(view)]) == "volatile uint32_t"
    assert str(adapter._volatile_type(8, "string")) == "volatile char[0x8]"
    assert str(adapter._volatile_type(8)) == "volatile uint64_t"
    unreadable = _view(archs)
    unreadable.read = lambda address, length: (_ for _ in ()).throw(RuntimeError("gone"))
    assert adapter._read_quietly(unreadable, address, 8) == b""


def _rodata_view(archs, symbol_bytes):
    """An el_v4 view whose read-only globals hold ``symbol_bytes`` (symbol size -> bytes), with the address of
    each changed global."""
    data = bytearray(object_bytes("el_v4"))
    elf = elf_records.parse_elf(bytes(data))
    changed = {}
    for symbol in elf.symbols:
        section = elf.section(symbol.shndx) if symbol.shndx else None
        if symbol.size in symbol_bytes and section is not None and section.name.startswith(".rodata"):
            at = section.offset + symbol.value
            data[at:at + symbol.size] = symbol_bytes[symbol.size]
            changed[symbol.size] = (section.name, symbol.value)
    assert set(changed) == set(symbol_bytes), changed
    arch = archs[0]
    platform = adapter.registration().platforms[arch.name]
    view = object_view(bytes(data), arch=arch, platform=platform, write_through=_WRITE_THROUGH[0])
    return view, {size: section_start(view, name) + value for size, (name, value) in changed.items()}


@pytest.mark.parametrize("loader_volatile", [False, True])
@pytest.mark.parametrize("annotate", [False, True])
def test_an_exact_string_under_a_loader_integer_becomes_a_char_array(archs, annotate, loader_volatile):
    """Real Binary Ninja: the ELF loader types an 8-byte `.rodata` symbol holding `"cls=%d\\n\\0"` (bytes
    636c733d25640a00) as `uint64_t` from its size alone, and the read-only pass used to keep that type and only
    add `volatile` (`uint64_t volatile`).  An automatic plain integer exactly as wide as a global whose bytes are
    an exact string (printable characters up to one final NUL) is now redefined as a `volatile char` array, at
    8 bytes and at 4 (`"abc\\0"`), on open and by the annotation, and also where an earlier pass left it a
    volatile integer; the pass stays idempotent."""
    view, at = _rodata_view(archs, {8: b"cls=%d\n\x00", 4: b"abc\x00"})
    for size, address in at.items():
        loader = bn.Type.int(size, False)
        view.define_auto_data_var_for_test(address, adapter._with_volatile(loader) if loader_volatile else loader)
    if annotate:
        adapter.annotate(view, adapter.AnnotateOptions())
    else:
        assert adapter.mark_read_only_data_of_view(view).read_only_marked >= 2
        assert adapter.mark_read_only_data_of_view(view).read_only_marked == 0  # nothing new the second time
    assert str(view.data_vars[at[8]]) == "volatile char[0x8]"
    assert str(view.data_vars[at[4]]) == "volatile char[0x4]"
    assert view.get_data_var_at(at[8]).auto_discovered is (not annotate)


def test_a_loader_integer_that_is_not_an_exact_string_keeps_its_type(archs):
    """The exception is narrow: NUL padding after the characters (`"90\\0\\0"`, the integer 12345), a user's
    integer over an exact string, or a loader integer of another width keep their own type (gaining only
    `volatile`, or kept for the user)."""
    view, at = _rodata_view(archs, {8: b"ab\x00\x00\x00\x00\x00\x00", 4: b"90\x00\x00"})
    view.define_auto_data_var_for_test(at[8], bn.Type.int(8, False))
    view.define_auto_data_var_for_test(at[4], bn.Type.int(4, True))
    adapter.mark_read_only_data_of_view(view)
    assert str(view.data_vars[at[8]]) == "volatile uint64_t"
    assert str(view.data_vars[at[4]]) == "volatile int32_t"
    user, at = _rodata_view(archs, {8: b"cls=%d\n\x00", 4: b"abc\x00"})
    user.define_user_data_var(at[8], bn.Type.int(8, False))
    user.define_auto_data_var_for_test(at[4], bn.Type.int(2, False))  # narrower than the global
    adapter.mark_read_only_data_of_view(user)
    assert str(user.data_vars[at[8]]) == "uint64_t"  # the user's type is kept
    assert str(user.data_vars[at[4]]) == "volatile uint16_t"
    assert adapter.read_only_type_decision(None, 8, lambda: b"cls=%d\n\x00")[0] == "define"
