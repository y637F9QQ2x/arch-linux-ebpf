"""Relocations joined to instructions, and the patches that apply them to a view."""

from __future__ import annotations

import dataclasses

import pytest

from arch_linux_ebpf.core import elf_records, isa, relocs
from arch_linux_ebpf.core.errors import AnalysisCancelled
from asm import call_local, exit_insn, insn, ld_imm64, mov64_imm
from elfgen import ElfBuilder
from golden_objects import NAMES, object_bytes


def _layout(elf, base=0x1000, align=0x100, skip=()):
    """Section index -> address, the way tests/views.py maps an object."""
    addresses = {}
    cursor = base
    for section in elf.sections:
        if section.flags & elf_records.SHF_ALLOC and section.size and section.name not in skip:
            cursor = (cursor + align - 1) // align * align
            addresses[section.index] = cursor
            cursor += section.size
    return addresses.get


@pytest.mark.parametrize("name", NAMES)
def test_golden_relocation_sites(name):
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    sites, others, warnings = relocs.join(data, elf)
    assert warnings == ()
    by_target = {(s.section_name, s.target_name or s.symbol_name, s.kind) for s in sites}
    assert ("kprobe/do_sys_open", "counts", "map") in by_target
    assert ("kprobe/do_sys_open", "filter_pid", "data") in by_target
    assert ("kprobe/do_sys_open", "fmt", "data") in by_target  # .rodata+4 resolves to the symbol there
    assert ("kprobe/do_sys_open", "mix", "call") in by_target  # static: against .text, imm selects mix
    assert ("kprobe/do_sys_open", "global_helper", "call") in by_target
    assert ("lsm/file_open", "bpf_rcu_read_lock", "extern_call") in by_target
    assert ("fentry/tcp_connect", "mix", "call") in by_target
    assert all(s.kind != "other" for s in sites)
    assert dict(others).get("R_BPF_64_NODYLD32 in .BTF.ext", 0) > 50
    mix = next(s for s in sites if s.target_name == "mix")
    assert elf.section(mix.target_section).name == ".text" and mix.target_offset == 0x20
    assert "R_BPF_64_32: call mix" == mix.comment


@pytest.mark.parametrize("name", NAMES)
def test_golden_patches_reach_their_targets(name):
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    sites, _others, _warnings = relocs.join(data, elf)
    address = _layout(elf)
    slots = relocs.extern_slots(sites)
    assert slots == {"bpf_rcu_read_lock": 1, "bpf_rcu_read_unlock": 2}
    patches, skipped = relocs.plan_patches(data, elf, sites, address, slots)
    assert skipped == ()
    kinds = {p.site.kind for p in patches}
    assert kinds == {"map", "data", "call", "extern_call"}
    for patch in patches:
        site = patch.site
        section = elf.section(patch.section_index)
        assert data[section.offset + patch.offset:][:len(patch.original)] == patch.original
        where = address(patch.section_index) + patch.offset
        decoded = isa.decode(patch.patched, where, elf.big_endian)
        assert decoded.valid
        if site.kind in ("map", "data"):
            assert decoded.op == "imm64" and decoded.imm64 == address(site.target_section) + site.target_offset
        elif site.kind == "call":
            assert decoded.kind == "call_local" and decoded.target == address(site.target_section) + site.target_offset
        else:
            assert decoded.kind == "call_kfunc" and decoded.imm == slots[site.symbol_name]


def _object(big: bool = False):
    builder = ElfBuilder(big_endian=big)
    code = (ld_imm64(1, 0, big_endian=big) + ld_imm64(2, 8, big_endian=big) + call_local(-1, big) +
            call_local(2, big) + ld_imm64(3, 0, big_endian=big) + insn(0x85, 0, 1, imm=-1, big_endian=big) +
            mov64_imm(0, 0, big) + exit_insn(big))
    builder.section("xdp", code)
    builder.section(".text", mov64_imm(0, 1, big) + exit_insn(big) + exit_insn(big))
    builder.section(".maps", bytes(32), flags=3)
    builder.section(".data", bytes(16), flags=3)
    builder.section(".BTF", bytes(8), flags=0)
    m = builder.symbol("my_map", ".maps", 0, 32, type=1)
    text_section = builder.symbol("", ".text", 0, 0, type=3, bind=0)
    data_section = builder.symbol("", ".data", 0, 0, type=3, bind=0)
    helper = builder.symbol("sub", ".text", 0, 16)
    ext = builder.symbol("bpf_kfunc", 0, type=0)
    var = builder.symbol("kvar", 0, type=0)
    builder.rel("xdp", 0, 1, m)
    builder.rel("xdp", 16, 1, data_section)  # .data + 8 (the immediate holds the addend)
    builder.rel("xdp", 32, 10, helper)  # global: imm -1
    builder.rel("xdp", 40, 10, text_section)  # static: imm 2 -> instruction 3 of .text? out of range below
    builder.rel("xdp", 48, 1, var)  # extern variable
    builder.rel("xdp", 64, 10, ext)  # extern function
    builder.rel("xdp", 72, 1, m)  # R_BPF_64_64 on a mov: not applied
    builder.rel("xdp", 6, 1, m)  # misaligned
    builder.rel("xdp", 8, 1, 999)  # bad symbol index
    builder.rel(".BTF", 0, 3, m)
    return builder.build().data


@pytest.mark.parametrize("big", [False, True], ids=["le", "be"])
def test_synthetic_sites(big):
    data = _object(big)
    elf = elf_records.parse_elf(data)
    sites, others, warnings = relocs.join(data, elf)
    kinds = [(s.offset, s.kind, s.target_name or s.symbol_name, s.note) for s in sites]
    assert kinds[0] == (0, "map", "my_map", "")
    assert kinds[1] == (16, "data", ".data+0x8", "")
    assert kinds[2] == (32, "call", "sub", "")
    assert kinds[3][1] == "other" and "outside its section" in kinds[3][3]
    assert kinds[4] == (48, "extern_var", "kvar", "")
    assert kinds[5] == (64, "extern_call", "bpf_kfunc", "")
    assert kinds[6][1] == "other" and "mov" in kinds[6][3]
    assert kinds[7][1] == "other" and "not an instruction" in kinds[7][3]
    assert kinds[8][1] == "other" and "out of range" in kinds[8][3]
    assert others == (("R_BPF_64_ABS32 in .BTF", 1),)
    assert warnings == ("1 relocations point outside their target section (the loader would reject them); those "
                        "instructions are left unresolved",)  # the static call to .text past its end
    assert "extern variable kvar" in sites[4].comment and "(" in sites[3].comment
    assert relocs.extern_slots(sites) == {"bpf_kfunc": 1}


def test_patch_planning_corner_cases():
    data = _object()
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    unmapped, skipped = relocs.plan_patches(data, elf, sites, lambda index: None, {})
    assert unmapped == () and {why for _s, why in skipped} == {"the target section is not mapped in the view",
                                                               "no stub slot for the extern"}
    address = _layout(elf)
    only_targets = relocs.plan_patches(data, elf, sites,
                                       lambda index: None if elf.section(index).name == "xdp" else address(index),
                                       {"bpf_kfunc": 3})
    assert any("call's section" in why for _s, why in only_targets[1])
    far = relocs.plan_patches(data, elf, sites,
                              lambda index: (1 << 40) if elf.section(index).name == ".text" else address(index), {})
    assert any("out of reach" in why for _s, why in far[1])
    huge = relocs.plan_patches(data, elf, sites, lambda index: (1 << 64) - 4, {})
    assert any("64 bits" in why for _s, why in huge[1])
    clipped = [s for s in sites if s.kind == "map"]
    shifted = [dataclasses.replace(s, offset=0x1000) for s in clipped]
    assert relocs.plan_patches(data, elf, shifted, address, {})[1][0][1] == "the instruction does not fit its section"


def test_patches_that_change_nothing_are_dropped():
    builder = ElfBuilder()
    builder.section("xdp", call_local(0) + exit_insn() + exit_insn())
    target = builder.symbol("next", "xdp", 8, 8)
    builder.rel("xdp", 0, 10, target)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    assert sites[0].kind == "call" and sites[0].target_offset == 16
    patches, skipped = relocs.plan_patches(data, elf, sites, lambda index: 0x1000, {})
    assert patches[0].patched != patches[0].original and skipped == ()
    patches, _skipped = relocs.plan_patches(data, elf, [dataclasses.replace(sites[0], target_offset=8)],
                                            lambda index: 0x1000, {})
    assert patches == ()


def test_special_symbols():
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + call_local(-1) + ld_imm64(1, 8) + exit_insn())
    builder.section(".text", exit_insn() + exit_insn())  # fn+0x8 lies inside it (one past its end is not a fact)
    absolute = builder.symbol("abs", 0xFFF1, 0, 0, type=1)
    builder.symbol("nothing", 0)
    func = builder.symbol("fn", ".text", 0, 8)
    data_symbol = builder.symbol("strange", 0xFFF1, 0, 0, type=2)
    builder.rel("xdp", 0, 1, absolute)
    builder.rel("xdp", 16, 10, data_symbol)
    builder.rel("xdp", 24, 1, func)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    assert sites[0].kind == "other" and "does not exist" in sites[0].note
    assert sites[1].kind == "other" and "executable" in sites[1].note
    assert (sites[2].kind, sites[2].target_offset, sites[2].target_name) == ("func_addr", 8, "fn+0x8")


@pytest.mark.parametrize("name", ["el_v4", "eb_v4"])
def test_call_targets_follow_the_relocation_not_the_pc(name):
    """A relocated local call's immediate is relative to its symbol: the PC-relative reading is wrong."""
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    address = _layout(elf)
    targets = relocs.call_targets(sites, address)
    text = elf.section_named(".text")
    kprobe = elf.section_named("kprobe/do_sys_open")
    fentry = elf.section_named("fentry/tcp_connect")
    call = address(kprobe.index) + 0xF8
    pc_relative = isa.decode(data[kprobe.offset + 0xF8:][:8], call, elf.big_endian)
    assert pc_relative.kind == "call_local" and pc_relative.target == call + 0x20  # inside trace_open: wrong
    assert targets[call] == address(text.index) + 0x20  # mix
    late = address(fentry.index) + 0x10
    assert isa.decode(data[fentry.offset + 0x10:][:8], late, elf.big_endian).target == late + 0x20 > \
        address(fentry.index) + fentry.size  # past the end of its section: wrong
    assert targets[late] == address(text.index) + 0x20
    for site in sites:
        where = address(site.section_index) + site.offset
        if site.kind == "call":
            assert targets[where] == address(site.target_section) + site.target_offset
        else:
            assert targets[where] == isa.UNRESOLVED_CALL
    no_text = relocs.call_targets(sites, lambda index: None if index == text.index else address(index))
    assert no_text[call] == isa.UNRESOLVED_CALL
    assert relocs.call_targets(sites, lambda index: None) == {}


def test_join_and_planning_can_be_cancelled():
    data = _object()
    elf = elf_records.parse_elf(data)
    with pytest.raises(AnalysisCancelled, match="joining relocations"):
        relocs.join(data, elf, cancelled=lambda: True)
    sites, _o, _w = relocs.join(data, elf, cancelled=lambda: False)
    with pytest.raises(AnalysisCancelled, match="relocation patches"):
        relocs.plan_patches(data, elf, sites, _layout(elf), {}, cancelled=lambda: True)
    polls = []
    relocs.plan_patches(data, elf, sites * 5000, _layout(elf), {}, cancelled=lambda: polls.append(1) or False)
    assert len(polls) == -(-len(sites) * 5000 // relocs.POLL_EVERY)


def test_an_unreadable_site_is_kept_and_warned_about():
    """A relocation whose instruction lies outside the file is listed (kind other) and warned about, not dropped."""
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + exit_insn())
    builder.section(".maps", bytes(8), flags=3)
    m = builder.symbol("my_map", ".maps", 0, 8, type=1)
    builder.rel("xdp", 0, 1, m)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    shoff = int.from_bytes(data[0x28:0x30], "little")
    xdp = elf.section_named("xdp")
    moved = bytearray(data)
    moved[shoff + xdp.index * 64 + 24:shoff + xdp.index * 64 + 32] = (len(data) + 64).to_bytes(8, "little")
    sites, _o, warnings = relocs.join(bytes(moved), elf_records.parse_elf(bytes(moved)))
    assert [(s.offset, s.kind) for s in sites] == [(0, "other")] and "could not be read" in sites[0].note
    assert len(warnings) == 1 and warnings[0].startswith("relocation at xdp+0x0:")
    moved_elf = elf_records.parse_elf(bytes(moved))
    joined, _o, _w = relocs.join(data, elf)
    _patches, skipped = relocs.plan_patches(bytes(moved), moved_elf, joined, lambda index: 0x1000, {})
    assert len(skipped) == 1 and skipped[0][0].kind == "map" and "past the end of the input" in skipped[0][1]


# scale


def test_many_relocations_against_unnamed_offsets_join_with_one_lookup_table(monkeypatch):
    """16000 LD_IMM64 relocations against a section with 16000 symbols, none at the target offset: the old join
    scanned every symbol for every relocation.  Now one table is built per join, and the names stay right."""
    count = 16000
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 8) * count + exit_insn())
    data_index = builder.section(".data", b"\0" * 16 * count, flags=3)
    section_symbol = builder.symbol("", data_index, 0, 0, type=elf_records.STT_SECTION, bind=0)
    for index in range(count):
        builder.symbol(f"d{index}", ".data", 16 * index + 4, 4, type=1)
    for index in range(count):
        builder.rel("xdp", 16 * index, relocs.R_BPF_64_64, section_symbol)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    tables = []
    real = relocs.names_at
    monkeypatch.setattr(relocs, "names_at", lambda grouped, *a, **k: tables.append(1) or real(grouped, *a, **k))
    sites, _others, _warnings = relocs.join(data, elf)
    assert tables == [1] and len(sites) == count
    assert {s.target_name for s in sites} == {".data+0x8"} and {s.kind for s in sites} == {"data"}


def test_join_names_targets_like_the_scan_it_replaces():
    import random

    rng = random.Random(7)
    for _round in range(40):
        builder = ElfBuilder()
        slots = rng.randrange(1, 8)
        builder.section("xdp", ld_imm64(1, 0) * slots + exit_insn())
        data_index = builder.section(".data", b"\0" * 64, flags=3)
        section_symbol = builder.symbol("", data_index, 0, 0, type=elf_records.STT_SECTION, bind=0)
        placed = []
        for number in range(rng.randrange(0, 6)):
            value = 8 * rng.randrange(0, 8)
            name = rng.choice(("", f"v{number}"))
            builder.symbol(name, ".data", value, 4, type=1)
            placed.append((value, name))
        offsets = [8 * rng.randrange(0, 8) for _slot in range(slots)]
        for slot, offset in enumerate(offsets):
            builder.rel("xdp", 16 * slot, relocs.R_BPF_64_64, section_symbol, addend=offset)
        data = builder.build().data
        sites, _others, _warnings = relocs.join(data, elf_records.parse_elf(data))
        for site, offset in zip(sites, offsets):
            expected = next((name for value, name in placed if value == offset and name), f".data+{offset:#x}")
            assert site.target_name == expected


# third inspection fixes


def test_repeated_relocations_are_dropped_and_counted():
    """A table repeating one instruction's relocation (the amplification probe) yields one site and one patch,
    and a warning says how many were dropped: later passes do work per distinct instruction, not per entry."""
    count = 50_000
    builder = ElfBuilder()
    builder.section("kprobe/x", call_local(-1) + exit_insn())
    ext = builder.symbol("bpf_kfunc", 0, type=0)
    for _index in range(count):
        builder.rel("kprobe/x", 0, relocs.R_BPF_64_32, ext)
    builder.rel("kprobe/x", 3, relocs.R_BPF_64_32, ext)  # misaligned: an "other" site, also kept once
    builder.rel("kprobe/x", 3, relocs.R_BPF_64_32, ext)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    assert len(elf.relocations) == count + 2
    sites, _others, warnings = relocs.join(data, elf)
    assert [(s.offset, s.kind) for s in sites] == [(0, "extern_call"), (3, "other")]
    assert warnings == (f"{count} relocations repeat an instruction that already has one; only the first "
                        "relocation of each instruction is used",)
    planned = list(relocs.iter_patches(data, elf, sites, lambda index: 0x1000, relocs.extern_slots(sites)))
    assert len([p for p, _s, _w in planned if p is not None]) == 1
    with pytest.raises(AttributeError):  # slotted records: no per-instance dictionary
        sites[0].__dict__


def test_iter_patches_matches_plan_patches():
    data = _object()
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    address = _layout(elf)
    patches, skipped = relocs.plan_patches(data, elf, sites, address, {"bpf_kfunc": 1})
    streamed = list(relocs.iter_patches(data, elf, sites, address, {"bpf_kfunc": 1}))
    assert tuple(p for p, _s, _w in streamed if p is not None) == patches
    assert tuple((s, w) for p, s, w in streamed if p is None) == skipped


def test_a_relocation_without_a_symbol_is_not_an_extern():
    """Symbol index 0 (STN_UNDEF) or an unnamed undefined symbol: kind other, never an extern with an empty name."""
    builder = ElfBuilder()
    builder.section("xdp", call_local(-1) + ld_imm64(1, 0) + call_local(-1) + exit_insn())
    unnamed = builder.symbol("", 0, type=0)
    builder.rel("xdp", 0, relocs.R_BPF_64_32, 0)
    builder.rel("xdp", 8, relocs.R_BPF_64_64, 0)
    builder.rel("xdp", 24, relocs.R_BPF_64_32, unnamed)
    data = builder.build().data
    sites, _o, _w = relocs.join(data, elf_records.parse_elf(data))
    assert [s.kind for s in sites] == ["other", "other", "other"]
    assert all("names no symbol" in s.note for s in sites)
    assert relocs.extern_slots(sites) == {}


def test_extern_slots_skip_kfunc_ids_called_directly():
    sites = [relocs.RelocSite(1, "xdp", 8 * index, 10, "R_BPF_64_32", 2, name, "extern_call")
             for index, name in enumerate(("b", "a", "c", "a"))]
    assert relocs.extern_slots(sites) == {"a": 1, "b": 2, "c": 3}
    assert relocs.extern_slots(sites, {1, 3}) == {"a": 2, "b": 4, "c": 5}
    assert relocs.extern_slots(sites, {0xFFFF_FFFF}) == {"a": 1, "b": 2, "c": 3}


@pytest.mark.parametrize("name", NAMES)
def test_read_only_data_targets_are_marked_as_compiled_defaults(name):
    """`const volatile` globals in .rodata are set by user space before load: never presented as a known value."""
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    for site in sites:
        if site.kind != "data":
            continue
        writable = bool(elf.section(site.target_section).flags & elf_records.SHF_WRITE)
        assert (site.note == relocs.READ_ONLY_DATA_NOTE) == (not writable), site
    filter_pid = next(s for s in sites if s.target_name == "filter_pid")
    assert filter_pid.note == relocs.READ_ONLY_DATA_NOTE and relocs.READ_ONLY_DATA_NOTE in filter_pid.comment
    assert next(s for s in sites if s.target_name == "hits").note == ""  # .bss/.data: writable


def test_load_targets_give_the_relocated_value():
    data = _object()
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    address = _layout(elf)
    xdp = address(elf.section_named("xdp").index)
    loads = relocs.load_targets(sites, address)
    assert loads[xdp] == address(elf.section_named(".maps").index)
    assert loads[xdp + 16] == address(elf.section_named(".data").index) + 8
    assert loads[xdp + 48] is None  # extern variable: no static value
    assert xdp + 32 not in loads and xdp + 72 not in loads  # calls and unapplied relocations are not loads
    unmapped_targets = relocs.load_targets(sites, lambda index: xdp if index == elf.section_named("xdp").index
                                           else None)
    assert unmapped_targets[xdp] is None and relocs.load_targets(sites, lambda index: None) == {}


@pytest.mark.parametrize("name", NAMES)
def test_read_only_ranges_cover_the_const_volatile_globals(name):
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    ranges = relocs.read_only_ranges(sites, elf)
    filter_pid = next(s for s in elf.symbols if s.name == "filter_pid")
    assert (filter_pid.shndx, filter_pid.value, filter_pid.size) in ranges
    assert len(set(ranges)) == len(ranges) == len(sorted(ranges))
    for section_index, offset, size in ranges:
        section = elf.section(section_index)
        assert not section.flags & elf_records.SHF_WRITE and 0 < size and offset + size <= section.size
    writable = {s.target_section for s in sites if s.kind == "data" and not s.note}
    assert not writable & {index for index, _o, _s in ranges}


def test_read_only_ranges_without_a_covering_symbol_and_cancellation():
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + ld_imm64(2, 0) + ld_imm64(3, 0) + insn(0x95))
    builder.section(".rodata", b"\0" * 12, flags=2)
    section_symbol = builder.symbol("", ".rodata", 0, 0, type=3)
    builder.symbol("small", ".rodata", 0, 2, type=1)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, section_symbol, 6)
    builder.rel("xdp", 16, relocs.R_BPF_64_64, section_symbol, 10)
    builder.rel("xdp", 32, relocs.R_BPF_64_64, section_symbol, 0)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    index = elf.section_named(".rodata").index
    assert relocs.read_only_ranges(sites, elf) == ((index, 0, 2), (index, 6, 6), (index, 10, 2))
    with pytest.raises(AnalysisCancelled):
        relocs.read_only_ranges(sites, elf, cancelled=lambda: True)
    assert relocs.read_only_ranges((), elf) == ()


# the record of applied patches


@pytest.mark.parametrize("name", NAMES)
def test_patch_record_round_trip_restores_the_file(name):
    """Property over every golden object: applying the planned patches to the file bytes (what a view that writes
    through to its parent leaves) and restoring them from the record gives the file back, byte for byte."""
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    sites, _others, _warnings = relocs.join(data, elf)
    patches, _skipped = relocs.plan_patches(data, elf, sites, _layout(elf), relocs.extern_slots(sites))
    assert patches
    patched = bytearray(data)
    entries = []
    for patch in patches:
        offset = relocs.patch_file_offset(elf, patch)
        patched[offset:offset + len(patch.patched)] = patch.patched
        entries.append((offset, patch.original, patch.patched))
    record, dropped = relocs.merge_patch_record(None, entries)
    assert dropped == 0 and len(record["patches"]) == len(patches)
    restored, problems = relocs.restore_original(bytes(patched), record)
    assert restored == data and problems == ()
    assert relocs.restore_original(data, record) == (data, ())  # a parent the writes never reached
    merged, _dropped = relocs.merge_patch_record(record, entries[:1])
    assert merged == record  # merging what is recorded already changes nothing


def test_patch_record_random_property():
    import random
    rng = random.Random(1234)
    for _round in range(200):
        data = bytes(rng.randrange(256) for _i in range(256))
        patched = bytearray(data)
        entries = []
        for offset in rng.sample(range(0, 256 - 16, 16), rng.randrange(1, 8)):
            width = rng.choice((4, 8, 16))
            new = bytes(rng.randrange(256) for _i in range(width))
            entries.append((offset, data[offset:offset + width], new))
            patched[offset:offset + width] = new
        half = len(entries) // 2
        record, _dropped = relocs.merge_patch_record(relocs.merge_patch_record(None, entries[:half])[0],
                                                     entries[half:])
        assert relocs.restore_original(bytes(patched), record)[0] == data


def test_patch_record_problems_are_noted_and_bounded(monkeypatch):
    data = bytes(range(32))
    assert relocs.restore_original(data, None) == (data, ())
    for record in ("text", {"version": 2, "patches": []}, {"version": 1, "patches": 5}):
        restored, problems = relocs.restore_original(data, record)
        assert restored == data and len(problems) == 1 and "not readable" in problems[0]
    record = {"version": 1, "patches": [[4, "0405", "aabb"], [-1, "00", "11"], [8, "0809", "ff"], [9, "zz", "00"],
                                        [0, "", ""], [12, "0c0d0e0f", "11111111"], [20, "ffff", "eeee"],
                                        [0, "00" * 17, "11" * 17]]}
    restored, problems = relocs.restore_original(data, record)
    assert restored == data and sum("malformed" in p for p in problems) == 5
    assert [p for p in problems if "changed after" in p] == [
        "the bytes at file offset 0x14 changed after a relocation patch was applied there; they are read as they are"]
    patched = bytearray(data)
    patched[12:16] = b"\x11" * 4
    assert relocs.restore_original(bytes(patched), record)[0] == data
    monkeypatch.setattr(relocs, "MAX_RECORDED_PATCHES", 2)
    record, dropped = relocs.merge_patch_record(None, [(0, b"\x00", b"\x01"), (1, b"\x01", b"\x02"),
                                                       (2, b"\x02", b"\x03"), (0, b"\x00", b"\x05")])
    assert dropped == 1 and record["patches"] == [[0, "00", "05"], [1, "01", "02"]]
    record["patches"].append([2, "02", "03"])
    restored, problems = relocs.restore_original(b"\x05\x02\x03", record)
    assert restored == b"\x00\x01\x03" and any("more than 2 entries" in p for p in problems)
    with pytest.raises(AnalysisCancelled):
        relocs.restore_original(b"\x05\x02", record, cancelled=lambda: True)


def test_patch_file_offset_needs_file_data():
    data = object_bytes("el_v4")
    elf = elf_records.parse_elf(data)
    text = elf.section_named(".text")
    patch = relocs.Patch(text.index, 8, b"\x00", b"\x01", None)
    assert relocs.patch_file_offset(elf, patch) == text.offset + 8
    assert relocs.patch_file_offset(elf, dataclasses.replace(patch, section_index=999)) is None
    nobits = next(s for s in elf.sections if not s.has_file_data)
    assert relocs.patch_file_offset(elf, dataclasses.replace(patch, section_index=nobits.index)) is None


@pytest.mark.parametrize("raw, size, shape", [
    (b"pid %d\n\x00", 8, "string"), (b"hi\x00\x00", 4, "int"), (b"abc\x00", 4, "string"), (b"A\x00\x00\x00", 4, "int"),
    (b"hi\x00\x00\x00", 5, "string"), (b"abcdefg\x00", 8, "string"), (b"abcdef\x00\x00", 8, "int"),
    (b"\x01\x00\x00\x00", 4, "int"), (b"ab\x00c", 4, "int"), (b"abcd", 4, "int"), (b"a\x01\x00\x00", 4, "int"),
    (b"hello world\x00", 12, "string"), (b"\x00" * 12, 12, "bytes"), (b"pid", 8, "int"), (b"", 3, "bytes"),
    (b"tab\there\n\x00", 10, "string"),
    (bytes.fromhex("636c733d25640a00"), 8, "string")])  # tc_main.fmt "cls=%d\n", typed uint64_t in real BN
def test_read_only_shape(raw, size, shape):
    assert relocs.read_only_shape(raw, size) == shape


@pytest.mark.parametrize("value", [12345, 20000, 30000, 0x4241, 0x7E20, 0x6968])
@pytest.mark.parametrize("size", [4, 8])
def test_read_only_shape_keeps_small_integers_scalar(value, size):
    # Small integers stored little-endian look like two printable characters, a NUL and NUL padding.
    assert relocs.read_only_shape(value.to_bytes(size, "little"), size) == "int"


def test_read_only_shape_property_nul_padding_never_makes_a_scalar_a_string():
    # Property: a scalar-sized range is a string only when its characters fill it up to one final NUL.
    import random
    rng = random.Random(1234)
    printable = bytes(range(0x20, 0x7F))
    for _ in range(3000):
        size = rng.choice(relocs.SCALAR_SIZES)
        chars = rng.randint(0, size)
        raw = bytes(rng.choice(printable) for _i in range(chars)) + b"\x00" * (size - chars)
        shape = relocs.read_only_shape(raw, size)
        exact = chars == size - 1 and chars >= relocs.MIN_STRING_CHARS
        assert shape == ("string" if exact else "int"), (raw, size, shape)
