"""The one provenance rule of relocation-sensitive instructions (core): which encoded values are facts."""

from __future__ import annotations

import dataclasses
import itertools

import pytest

from arch_linux_ebpf.core import elf_records, isa, lift_plan, objfile, provenance, relocs
from arch_linux_ebpf.core.errors import AnalysisCancelled
from asm import call_local, exit_insn, insn, ld_imm64
from elfgen import SHT_REL, ElfBuilder
from golden_objects import NAMES, object_bytes

XDP, TEXT = 0x1000, 0x2000


def _func_object(src: int = 4, big_endian: bool = False, addend=None) -> bytes:
    """The inspector's repro: ``ld_imm64 r2`` with source register ``src`` and imm 8 (the offset of ``cb`` inside
    .text), relocated by an R_BPF_64_64 against the .text section symbol; .text holds two exits, ``cb`` at 8."""
    builder = ElfBuilder(big_endian=big_endian)
    builder.section("xdp", ld_imm64(2, 8, src, big_endian) + exit_insn(big_endian))
    builder.section(".text", exit_insn(big_endian) * 2)
    builder.symbol("cb", ".text", 8, 8)
    section_symbol = builder.symbol("", ".text", 0, 0, type=3, bind=0)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, section_symbol, addend)
    return builder.build().data


def _layout(elf):
    return {elf.section_named("xdp").index: XDP, elf.section_named(".text").index: TEXT}.get


def _facts(data, elf, address):
    sites = relocs.join(data, elf)[0]
    return sites, relocs.call_targets(sites, address), relocs.load_targets(sites, address)


@pytest.mark.parametrize("big_endian", [False, True])
@pytest.mark.parametrize("src", [0, isa.PSEUDO_FUNC])
def test_a_relocated_function_reference_lifts_to_its_target_before_and_after_patching(src, big_endian):
    """Blocker: a relocated BPF_PSEUDO_FUNC (or plain) LD_IMM64 names ``sym_off + imm`` inside the symbol's
    section, as libbpf reads it, not the kernel's post-load PC-relative target; the lift takes the relocated value,
    and the patch keeps the instruction meaning the same address (PC-relative in the BPF_PSEUDO_FUNC form,
    absolute in the plain form)."""
    data = _func_object(src, big_endian)
    elf = elf_records.parse_elf(data)
    address = _layout(elf)
    sites, calls, loads = _facts(data, elf, address)
    (site,) = sites
    assert (site.kind, site.target_offset, site.target_name) == ("func_addr", 8, "cb")
    assert loads == {XDP: TEXT + 8}
    xdp = elf.section_named("xdp")
    decoded = isa.decode(data[xdp.offset:xdp.offset + 16], XDP, big_endian)
    if src:
        assert decoded.op == "func" and decoded.target == XDP + 9 * 8  # the PC-relative misreading
    found = provenance.resolve(decoded, calls, loads)
    assert found == provenance.Resolution(load_value=TEXT + 8) and found.provenance == "relocated"
    plan = lift_plan.plan(decoded, big_endian, found.call_target, found.load_value, found.load_unknown)
    assert plan == (("set_reg", 8, "r2", ("constptr", 8, TEXT + 8)),)
    (patch,), skipped = relocs.plan_patches(data, elf, sites, address, {})
    assert skipped == ()
    patched = isa.decode(patch.patched, XDP, big_endian)
    if src:
        assert (patched.op, patched.target, patched.next_imm) == ("func", TEXT + 8, 0)
        assert patched.imm == (TEXT + 8 - (XDP + 8)) // 8
    else:
        assert (patched.op, patched.imm64) == ("imm64", TEXT + 8)
    # After the annotation the lifter still joins against the original bytes: the same value.
    again = provenance.resolve(patched, calls, loads)
    assert lift_plan.plan(patched, big_endian, again.call_target, again.load_value, again.load_unknown) == plan


def test_a_pseudo_func_patch_that_cannot_be_encoded_is_skipped_with_the_reason():
    data = _func_object()
    elf = elf_records.parse_elf(data)
    sites = relocs.join(data, elf)[0]
    only_text = {elf.section_named(".text").index: TEXT}.get
    assert relocs.plan_patches(data, elf, sites, only_text, {}) == (
        (), ((sites[0], "the function reference's section is not mapped in the view"),))
    far = {elf.section_named("xdp").index: 0, elf.section_named(".text").index: 1 << 40}.get
    assert "function reference target is out of reach" in relocs.plan_patches(data, elf, sites, far, {})[1][0][1]


def test_a_relocation_without_a_usable_value_is_never_the_encoded_offset():
    """Major: an LD_IMM64 whose relocation exists but cannot be used (an ``other`` site: an SHN_ABS symbol, a
    missing section) lifts as unimplemented, not as its encoded offset (``r1 = 0``)."""
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + ld_imm64(1, 8) + exit_insn())
    absolute = builder.symbol("abs", 0xFFF1, 0, 0, type=1)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, absolute)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    address = {elf.section_named("xdp").index: XDP}.get
    sites, calls, loads = _facts(data, elf, address)
    assert sites[0].kind == "other" and loads == {} and XDP in calls
    xdp = elf.section_named("xdp")
    first = isa.decode(data[xdp.offset:xdp.offset + 16], XDP)
    second = isa.decode(data[xdp.offset + 16:xdp.offset + 32], XDP + 16)
    assert provenance.resolve(first, calls, loads) == provenance.UNRESOLVED_LOAD
    assert lift_plan.plan(first, load_unknown=True) == (("set_reg", 8, "r1", ("unimpl", 8)),)
    assert provenance.resolve(second, calls, loads) == provenance.ENCODED  # no relocation: the value is a fact


def _states():
    roles = {"call": call_local(-1), "load": ld_imm64(1, 0), "func": ld_imm64(1, 0, 4), "other": exit_insn(),
             "map_fd": ld_imm64(1, 0, 1)}
    for (name, raw), in_calls, in_loads, value_known, uncertain, unknown in itertools.product(
            roles.items(), (False, True), (False, True), (False, True), (False, True), (False, True)):
        yield name, isa.decode(raw + bytes(8), 0x40), in_calls, in_loads, value_known, uncertain, unknown


@pytest.mark.parametrize("state", list(_states()), ids=lambda s: "-".join(str(v) for i, v in enumerate(s) if i != 1))
def test_the_rule_never_shows_an_encoded_value_where_a_relocation_exists_or_may_be_lost(state):
    """Property over every state of one instruction: the encoded value is the fact only for an instruction a
    relocation cannot redirect, or where no relocation exists and none may have been lost; a relocation with a
    value gives that value; anything else is unresolved."""
    name, decoded, in_calls, in_loads, value_known, uncertain, unknown = state
    calls = {0x40: 0x900} if in_calls else {}
    loads = {0x40: (0x800 if value_known else None)} if in_loads else {}
    ranges = provenance.AddressRanges([(0x40, 0x50)] if uncertain else [])
    found = provenance.resolve(decoded, calls, loads, unknown, ranges)
    role = provenance.relocation_role(decoded)
    if role is None:
        assert found == provenance.ENCODED and name in ("other", "map_fd")
        assert provenance.code_address_is_fact(decoded)
        return
    assert not provenance.code_address_is_fact(decoded)
    relocated = in_calls or (role == "load" and in_loads)
    if unknown or (not relocated and uncertain):
        assert found.provenance == "unresolved"
    elif not relocated:
        assert found == provenance.ENCODED
    elif role == "call":
        assert found == provenance.Resolution(call_target=0x900)
    elif in_loads:
        assert found == (provenance.Resolution(load_value=0x800) if value_known else provenance.UNRESOLVED_LOAD)
    else:
        assert found == provenance.UNRESOLVED_LOAD
    if found.provenance == "unresolved":
        plan = lift_plan.plan(decoded, False, found.call_target, found.load_value, found.load_unknown)
        assert "unimpl" in str(plan) or ("constptr", 8, isa.UNRESOLVED_CALL) in plan[0], plan


@pytest.mark.parametrize("name", NAMES)
def test_no_relocated_site_of_a_golden_object_is_read_from_its_encoded_bytes(name):
    """Invariant over every instruction of every golden object: an instruction at a relocation site never
    resolves to its encoded value, and every relocation-sensitive instruction without one resolves to it."""
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    address = {s.index: 0x1000 * (s.index + 1) for s in elf.sections}.get
    sites, calls, loads = _facts(data, elf, address)
    site_addresses = {address(s.section_index) + s.offset for s in sites}
    seen = 0
    for section in elf.sections:
        if not section.executable or not section.size:
            continue
        body = elf.section_data(data, section)
        offset = 0
        while offset + 8 <= len(body):
            decoded = isa.decode(body[offset:offset + 16], address(section.index) + offset, elf.big_endian)
            found = provenance.resolve(decoded, calls, loads)
            if decoded.addr in site_addresses and provenance.relocation_role(decoded):
                assert found.provenance != "encoded", decoded
                seen += 1
            elif provenance.relocation_role(decoded):
                assert found == provenance.ENCODED
            offset += decoded.length or 8
    assert seen >= 5


def test_address_ranges_merge_and_bisect():
    ranges = provenance.AddressRanges([(10, 20), (15, 30), (40, 41), (50, 50)])
    assert len(ranges) == 2 and ranges
    assert [a for a in (9, 10, 29, 30, 39, 40, 41) if a in ranges] == [10, 29, 40]
    assert not provenance.AddressRanges() and 5 not in provenance.AddressRanges()


# relocations that may be lost


def _bad_table_object(entsize: int = 7) -> bytes:
    """xdp has an LD_IMM64 and a call whose relocation table has a bad entry size (so it is ignored)."""
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + call_local(-1) + exit_insn())
    builder.section(".text", exit_insn())
    builder.section(".relxdp", bytes(16), type=SHT_REL, flags=0)
    data = bytearray(builder.build().data)
    elf = elf_records.parse_elf(bytes(data))
    rel = elf.section_named(".relxdp")
    shoff = int.from_bytes(data[0x28:0x30], "little")
    at = shoff + rel.index * 64
    data[at + 44:at + 48] = elf.section_named("xdp").index.to_bytes(4, "little")
    data[at + 56:at + 64] = entsize.to_bytes(8, "little")  # the table's sh_info (target) and sh_entsize
    return bytes(data)


def test_an_ignored_relocation_table_makes_its_section_uncertain():
    """Major: relocation tables that were not read (bad entry size, outside the input, budget or cap) leave the
    sites of their target section unknown: no encoded value there is a fact."""
    data = _bad_table_object()
    elf = elf_records.parse_elf(data)
    xdp = elf.section_named("xdp")
    assert elf.incomplete == (xdp.index,)
    assert any("it is ignored" in text for text in elf.warnings)
    ranges = provenance.uncertain_ranges(elf, {xdp.index: XDP}.get)
    assert ranges == [(XDP, XDP + xdp.size)]
    uncertain = provenance.AddressRanges(ranges)
    load = isa.decode(data[xdp.offset:xdp.offset + 16], XDP)
    call = isa.decode(data[xdp.offset + 16:xdp.offset + 24], XDP + 16)
    assert provenance.resolve(load, {}, {}, uncertain=uncertain) == provenance.UNRESOLVED_LOAD
    assert provenance.resolve(call, {}, {}, uncertain=uncertain).call_target == isa.UNRESOLVED_CALL
    assert provenance.uncertain_ranges(elf, lambda index: None) == []  # unmapped: no address to mark
    assert provenance.uncertain_ranges(dataclasses.replace(elf, incomplete=(0, 999)), {0: 1}.get) == []


def test_the_relocation_cap_marks_every_table_it_cuts_or_skips(monkeypatch):
    monkeypatch.setattr(elf_records, "MAX_RELOCATIONS", 1)
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + ld_imm64(1, 0) + exit_insn())
    builder.section("tc", ld_imm64(1, 0) + exit_insn())
    builder.section(".data", bytes(8), flags=3)
    data_symbol = builder.symbol("g", ".data", 0, 8, type=1)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, data_symbol)
    builder.rel("xdp", 16, relocs.R_BPF_64_64, data_symbol)
    builder.rel("tc", 0, relocs.R_BPF_64_64, data_symbol)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    assert len(elf.relocations) == 1
    assert set(elf.incomplete) == {elf.section_named("xdp").index, elf.section_named("tc").index}
    assert any("at least 2 relocations" in text for text in elf.warnings)
    assert any("1 more relocation tables were not read" in text for text in elf.warnings)


def test_a_table_left_out_by_the_budget_is_incomplete(monkeypatch):
    monkeypatch.setattr(elf_records, "RELOCATION_TABLE_BYTES_PER_INPUT_BYTE", 0)
    builder = ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + exit_insn())
    builder.section(".data", bytes(8), flags=3)
    builder.rel("xdp", 0, relocs.R_BPF_64_64, builder.symbol("g", ".data", 0, 8, type=1))
    elf = elf_records.parse_elf(builder.build().data)
    assert elf.relocations == () and elf.incomplete == (elf.section_named("xdp").index,)


def test_a_table_outside_the_input_is_incomplete():
    data = bytearray(_bad_table_object(entsize=16))
    elf = elf_records.parse_elf(bytes(data))
    assert elf.incomplete == ()  # a well-formed (empty-symbol) table: complete
    rel = elf.section_named(".relxdp")
    shoff = int.from_bytes(data[0x28:0x30], "little")
    at = shoff + rel.index * 64
    data[at + 24:at + 32] = (len(data) + 64).to_bytes(8, "little")  # sh_offset past the end
    broken = elf_records.parse_elf(bytes(data))
    assert broken.incomplete == (elf.section_named("xdp").index,)


# objfile corrections


def test_aliases_of_a_function_are_kept_with_the_program():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn() * 2)
    builder.symbol("first", "xdp", 0, 8)
    builder.symbol("second", "xdp", 0, 8)
    builder.symbol("third", "xdp", 0, 8)
    builder.symbol("other", "xdp", 8, 8)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    by_name = {p.name: p for p in info.programs}
    assert by_name["first"].aliases == ("second", "third") and by_name["other"].aliases == ()


def test_a_section_past_the_end_of_the_input_is_named_so_not_an_overlap():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn(), size=1 << 20)  # the header claims 1 MiB of a tiny file
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert any("runs past the end of the input" in text and "not scanned" in text for text in info.warnings)
    assert info.unscanned_sections == 0 and not any("overlap" in text for text in info.warnings)


def test_next_distinct_polls():
    with pytest.raises(AnalysisCancelled, match="where each function ends"):
        elf_records.next_distinct([1, 2], 3, lambda: True)
    assert elf_records.next_distinct([1, 1, 4], 9) == {1: 4, 4: 9}


def test_section_names_are_decoded_under_cancellation():
    data = object_bytes("el_v4")
    calls = []
    with pytest.raises(AnalysisCancelled, match="section names"):
        elf_records.parse_elf(data, lambda: calls.append(1) is None and len(calls) > 1)


def test_the_kfunc_call_text_is_unchanged_by_the_rule():
    kfunc = isa.decode(insn(0x85, 0, 2, imm=7))
    assert provenance.relocation_role(kfunc) is None and provenance.code_address_is_fact(kfunc)
