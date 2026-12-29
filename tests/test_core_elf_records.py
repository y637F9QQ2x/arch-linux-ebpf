"""The bounded ELF walk: real objects from clang, synthetic ELF32/ELF64 in both byte orders, and hostile headers."""

from __future__ import annotations

import pytest

from arch_linux_ebpf.core import elf_records
from arch_linux_ebpf.core.errors import MAX_NOTES, AnalysisCancelled, LimitError, ParseError
from asm import exit_insn, ld_imm64, mov64_imm
from elfgen import SHT_NOBITS, ElfBuilder
from golden_objects import NAMES, object_bytes


@pytest.mark.parametrize("name", NAMES)
def test_golden_objects(name):
    elf = elf_records.parse_elf(object_bytes(name))
    assert (elf.elf_class, elf.machine, elf.etype) == (64, elf_records.EM_BPF, 1)
    assert elf.big_endian == name.startswith("eb")
    assert not elf.warnings
    names = {s.name for s in elf.sections}
    assert {".text", "kprobe/do_sys_open", "xdp", ".maps", "maps", ".BTF", ".symtab"} <= names
    symbols = {s.name: s for s in elf.symbols}
    assert symbols["trace_open"].type == elf_records.STT_FUNC and symbols["trace_open"].bind == 1
    assert not symbols["bpf_rcu_read_lock"].defined
    assert elf.section(symbols["counts"].shndx).name == ".maps"
    relocated = {elf.section(r.section).name for r in elf.relocations}
    assert {"kprobe/do_sys_open", "lsm/file_open", ".BTF"} <= relocated
    types = {r.type_name for r in elf.relocations}
    assert {"R_BPF_64_64", "R_BPF_64_32"} <= types
    assert all(r.addend is None for r in elf.relocations)
    assert elf.section(999) is None and elf.section_named("nothing") is None
    bss = elf.section_named(".bss")
    assert not bss.has_file_data and elf.section_data(object_bytes(name), bss) == b""


def _small(wide: bool, big: bool, rela: bool = False) -> ElfBuilder:
    builder = ElfBuilder(wide=wide, big_endian=big)
    code = ld_imm64(1, 0, big_endian=big) + mov64_imm(0, 0, big) + exit_insn(big)
    builder.section("xdp", code)
    builder.section(".data", b"\x01\x02\x03\x04", flags=3)
    builder.section(".bss", type=SHT_NOBITS, flags=3, size=16)
    var = builder.symbol("counter", ".data", 0, 4, type=1)
    builder.symbol("prog", "xdp", 0, len(code))
    builder.symbol("ext", 0, type=0)
    builder.rel("xdp", 0, 1, var, 8 if rela else None)
    return builder


@pytest.mark.parametrize("wide", [True, False], ids=["elf64", "elf32"])
@pytest.mark.parametrize("big", [False, True], ids=["le", "be"])
@pytest.mark.parametrize("rela", [False, True], ids=["rel", "rela"])
def test_synthetic_objects(wide, big, rela):
    data = _small(wide, big, rela).build().data
    elf = elf_records.parse_elf(data)
    assert (elf.elf_class, elf.big_endian) == (64 if wide else 32, big)
    assert [s.name for s in elf.sections][:4] == ["", "xdp", ".data", ".bss"]
    assert elf.section_named(".data").size == 4 and elf.section_named(".bss").size == 16
    assert {s.name: (s.value, s.size, s.type) for s in elf.symbols if s.name}["counter"] == (0, 4, 1)
    (reloc,) = elf.relocations
    assert (elf.section(reloc.section).name, reloc.offset, reloc.type, reloc.addend) == ("xdp", 0, 1, 8 if rela else None)
    assert elf.symbols[reloc.symbol].name == "counter"
    assert elf.section_data(data, elf.section_named(".data")) == b"\x01\x02\x03\x04"
    grouped = elf_records.symbols_by_section(elf)
    assert [s.name for s in grouped[elf.section_named("xdp").index]] == ["prog"]


def _patch(data: bytes, at: int, value: int, width: int, big: bool = False) -> bytes:
    buf = bytearray(data)
    buf[at:at + width] = (value & ((1 << (8 * width)) - 1)).to_bytes(width, "big" if big else "little")
    return bytes(buf)


def test_header_errors():
    data = _small(True, False).build().data
    with pytest.raises(ParseError, match="no ELF magic"):
        elf_records.parse_elf(b"MZ" + data[2:])
    with pytest.raises(ParseError, match="ELF class"):
        elf_records.parse_elf(data[:4] + b"\x03" + data[5:])
    with pytest.raises(ParseError, match="data encoding"):
        elf_records.parse_elf(data[:5] + b"\x09" + data[6:])
    with pytest.raises(ParseError):
        elf_records.parse_elf(data[:30])
    with pytest.raises(ParseError, match="no section header table"):
        elf_records.parse_elf(_patch(data, 0x28, 0, 8))
    with pytest.raises(ParseError, match="fewer than"):
        elf_records.parse_elf(_patch(data, 0x3A, 16, 2))
    with pytest.raises(ParseError):
        elf_records.parse_elf(_patch(data, 0x28, len(data) - 8, 8))
    with pytest.raises(ParseError, match="runs past"):
        elf_records.parse_elf(_patch(data, 0x3C, 4000, 2))
    with pytest.raises(TypeError):
        elf_records.parse_elf("text")


def test_extended_section_count_and_string_index():
    built = _small(True, False).build()
    data = built.data
    count = int.from_bytes(data[0x3C:0x3E], "little")
    shstrndx = int.from_bytes(data[0x3E:0x40], "little")
    data = _patch(data, 0x3C, 0, 2)  # e_shnum = 0: the count is section 0's sh_size
    data = _patch(data, 0x3E, 0xFFFF, 2)  # e_shstrndx = SHN_XINDEX: the index is section 0's sh_link
    data = _patch(data, built.shoff + 32, count, 8)
    data = _patch(data, built.shoff + 40, shstrndx, 4)
    elf = elf_records.parse_elf(data)
    assert len(elf.sections) == count and elf.section_named("xdp") is not None
    huge = _patch(data, built.shoff + 32, elf_records.MAX_SECTIONS + 1, 8)
    with pytest.raises(LimitError):
        elf_records.parse_elf(huge)


def test_table_problems_become_warnings():
    built = _small(True, False).build()
    data = built.data
    elf = elf_records.parse_elf(data)
    symtab = elf.section_named(".symtab")
    header = built.shoff + symtab.index * 64
    bad_entsize = elf_records.parse_elf(_patch(data, header + 56, 20, 8))
    assert bad_entsize.symbols == () and any("symbol table" in w for w in bad_entsize.warnings)
    outside = elf_records.parse_elf(_patch(data, header + 24, len(data) + 100, 8))
    assert outside.symbols == () and any("outside" in w for w in outside.warnings)
    rel = next(s for s in elf.sections if s.name.startswith(".rel"))
    rel_header = built.shoff + rel.index * 64
    for at, value, width, text in ((rel_header + 56, 7, 8, "entries"), (rel_header + 24, len(data), 8, "outside"),
                                   (rel_header + 44, 999, 4, "target section")):
        broken = elf_records.parse_elf(_patch(data, at, value, width))
        assert broken.relocations == () and any(text in w for w in broken.warnings), text
    names = elf_records.parse_elf(_patch(data, 0x3E, 0, 2))
    assert all(s.name == "" for s in names.sections) and names.warnings
    strtab_outside = elf_records.parse_elf(_patch(data, built.shoff + elf.section_named(".strtab").index * 64 + 24,
                                                  len(data) + 1, 8))
    assert all(not s.name for s in strtab_outside.symbols)


def test_names_are_bounded_and_checked():
    builder = _small(True, False)
    builder.symbol("x" * 5000, "xdp", 8)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    long_name = [s.name for s in elf.symbols if s.name.startswith("x")]
    assert len(long_name[0]) == elf_records.MAX_NAME
    assert any("not terminated" in w for w in elf.warnings)
    built = _small(True, False).build()
    xdp_header = built.shoff + 1 * 64
    bad = elf_records.parse_elf(_patch(built.data, xdp_header, 10_000, 4))
    assert bad.section(1).name == "" and any("outside its string table" in w for w in bad.warnings)


def test_two_symbol_tables_and_extended_symbol_indexes():
    builder = _small(True, False)
    builder.section(".symtab2", b"", type=2, flags=0)
    elf = elf_records.parse_elf(builder.build().data)
    assert any("symbol tables" in w for w in elf.warnings)
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.symbol("prog", 0xFFFF, 0, 8)
    builder.section(".symtab_shndx", (0).to_bytes(4, "little") + (1).to_bytes(4, "little"), type=18, flags=0)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    shndx = elf.section_named(".symtab_shndx")
    data = _patch(data, _shoff(data) + shndx.index * 64 + 40,
                  elf.section_named(".symtab").index, 4)
    elf = elf_records.parse_elf(data)
    assert {s.name: s.shndx for s in elf.symbols}["prog"] == 1
    short = _patch(data, _shoff(data) + shndx.index * 64 + 32, 2, 8)
    elf = elf_records.parse_elf(short)
    assert {s.name: s.shndx for s in elf.symbols}["prog"] == 0xFFFF and any("extended" in w for w in elf.warnings)


def _shoff(data: bytes) -> int:
    return int.from_bytes(data[0x28:0x30], "little")


def test_relocation_and_symbol_caps(monkeypatch):
    builder = _small(True, False)
    for offset in range(0, 24, 8):
        builder.rel("xdp", offset, 1, 1)
    data = builder.build().data
    monkeypatch.setattr(elf_records, "MAX_RELOCATIONS", 2)
    monkeypatch.setattr(elf_records, "MAX_SYMBOLS", 3)
    elf = elf_records.parse_elf(data)
    assert len(elf.relocations) == 2 and any("at least 4 relocations" in w for w in elf.warnings)
    assert len(elf.symbols) == 3 and any("at least" in w and "symbols" in w for w in elf.warnings)
    monkeypatch.setattr(elf_records, "MAX_INPUT", 64)
    with pytest.raises(LimitError):
        elf_records.parse_elf(data)


def _aliased_relocation_headers(data: bytes, copies: int, shift=lambda i: 0) -> bytes:
    """``data`` (ELF64 LE) with ``copies`` more section headers that copy its relocation table's header, the i-th
    one's file range moved ``shift(i)`` entries in (and shortened to stay inside the table)."""
    elf = elf_records.parse_elf(data)
    rel = next(s for s in elf.sections if s.type == elf_records.SHT_REL)
    shoff = _shoff(data)
    count = len(elf.sections)
    table = bytearray(data[shoff:shoff + 64 * count])
    template = bytes(data[shoff + 64 * rel.index:shoff + 64 * (rel.index + 1)])
    for i in range(copies):
        header = bytearray(template)
        moved = 16 * shift(i)
        header[24:32] = (rel.offset + moved).to_bytes(8, "little")
        header[32:40] = (rel.size - moved).to_bytes(8, "little")
        table += header
    out = bytearray(data) + table
    out[0x28:0x30] = len(data).to_bytes(8, "little")
    out[0x3C:0x3E] = (count + copies).to_bytes(2, "little")
    return bytes(out)


def _many_relocations(entries: int) -> bytes:
    builder = ElfBuilder()
    code = b"".join(ld_imm64(1, 0) for _i in range(entries)) + exit_insn()
    builder.section("xdp", code)
    builder.section(".data", b"\x00" * 8, flags=3)
    var = builder.symbol("counter", ".data", 0, 4, type=1)
    for i in range(entries):
        builder.rel("xdp", 16 * i, 1, var)
    return builder.build().data


def test_relocation_tables_that_share_a_file_range_are_read_once():
    data = _many_relocations(64)
    plain = elf_records.parse_elf(data)
    assert len(plain.relocations) == 64 and not plain.warnings
    aliased = elf_records.parse_elf(_aliased_relocation_headers(data, 31))
    assert aliased.relocations == plain.relocations
    assert any("31 relocation tables repeat" in w for w in aliased.warnings)


def test_overlapping_relocation_tables_read_at_most_the_input_size():
    data = _many_relocations(256)
    hostile = _aliased_relocation_headers(data, 32, shift=lambda i: i + 1)
    elf = elf_records.parse_elf(hostile)
    assert 256 <= len(elf.relocations) and 16 * len(elf.relocations) <= len(hostile)
    (note,) = [w for w in elf.warnings if "were not read" in w]
    assert "at least" in note and f"of which {len(elf.relocations)} are read" in note


@pytest.mark.parametrize("seed", range(6))
def test_relocation_table_reads_stay_linear_in_the_input(seed):
    """Property: whatever the section headers say, the relocation entries read never exceed the input's bytes,
    and every table left out is reported (no silent loss)."""
    import random
    rng = random.Random(seed)
    entries = rng.randint(8, 200)
    data = _many_relocations(entries)
    copies = rng.randint(1, 60)
    shifts = [rng.choice([0, 0, rng.randint(0, 7)]) for _i in range(copies)]
    hostile = _aliased_relocation_headers(data, copies, shift=lambda i: shifts[i])
    elf = elf_records.parse_elf(hostile)
    assert 16 * len(elf.relocations) <= len(hostile)
    read_once = elf_records.parse_elf(data).relocations
    assert elf.relocations[:len(read_once)] == read_once
    distinct = set(shifts) - {0}
    if len(distinct) + (0 in shifts) < copies or 0 in shifts:  # a header repeats one already read
        assert any("relocation tables repeat" in w for w in elf.warnings)
    declared = entries + sum(entries - s for s in distinct)
    if len(elf.relocations) < declared:  # tables left out are reported with a lower bound
        assert any("were not read" in w and f"at least {declared}" in w for w in elf.warnings)
    else:
        assert not any("were not read" in w for w in elf.warnings)


def test_cancellation_is_polled():
    data = _small(True, False).build().data
    with pytest.raises(AnalysisCancelled):
        elf_records.parse_elf(data, cancelled=lambda: True)


def test_section_data_outside_the_input():
    data = _small(True, False).build().data
    elf = elf_records.parse_elf(data)
    with pytest.raises(ParseError):
        elf.section_data(data[:40], elf.section_named(".data"))
    assert elf.relocations[0].type_name == "R_BPF_64_64"
    assert elf_records.Relocation(1, 0, 77, 0).type_name == "type 77"


def _bad_names(count: int) -> bytes:
    """An object whose ``count`` symbol names all point outside a string table cut to one byte."""
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    for index in range(count):
        builder.symbol(f"s{index}", "xdp", 0, type=1)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    return _patch(data, _shoff(data) + elf.section_named(".strtab").index * 64 + 32, 1, 8)


def test_warnings_are_bounded_and_count_what_they_drop():
    """One warning per bad name, but never more than MAX_NOTES of them kept: the rest are counted."""
    count = MAX_NOTES + 500
    elf = elf_records.parse_elf(_bad_names(count))
    assert len(elf.symbols) == count + 1 and all(not s.name for s in elf.symbols)
    assert len(elf.warnings) == MAX_NOTES + 1
    assert all("outside its string table" in w for w in elf.warnings[:-1])
    assert elf.warnings[-1].startswith(f"{count - MAX_NOTES} more warnings are not listed")


# linear symbol lookups


def _naive_next(values, limit):
    return {value: next((v for v in values if v > value), limit) for value in values}


def test_next_distinct_matches_a_naive_scan_on_random_inputs():
    import random

    rng = random.Random(1234)
    for _round in range(300):
        values = sorted(rng.randrange(0, 40) for _i in range(rng.randrange(0, 30)))
        limit = 40 + rng.randrange(0, 5)
        assert elf_records.next_distinct(values, limit) == _naive_next(values, limit)
    assert elf_records.next_distinct([], 8) == {}
    assert elf_records.next_distinct([0, 0, 8, 8, 16], 24) == {0: 8, 8: 16, 16: 24}


def test_names_at_keeps_the_first_named_symbol_at_each_place():
    builder = ElfBuilder()
    builder.section("xdp", mov64_imm(0, 0) + exit_insn())
    builder.section(".data", b"\0" * 16, flags=3)
    builder.symbol("", "xdp", 0, 0)
    builder.symbol("first", "xdp", 0, 0)
    builder.symbol("second", "xdp", 0, 0)
    builder.symbol("later", "xdp", 8, 0)
    builder.symbol("var", ".data", 8, 4, type=1)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    grouped = elf_records.symbols_by_section(elf)
    names = elf_records.names_at(grouped)
    xdp, rw = elf.section_named("xdp").index, elf.section_named(".data").index
    assert names == {(xdp, 0): "first", (xdp, 8): "later", (rw, 8): "var"}
    for index, members in grouped.items():  # the same answer as the scan it replaces, everywhere
        for value in {s.value for s in members} | {12345}:
            naive = next((s.name for s in members if s.value == value and s.name), None)
            assert names.get((index, value)) == naive


# bounded name decoding


def _shared_name_object(count: int, length: int = 4000) -> bytes:
    """``count`` data symbols whose st_name all point at one ``length``-character name."""
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.section(".data", b"\0" * 8, flags=3)
    for index in range(count):
        builder.symbol("a" * length if index == 0 else "", ".data", 0, type=1)
    data = bytearray(builder.build().data)
    symtab = elf_records.parse_elf(bytes(data)).section_named(".symtab")
    shared = int.from_bytes(data[symtab.offset + 24:symtab.offset + 28], "little")
    for index in range(2, count + 1):
        at = symtab.offset + 24 * index
        data[at:at + 4] = shared.to_bytes(4, "little")
    return bytes(data)


def test_symbols_sharing_one_name_share_one_decoded_string():
    """A small input must not expand into one decoded copy of a long name per symbol (memory, not time)."""
    import tracemalloc

    count = 20_000
    data = _shared_name_object(count)
    tracemalloc.start()
    try:
        elf = elf_records.parse_elf(data)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    named = [s for s in elf.symbols if s.name]
    assert len(named) == count and len({id(s.name) for s in named}) == 1 and len(named[0].name) == 4000
    assert peak < 32 * len(data)  # one decoded copy per symbol would need about 80 MB (200 x the input)


def _reference_name(data: bytes, table, offset: int) -> str:
    """The name at ``offset`` of ``table`` decoded on its own, without a budget (what every name must equal)."""
    if table is None or offset == 0 or offset >= table[1]:
        return ""
    raw = data[table[0] + offset:table[0] + min(table[1], offset + elf_records.MAX_NAME)]
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


def test_name_table_matches_separate_decoding_within_its_budget(monkeypatch):
    """Property: every name is either the separately decoded name or empty (once the budget is spent); the
    decoded characters never exceed the budget; every empty name is counted in one "at least N" warning."""
    import random

    from arch_linux_ebpf.core.reader import ByteReader

    rng = random.Random(4096)
    alphabet = b"ab\0\xc3\xa9\xff"
    for _round in range(400):
        budget = rng.choice([1, 3, 10, 40, 1000, elf_records.MAX_NAME_TOTAL])
        monkeypatch.setattr(elf_records, "MAX_NAME_TOTAL", budget)
        body = bytes(rng.choice(alphabet) for _i in range(rng.randrange(1, 120)))
        data = b"\0" * 7 + body + b"tail"
        table = None if rng.random() < 0.05 else (7, len(body))
        offsets = [rng.randrange(0, len(body) + 3) for _i in range(rng.randrange(0, 60))]
        notes = elf_records.BoundedNotes()
        names = elf_records._NameTable(ByteReader(data), table, notes, "symbol names")
        got = [names(offset) for offset in offsets]
        names.finish()
        decoded = {}
        lost = 0
        for offset, text in zip(offsets, got):
            expected = _reference_name(data, table, offset)
            assert text in (expected, ""), (offset, text, expected)
            if text:
                decoded[offset] = text
            elif expected:
                lost += 1
        assert sum(len(text) for text in decoded.values()) <= budget
        assert all(names(offset) is text for offset, text in decoded.items())  # decoded once, then shared
        summary = [w for w in notes.items if "were not decoded" in w]
        if lost:
            assert summary == [f"at least {names.dropped} symbol names were not decoded: the names already decoded "
                               f"hold {budget} characters, the most kept per string table"]
        assert lost == names.dropped and (lost == 0) == (not summary)


def test_name_budget_reaches_parse_elf_and_says_at_least(monkeypatch):
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    for index in range(30):
        builder.symbol(f"name_{index:02}", "xdp", 0, type=1)
    data = builder.build().data
    monkeypatch.setattr(elf_records, "MAX_NAME_TOTAL", 7 * 10 + 3)
    elf = elf_records.parse_elf(data)
    names = [s.name for s in elf.symbols[1:]]
    assert names[:10] == [f"name_{index:02}" for index in range(10)] and not any(names[10:])
    assert any(w.startswith("at least 20 symbol names were not decoded") for w in elf.warnings)
    monkeypatch.setattr(elf_records, "MAX_NAME_TOTAL", 3)  # the section names have a budget of their own
    elf = elf_records.parse_elf(data)
    assert any(w.startswith("at least") and "section names were not decoded" in w for w in elf.warnings)
