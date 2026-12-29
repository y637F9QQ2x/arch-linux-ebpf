"""Programs, sub-programs, maps, data, externs and code statistics of an object."""

from __future__ import annotations

import pytest

from arch_linux_ebpf.core import elf_records, objfile
from arch_linux_ebpf.core.errors import MAX_NOTES, AnalysisCancelled
from asm import call_helper, call_kfunc, exit_insn, insn, ld_imm64, mov64_imm
from elfgen import SHT_NOBITS, ElfBuilder
from golden_objects import NAMES, object_bytes


@pytest.mark.parametrize("name", NAMES)
def test_golden_programs_and_maps(name):
    data = object_bytes(name)
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert info.is_ebpf and info.license == "GPL" and info.has_btf and info.has_btf_ext
    programs = {p.name: p for p in info.programs}
    assert {n for n, p in programs.items() if p.kind == "subprogram"} == {"global_helper", "mix"}
    assert programs["trace_open"].prog_type == "KPROBE" and programs["trace_open"].attach_target == "do_sys_open"
    assert programs["fentry_connect"].attach_type == "TRACE_FENTRY"
    assert programs["sock_filter"].prog_type == "SOCKET_FILTER"
    assert (programs["xdp_pass"].section_name, programs["xdp_drop"].section_name) == ("xdp", "xdp")
    assert programs["xdp_drop"].offset > 0 and programs["xdp_pass"].offset == 0  # two programs in one section
    assert programs["global_helper"].is_global and not programs["mix"].is_global
    maps = {m.name: m for m in info.maps}
    assert maps["counts"].kind == "btf" and maps["counts"].section_name == ".maps"
    legacy = maps["legacy_map"]
    assert (legacy.kind, legacy.map_type, legacy.key_size, legacy.value_size, legacy.max_entries,
            legacy.map_flags) == ("legacy", "HASH", 4, 8, 128, 0)
    assert {d.name for d in info.data_symbols} >= {"filter_pid", "hits", "misses", "sink64", "fmt"}
    assert {e.name for e in info.externs} == {"bpf_rcu_read_lock", "bpf_rcu_read_unlock"}
    stats = info.stats()
    assert dict(stats.helper_calls) == {1: 2, 2: 1, 6: 1, 14: 1, 113: 1}
    assert stats.unsupported_total == 0 and stats.local_calls >= 4
    assert dict(stats.pseudo_loads)["imm64"] >= 8
    assert stats.instructions == sum(s.instructions for _i, s in info.code)


def test_sections_without_symbols_and_unknown_program_types():
    builder = ElfBuilder()
    builder.section("kprobe/x", mov64_imm(0, 0) + exit_insn())
    builder.section("mystery", exit_insn())
    builder.section(".text", exit_insn())  # sub-programs need symbols
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert [(p.name, p.prog_type, p.from_symbol) for p in info.programs] == [
        ("kprobe_x", "KPROBE", False), ("mystery", "UNKNOWN", False)]


def test_function_sizes_aliases_and_symbols_past_the_end():
    builder = ElfBuilder()
    code = mov64_imm(0, 0) + exit_insn() + mov64_imm(0, 1) + exit_insn()
    builder.section("xdp", code)
    builder.symbol("first", "xdp", 0, 0)
    builder.symbol("alias", "xdp", 0, 16)
    builder.symbol("second", "xdp", 16, 999)
    builder.symbol("outside", "xdp", 64, 8)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert [(p.name, p.offset, p.size) for p in info.programs] == [("first", 0, 16), ("second", 16, 16)]
    aliases = [w for w in info.warnings if "is an alias of" in w]
    assert aliases == ["function symbol 'alias' at 0x0 in section 'xdp' is an alias of 'first'; the function keeps "
                       "that name"]


def test_code_statistics_and_unsupported_listing():
    code = (call_helper(1) + call_helper(1) + call_kfunc(77) + insn(0x85, 0, 1, imm=-1) + ld_imm64(1, 5, src=1) +
            insn(0x20, imm=4) + insn(0xBF, 1, 2, 1, 0x10000) + insn(0xFF) + insn(0xFE) + b"\x95\x00\x00")
    stats = objfile.scan_code(code, False, section_index=3)
    assert stats.helper_calls == ((1, 2),) and stats.kfunc_calls == ((77, 1),) and stats.local_calls == 1
    assert stats.pseudo_loads == (("map_fd", 1),) and stats.legacy_loads == 1 and stats.address_space_casts == 1
    assert stats.unsupported_total == 3
    assert [(u.offset, u.opcode) for u in stats.unsupported][:2] == [(64, 0xFF), (72, 0xFE)]
    assert stats.unsupported[-1].reason == "truncated instruction" and stats.unsupported[-1].section_index == 3
    limited = objfile.scan_code(insn(0xFF) * 10, False, listed_limit=4)
    assert limited.unsupported_total == 10 and len(limited.unsupported) == 4
    merged = objfile.merge_stats([stats, limited])
    assert merged.unsupported_total == 13 and merged.helper_calls == ((1, 2),)
    with pytest.raises(AnalysisCancelled):
        objfile.scan_code(insn(0x95), False, cancelled=lambda: True)


def test_legacy_maps_short_and_out_of_range():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.section("maps", (2).to_bytes(4, "little") * 5 + (99).to_bytes(4, "little") * 5, flags=3)
    builder.section("maps/extra", b"", type=SHT_NOBITS, flags=3, size=20)
    builder.symbol("array", "maps", 0, 20, type=1)
    builder.symbol("strange", "maps", 20, 20, type=1)
    builder.symbol("short", "maps", 0, 8, type=1)
    builder.symbol("nobits", "maps/extra", 0, 20, type=1)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    maps = {m.name: m for m in info.maps}
    assert maps["array"].map_type == "ARRAY" and maps["array"].max_entries == 2
    assert maps["strange"].map_type == "type 99"
    assert maps["short"].key_size is None and maps["nobits"].map_type == ""


def test_license_version_and_machine_warnings():
    builder = ElfBuilder(machine=62)
    builder.section("xdp", exit_insn())
    builder.section("license", b"Dual BSD/GPL\0", flags=3)
    builder.section("version", (0x050A00).to_bytes(4, "little"), flags=3)
    builder.section(".rodata.str1.1", b"hi\0", flags=2)
    builder.symbol("greeting", ".rodata.str1.1", 0, 3, type=1)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert info.license == "Dual BSD/GPL" and info.kernel_version == 0x050A00
    assert not info.is_ebpf and any("EM_BPF" in w for w in info.warnings)
    assert [d.name for d in info.data_symbols] == ["greeting"]
    assert objfile.section_for(info.elf, 1).name == "xdp" and objfile.section_for(info.elf, 0) is None
    assert objfile.section_for(info.elf, 0xFFF1) is None


def test_unreadable_sections_become_warnings():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.section("license", b"GPL\0", flags=3)
    builder.section("version", b"\1\0\0\0", flags=3)
    built = builder.build()
    data = bytearray(built.data)
    elf = elf_records.parse_elf(bytes(data))
    for name in ("xdp", "license", "version"):
        header = built.shoff + elf.section_named(name).index * 64
        data[header + 24:header + 32] = (len(data) + 64).to_bytes(8, "little")
    elf = elf_records.parse_elf(bytes(data))
    info = objfile.analyze(bytes(data), elf)
    assert info.code == () and info.license == "" and info.kernel_version is None
    assert sum("not scanned" in w or "license" in w or "version" in w for w in info.warnings) == 3


def test_function_symbols_outside_their_section_are_warned_about():
    builder = ElfBuilder()
    builder.section("xdp", mov64_imm(0, 0) + exit_insn())
    builder.section(".text", exit_insn())
    builder.symbol("prog", "xdp", 0, 16)
    builder.symbol("far_away", "xdp", 0x1000, 8)
    builder.symbol("at_the_end", ".text", 8, 8)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert [p.name for p in info.programs] == ["prog"]
    assert any("'far_away' at 0x1000 lies outside section 'xdp' (0x10 bytes)" in w for w in info.warnings)
    assert any("'at_the_end' at 0x8 lies outside section '.text'" in w for w in info.warnings)


def test_object_warnings_stay_bounded():
    """Many bad function symbols cannot grow the warning list past its bound."""
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    for index in range(MAX_NOTES + 50):
        builder.symbol(f"f{index}", "xdp", 0x100 + index * 8, 8)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert len(info.warnings) == MAX_NOTES + 1 and info.warnings[-1].startswith("50 more warnings")


# scale and cancellation


def _naive_programs(section_size, functions):
    """The original per-symbol scan, as the reference for the linear one."""
    result = []
    seen = set()
    for position, (value, size) in enumerate(functions):
        if value in seen:
            continue
        seen.add(value)
        following = [v for v, _s in functions[position + 1:] if v > value]
        end = following[0] if following else section_size
        result.append((value, size if 0 < size <= section_size - value else end - value))
    return result


def test_program_extents_match_the_reference_on_random_symbol_sets():
    import random

    rng = random.Random(99)
    for _round in range(60):
        slots = rng.randrange(1, 12)
        builder = ElfBuilder()
        builder.section("xdp", exit_insn() * slots)
        functions = []
        for number in range(rng.randrange(1, 10)):
            value, size = 8 * rng.randrange(0, slots), rng.choice((0, 8, 16, 1000))
            builder.symbol(f"f{number}", "xdp", value, size)
            functions.append((value, size))
        data = builder.build().data
        info = objfile.analyze(data, elf_records.parse_elf(data))
        functions.sort(key=lambda item: item[0])  # symbols_by_section order (value, then symbol index)
        assert [(p.offset, p.size) for p in info.programs] == _naive_programs(8 * slots, functions)


def test_many_function_symbols_in_one_section_are_found_in_linear_work(monkeypatch):
    """16000 functions (the scale that took seconds with the old per-symbol scan) get their extents from one pass."""
    count = 16000
    builder = ElfBuilder()
    builder.section("xdp", exit_insn() * count)
    builder.section(".data", b"\0" * 8 * count, flags=3)
    for index in range(count):
        builder.symbol(f"f{index}", "xdp", 8 * index, 0)
        builder.symbol(f"d{index}", ".data", 8 * index, 8, type=1)
    data = builder.build().data
    calls = []
    real = objfile.next_distinct
    monkeypatch.setattr(objfile, "next_distinct", lambda values, limit, cancelled=None: calls.append(len(values)) or
                        real(values, limit, cancelled))
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert calls == [count]  # one table for the section, not one scan per symbol
    assert len(info.programs) == count and all(p.size == 8 for p in info.programs)
    assert len(info.data_symbols) == count


def test_finding_programs_polls_cancellation():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn() * 4)
    for index in range(4):
        builder.symbol(f"f{index}", "xdp", 8 * index, 0)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    with pytest.raises(AnalysisCancelled, match="finding programs"):
        objfile.analyze(data, elf, cancelled=lambda: True)
    polls = []
    with pytest.raises(AnalysisCancelled, match="finding programs"):  # the second poll, in the extents loop
        objfile.analyze(data, elf, cancelled=lambda: polls.append(1) or len(polls) > 1)


def test_degraded_cases_are_noted():
    """Nothing is skipped or left undecoded without a note: short or unreadable legacy map definitions, code
    before the first function symbol, and executable sections without file data."""
    builder = ElfBuilder()
    builder.section("xdp", mov64_imm(0, 0) + exit_insn() + mov64_imm(0, 1) + exit_insn())
    builder.section("tc", b"", type=SHT_NOBITS, size=16)
    builder.section("maps", (2).to_bytes(4, "little") * 5 + b"\0" * 8, flags=3)
    builder.section("maps/extra", b"", type=SHT_NOBITS, flags=3, size=20)
    builder.symbol("late", "xdp", 16, 16)
    builder.symbol("array", "maps", 0, 20, type=1)
    builder.symbol("short", "maps", 20, 8, type=1)
    builder.symbol("past_end", "maps", 12, 20, type=1)
    builder.symbol("nobits", "maps/extra", 0, 20, type=1)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    notes = list(info.warnings)
    assert [p.name for p in info.programs] == ["late"]
    assert any("'xdp' has 0x10 bytes of code before its first function symbol" in w for w in notes)
    assert any("executable section 'tc' has no file data" in w for w in notes)
    assert any("legacy map 'short'" in w and "8 bytes, smaller than struct bpf_map_def (20)" in w for w in notes)
    assert any("legacy map 'past_end'" in w and "runs past the end of the section" in w for w in notes)
    assert any("legacy map 'nobits'" in w and "no file data" in w for w in notes)
    assert not any("'array'" in w for w in notes)
    reader = objfile.ByteReader(data[:40])
    elf = elf_records.parse_elf(data)
    values, why = objfile._legacy_fields(reader, elf.section_named("maps"), elf.symbols[2])
    assert values == [] and "runs past the end of the input" in why


# fourth inspection fixes


def _overlapping(count: int, code: bytes, shift: int = 0) -> bytes:
    """An object with ``count`` executable sections whose headers all point into one block of ``code`` (each one
    ``shift`` bytes further in when ``shift`` is set): the inspection's crafted input."""
    builder = ElfBuilder()
    indexes = [builder.section("xdp", code if index == 0 else b"") for index in range(count)]
    built = builder.build()
    data = bytearray(built.data)
    first_offset = int.from_bytes(data[built.shoff + 64 * indexes[0] + 24:][:8], "little")
    for position, index in enumerate(indexes):
        header = built.shoff + 64 * index
        start = min(position * shift, len(code) - 8)
        data[header + 24:header + 32] = (first_offset + start).to_bytes(8, "little")
        data[header + 32:header + 40] = (len(code) - start).to_bytes(8, "little")
    return bytes(data)


def _decoded_bytes(monkeypatch):
    seen = []
    real = objfile.scan_code
    monkeypatch.setattr(objfile, "scan_code", lambda code, *a, **k: seen.append(len(code)) or real(code, *a, **k))
    return seen


def test_sections_sharing_one_code_range_are_decoded_once(monkeypatch):
    """256 section headers over one block of code: the block is decoded once (not 256 times) and every section
    still gets its statistics, with a warning that they share the range."""
    code = mov64_imm(1, 0) * 63 + exit_insn()
    data = _overlapping(256, code)
    seen = _decoded_bytes(monkeypatch)
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert seen == [len(code)] and len(info.code) == 256 and info.code_complete
    assert info.stats().instructions == 256 * 64 and len([p for p in info.programs if p.kind == "program"]) == 256
    assert any("255 executable sections repeat the file range of another one" in w for w in info.warnings)


def test_distinct_overlapping_ranges_stay_within_the_scan_budget(monkeypatch):
    """Headers over shifting, overlapping ranges of one block: the scan decodes at most the input's size in all;
    the sections left out are counted, warned about, and the statistics are marked as lower bounds."""
    code = mov64_imm(1, 0) * 1023 + exit_insn()
    data = _overlapping(64, code, shift=8)
    seen = _decoded_bytes(monkeypatch)
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert sum(seen) <= objfile.CODE_SCAN_BYTES_PER_INPUT_BYTE * len(data)
    assert info.unscanned_sections > 0 and not info.code_complete
    assert info.unscanned_sections + len(info.code) == 64 and info.unscanned_bytes > 0
    assert any(f"the code of {info.unscanned_sections} executable sections" in w and "at least" in w
               for w in info.warnings)


@pytest.mark.parametrize("seed", range(40))
def test_the_code_scan_is_linear_in_the_input_for_any_layout(seed, monkeypatch):
    """Property: whatever the section headers say (random offsets and sizes, repeated or overlapping), the bytes
    decoded never exceed the input's size, and every executable section is either scanned or counted."""
    import random

    rng = random.Random(seed)
    code = mov64_imm(1, 0) * 255 + exit_insn()
    count = rng.randint(1, 40)
    builder = ElfBuilder()
    indexes = [builder.section("xdp", code if i == 0 else b"") for i in range(count)]
    built = builder.build()
    data = bytearray(built.data)
    base = int.from_bytes(data[built.shoff + 64 * indexes[0] + 24:][:8], "little")
    for index in indexes:
        header = built.shoff + 64 * index
        start = rng.randrange(0, len(code), 8)
        data[header + 24:header + 32] = (base + start).to_bytes(8, "little")
        data[header + 32:header + 40] = rng.randrange(8, len(code) - start + 8, 8).to_bytes(8, "little")
    data = bytes(data)
    seen = _decoded_bytes(monkeypatch)
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert sum(seen) <= len(data)
    unreadable = sum(1 for w in info.warnings if "its code is not scanned" in w)
    assert len(info.code) + info.unscanned_sections + unreadable == count
    listed = sum(len(stats.unsupported) for _index, stats in info.code)
    assert listed <= objfile.MAX_LISTED_UNSUPPORTED


def test_repeated_ranges_keep_the_listed_unsupported_instructions_bounded():
    data = _overlapping(8, insn(0xFF) * 600)
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert sum(len(stats.unsupported) for _index, stats in info.code) == objfile.MAX_LISTED_UNSUPPORTED
    assert info.stats().unsupported_total == 8 * 600
    assert {u.section_index for _index, stats in info.code for u in stats.unsupported} == \
        {index for index, stats in info.code if stats.unsupported}


def test_a_long_license_and_nameless_map_symbols_are_warned_about():
    builder = ElfBuilder()
    builder.section("xdp", exit_insn())
    builder.section("license", b"A" * 300 + b"\0", flags=3)
    builder.section(".maps", b"\0" * 32, flags=3)
    builder.section("maps", b"\0" * 40, flags=3)
    builder.symbol("", ".maps", 0, 16, type=1)
    builder.symbol("named", ".maps", 16, 16, type=1)
    builder.symbol("", ".maps", 0, 0, type=3)  # the section symbol: not a map, no warning
    builder.symbol("", "maps", 0, 20, type=1)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert len(info.license) == objfile.MAX_LICENSE
    assert any("the license is not terminated within 256 bytes" in w for w in info.warnings)
    assert [m.name for m in info.maps] == ["named"]
    assert any(w.startswith("2 map symbols have no name") for w in info.warnings)
    exact = ElfBuilder()
    exact.section("xdp", exit_insn())
    exact.section("license", b"GPL", flags=3)  # no NUL, but nothing is cut
    data = exact.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert info.license == "GPL" and not any("license" in w for w in info.warnings)


@pytest.mark.parametrize("name", NAMES)
def test_golden_objects_raise_no_new_warnings(name):
    data = object_bytes(name)
    info = objfile.analyze(data, elf_records.parse_elf(data))
    assert info.code_complete and not any("license" in w or "map symbols" in w or "repeat the file range" in w
                                          for w in info.warnings)


def test_per_symbol_records_have_no_instance_dictionary():
    """One record per symbol (up to MAX_SYMBOLS): slotted, so a million of them do not carry a dict each."""
    records = (objfile.Program("p", 1, "xdp", 0, 8, "program"), objfile.MapDef("m", 2, ".maps", 0, 8, "btf"),
               objfile.DataSymbol("d", 3, ".data", 0, 4), objfile.Extern("e", 4, True),
               objfile.Unsupported(1, 0, 0xFF, "bad"))
    for record in records:
        assert not hasattr(record, "__dict__"), type(record).__name__
