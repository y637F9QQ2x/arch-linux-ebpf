"""Markdown, plain-text and JSON reports."""

from __future__ import annotations

import json

from arch_linux_ebpf.core import elf_records, objfile, relocs, report
from arch_linux_ebpf.core.errors import MAX_NOTES
from asm import call_helper, call_kfunc, exit_insn, insn, ld_imm64
from elfgen import ElfBuilder
from golden_objects import object_bytes


def _golden(name: str = "el_v4"):
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    sites, others, _warnings = relocs.join(data, elf)
    return info, sites, others


def test_markdown_report_of_a_golden_object():
    info, sites, others = _golden()
    text = report.markdown_report("Linux eBPF Architecture: x.o", "x.o", info, sites, others, report.ApplySummary(),
                                  "Use btf-import.", lambda index: 0x1000 * index)
    assert text.startswith("# Linux eBPF Architecture: x.o\n")
    assert "Report only: nothing in the view was changed." in text
    for heading in ("## Object", "## Programs", "## Sub-programs", "## Maps", "## Global data", "## Helpers used",
                    "## Kernel functions and externs", "## Relocations", "## Unsupported instructions"):
        assert heading in text, heading
    assert "| trace_open | kprobe/do_sys_open | KPROBE | do_sys_open |" in text
    assert "| legacy_map | maps | legacy bpf_map_def | 20 | HASH | 4 | 8 | 128 |" in text
    assert "| 1 | bpf_map_lookup_elem | 2 | void *bpf_map_lookup_elem(struct bpf_map *map, const void *key) |" in text
    assert "| bpf_rcu_read_lock | kernel function | 1 |" in text
    assert "Every instruction decoded." in text and "Use btf-import." in text
    assert "## Changes" not in text and "License: GPL" in text
    assert "0x3000 (kprobe/do_sys_open+0x0)" in text
    plain = report.plaintext_report("t", "x.o", info, sites, others, report.ApplySummary())
    assert "`" not in plain and "## Programs" in plain


def test_changes_skips_notes_and_unsupported():
    builder = ElfBuilder(machine=3)
    builder.section("weird/section", call_helper(7000) + call_helper(1) + call_kfunc(5) + ld_imm64(1, 2, src=1) +
                    insn(0x20, imm=1) + insn(0xBF, 1, 2, 1, 0) + insn(0xFF) * 3 + exit_insn())
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    summary = report.ApplySummary(report_only=False, functions_created=2, patches_applied=3,
                                  skipped=[("xdp+0x8", "not mapped")], notes=["a | note"])
    text = report.markdown_report("t", "s", info, (), (("R_BPF_64_ABS64 in .BTF", 2),), summary)
    assert "## Changes" in text and "- Functions created: 2" in text and "| xdp+0x8 | not mapped |" in text
    assert "1 relocations were not applied" in text
    assert "3 instructions could not be decoded." in text and "| weird/section+0x40 | 0xff |" in text
    assert "| 7000 | unknown | 1 | - |" in text and "| kfunc#5 | kfunc call by BTF ID | 1 |" in text
    assert "1 legacy packet loads" in text and "1 addr_space_cast" in text and "1 map_fd" in text
    assert "a \\| note" in text and "not EM_BPF" in text and "| weird_section |" in text
    assert "2 R_BPF_64_ABS64 in .BTF" in text and "No code relocations." in text
    cancelled = report.markdown_report("t", "s", info, (), (), report.ApplySummary(report_only=False,
                                                                                    cancelled=True))
    assert "was cancelled" in cancelled


def test_listing_caps_say_how_many_there_are(monkeypatch):
    monkeypatch.setattr(report, "MAX_ROWS", 2)
    builder = ElfBuilder()
    builder.section("xdp", insn(0xFF) * 5)
    data = builder.build().data
    elf = elf_records.parse_elf(data)
    info = objfile.analyze(data, elf)
    summary = report.ApplySummary(report_only=False, notes=[f"note {i}" for i in range(4)])
    text = report.markdown_report("t", "s", info, (), (), summary)
    assert "5 unsupported instructions in total; the first 2 are listed" in text
    assert "- 4 notes in total; the first 2 are listed." in text


def test_json_report_is_metadata_safe():
    info, sites, others = _golden("eb_v4")
    summary = report.ApplySummary(report_only=False, skipped=[("a", "b")], notes=["n"])
    result = report.json_report("x.o", info, sites, others, summary, lambda index: 0x10_0000 + index)
    assert json.loads(json.dumps(result)) == result
    assert result["version"] == report.REPORT_VERSION and result["elf"]["big_endian"] is True
    programs = {p["name"]: p for p in result["programs"]}
    assert programs["xdp_drop"]["section"] == "xdp" and "address" in programs["xdp_drop"]
    assert {m["name"] for m in result["maps"]} == {"counts", "totals", "legacy_map"}
    assert {h["name"] for h in result["helpers"]} >= {"bpf_map_lookup_elem", "bpf_trace_printk"}
    assert result["changes"]["skipped"] == [{"where": "a", "why": "b"}] and result["notes"] == ["n"]

    def walk(value):
        if isinstance(value, dict):
            assert all(isinstance(k, str) for k in value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        else:
            assert value is None or isinstance(value, (str, int, bool))
            if isinstance(value, int) and not isinstance(value, bool):
                assert -(1 << 63) <= value < (1 << 64)
    walk(result)
    unmapped = report.json_report("x.o", info, sites, others, summary)
    assert "address" not in unmapped["programs"][0]
    partial = report.json_report("x.o", info, sites, others, summary, lambda index: None)
    assert "address" not in partial["relocations"][0]


def test_plain_and_cells():
    assert report.plain("a\x00b\nc") == "a b c"
    assert report.plain("x" * 10, 5) == "xx..."
    assert report._cell("a|b`c<d") == "a\\|b'c&lt;d"


def test_the_unsupported_footer_counts_every_instruction(monkeypatch):
    """More unsupported instructions than the JSON report lists: the footer gives the real total."""
    monkeypatch.setattr(report, "MAX_ROWS", 3)
    monkeypatch.setattr(objfile, "MAX_LISTED_UNSUPPORTED", 5)
    builder = ElfBuilder()
    builder.section("xdp", insn(0xFF) * 40)
    data = builder.build().data
    info = objfile.analyze(data, elf_records.parse_elf(data))
    stats = info.stats()
    assert stats.unsupported_total == 40 and len(stats.unsupported) == 5
    text = report.markdown_report("t", "s", info, (), (), report.ApplySummary())
    assert "40 instructions could not be decoded; the first 5 are listed." in text
    assert "40 unsupported instructions in total; the first 3 are listed (the JSON report lists the first 5)." \
        in text
    assert "all are in the JSON report" not in text
    result = report.json_report("s", info, (), (), report.ApplySummary())
    assert result["unsupported_total"] == 40 and len(result["unsupported"]) == 5


def test_notes_in_the_json_report_are_bounded():
    info, sites, others = _golden()
    summary = report.ApplySummary(report_only=False, notes=[f"note {i}" for i in range(MAX_NOTES * 3)])
    result = report.json_report("x.o", info, sites, others, summary)
    assert len(result["notes"]) == MAX_NOTES + 1 and result["notes_total"] == MAX_NOTES * 3
    assert result["notes"][-1].startswith(f"{MAX_NOTES * 2} more warnings")
    text = report.markdown_report("t", "s", info, sites, others, summary)
    assert f"- {MAX_NOTES * 3} notes in total; the first {report.MAX_ROWS} are listed." in text


# bounded JSON report

_JSON_LISTS = ("programs", "maps", "data", "helpers", "kfuncs", "externs", "relocations", "other_relocations")


def test_every_json_list_is_bounded_and_counted(monkeypatch):
    """Each list of the stored report keeps at most MAX_JSON_ITEMS entries, and its total says how many exist."""
    info, sites, others = _golden()
    others = tuple((f"R_BPF_64_ABS64 in .sec{i}", 1) for i in range(5))
    summary = report.ApplySummary(report_only=False)
    for index in range(7):
        summary.skip(f"xdp+{index:#x}", "why")
    full = report.json_report("x.o", info, sites, others, summary)
    assert full["truncated"] == [] and not any(n.startswith("JSON report") for n in full["notes"])
    monkeypatch.setattr(report, "MAX_JSON_ITEMS", 2)
    result = report.json_report("x.o", info, sites, others, summary)
    assert json.loads(json.dumps(result)) == result
    for key in _JSON_LISTS:
        assert len(result[key]) == min(2, len(full[key])) and result[f"{key}_total"] == len(full[key])
        assert result[key] == full[key][:2]
        cut = f"{key}: {len(full[key])} entries, the first 2 are listed"
        assert (cut in result["truncated"]) == (len(full[key]) > 2)
    assert len(result["changes"]["skipped"]) == 2 and result["changes"]["skipped_total"] == 7
    assert "changes.skipped: 7 entries, the first 2 are listed" in result["truncated"]
    assert all(f"JSON report: {text}" in result["notes"] for text in result["truncated"])
    assert len(result["unsupported"]) <= 2


def test_skipped_changes_are_kept_bounded_and_counted(monkeypatch):
    monkeypatch.setattr(report, "MAX_SKIPPED", 3)
    summary = report.ApplySummary(report_only=False)
    for index in range(10):
        summary.skip(f"xdp+{index:#x}", "not mapped")
    assert len(summary.skipped) == 3 and summary.skipped_total == 10 and summary.skipped_dropped == 7
    info, sites, others = _golden()
    text = report.markdown_report("t", "s", info, sites, others, summary)
    assert "10 relocations were not applied:" in text
    assert "10 skipped relocations in total; the first 3 are listed (the JSON report lists the first 3)." in text
    result = report.json_report("x.o", info, sites, others, summary)
    assert result["changes"]["skipped_total"] == 10 and len(result["changes"]["skipped"]) == 3
    assert "changes.skipped: 10 entries, the first 3 are listed" in result["truncated"]


def test_the_markdown_footer_says_when_the_json_list_is_cut(monkeypatch):
    monkeypatch.setattr(report, "MAX_ROWS", 1)
    info, sites, others = _golden()
    text = report.markdown_report("t", "s", info, sites, others, report.ApplySummary())
    assert "are listed (all are in the JSON report)." in text
    monkeypatch.setattr(report, "MAX_JSON_ITEMS", 2)
    text = report.markdown_report("t", "s", info, sites, others, report.ApplySummary())
    assert f"code relocations in total; the first 1 are listed (the JSON report lists at most 2 entries per list)." \
        in text
    assert "2 sub-programs in total; the first 1 are listed (the JSON report lists at most 2 entries" in text
    # only the two externs still fit the JSON lists whole
    assert text.count("all are in the JSON report") == 1
    assert "2 externs in total; the first 1 are listed (all are in the JSON report)." in text


def test_failed_changes_are_listed_bounded_and_counted(monkeypatch):
    monkeypatch.setattr(report, "MAX_SKIPPED", 3)
    info, sites, others = _golden()
    summary = report.ApplySummary(report_only=False)
    for index in range(10):
        summary.fail(f"0x{index:x}", "set_comment_at: refused")
    assert len(summary.failed) == 3 and summary.failed_total == 10 and summary.failed_dropped == 7
    text = report.markdown_report("t", "s", info, sites, others, summary)
    assert "## Failed changes" in text and "Binary Ninja failed to make 10 changes" in text
    assert "10 failed changes in total; the first 3 are listed" in text
    result = report.json_report("s", info, sites, others, summary)
    assert result["changes"]["failed_total"] == 10 and len(result["changes"]["failed"]) == 3
    assert result["changes"]["failed"][0] == {"where": "0x0", "why": "set_comment_at: refused"}
    assert "changes.failed: 10 entries, the first 3 are listed" in result["truncated"]
    json.dumps(result)
    clean = report.markdown_report("t", "s", info, sites, others, report.ApplySummary(report_only=False))
    assert "## Failed changes" not in clean


def test_a_cancelled_pass_reports_no_changes():
    info, sites, others = _golden()
    summary = report.ApplySummary(report_only=False, cancelled=True, functions_created=4)
    text = report.markdown_report("t", "s", info, sites, others, summary)
    assert "was cancelled" in text and "view is as it was" in text and "## Changes" not in text


# fourth inspection fixes


def _others(count: int):
    return tuple((f"type {100 + index} in .rel.data", 1) for index in range(count))


def test_relocations_outside_code_are_a_bounded_table():
    """One distinct relocation type per entry used to make one unbounded line; now a table of MAX_ROWS rows."""
    info, sites, _others_found = _golden()
    others = _others(5000)
    text = report.markdown_report("t", "s", info, sites, others, report.ApplySummary())
    assert "5000 relocations outside code (not applied), by type and section:" in text
    assert text.count("in .rel.data |") == report.MAX_ROWS
    assert f"5000 kinds of relocations outside code in total; the first {report.MAX_ROWS} are listed" in text
    assert len(text) < 200_000 and len(report.plaintext_report("t", "s", info, sites, others,
                                                               report.ApplySummary())) < 200_000


def test_every_markdown_list_is_bounded_for_any_input_size():
    """Property over the report's inputs: however many programs, maps, globals, externs, relocations, other
    relocations, skipped and failed changes and notes there are, the Markdown report grows by at most a bounded
    number of lines (MAX_ROWS rows per table plus fixed text), never with the input."""
    import dataclasses

    info, sites, _o = _golden()

    def scaled(factor: int) -> str:
        programs = tuple(dataclasses.replace(info.programs[0], name=f"p{i}") for i in range(factor))
        maps = tuple(dataclasses.replace(info.maps[0], name=f"m{i}") for i in range(factor))
        data = tuple(dataclasses.replace(info.data_symbols[0], name=f"d{i}") for i in range(factor))
        big = dataclasses.replace(info, programs=programs, maps=maps, data_symbols=data,
                                  warnings=tuple(f"w{i}" for i in range(factor)))
        many_sites = tuple(dataclasses.replace(sites[0], offset=8 * i, kind="extern_call", symbol_name=f"x{i}")
                           for i in range(factor))
        summary = report.ApplySummary(report_only=False)
        for i in range(factor):
            summary.skip(f"s{i}", "why")
            summary.fail(f"f{i}", "what")
            summary.notes.append(f"n{i}")
        return report.markdown_report("t", "s", big, many_sites, _others(factor), summary)

    small, large = scaled(report.MAX_ROWS + 1), scaled(20 * report.MAX_ROWS)
    assert len(large.splitlines()) == len(small.splitlines())
    assert len(large) < 2 * len(small)


def test_unscanned_code_is_reported_as_lower_bounds():
    import dataclasses

    info, sites, others = _golden()
    partial = dataclasses.replace(info, unscanned_sections=3, unscanned_bytes=96)
    text = report.markdown_report("t", "s", partial, sites, others, report.ApplySummary())
    assert f"- at least {info.stats().instructions} instructions in {len(info.code)} executable sections (3 more " \
           "were not scanned, see Notes)" in text
    assert "3 executable sections were not scanned; the counts below are lower bounds." in text
    assert "Every scanned instruction decoded." in text
    stored = report.json_report("s", partial, sites, others, report.ApplySummary())
    assert (stored["code_complete"], stored["unscanned_sections"], stored["unscanned_bytes"]) == (False, 3, 96)
    full = report.json_report("s", info, sites, others, report.ApplySummary())
    assert full["code_complete"] and full["unscanned_sections"] == 0
    summary = report.ApplySummary(report_only=False, read_only_marked=2)
    assert "- Read-only globals marked volatile: 2" in report.markdown_report("t", "s", info, sites, others, summary)
    assert report.json_report("s", info, sites, others, summary)["changes"]["read_only_marked"] == 2
