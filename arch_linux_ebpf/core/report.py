"""Markdown, plain-text and JSON reports of an eBPF object and of what an annotation pass did."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import islice
from types import MappingProxyType
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from . import helpers, isa
from .errors import BoundedNotes, polled
from .objfile import ObjectInfo
from .relocs import RelocSite

__all__ = ["ApplySummary", "COMPILED_DEFAULT_NOTE", "Completeness", "count_text", "LIST_SOURCES",
           "LOADER_SETTABLE_MAP_FIELDS", "LOADER_SETTABLE_PROGRAM_FIELDS", "PROGRAM_DEFAULT_NOTE", "REPORT_VERSION",
           "bounded_text", "describe", "json_report", "loader_settable_fields", "markdown_report", "plain",
           "plaintext_of", "plaintext_report", "program_tag_text"]

REPORT_VERSION = 1
#: Rows listed per table in the Markdown report (the counts always cover everything).
MAX_ROWS = 500
#: Entries kept per list of the JSON report (stored in the view's metadata); ``<list>_total`` counts them all.
MAX_JSON_ITEMS = 10000
#: Skipped changes an :class:`ApplySummary` keeps (``skipped_total`` counts them all); also the limit of its
#: list of changes Binary Ninja failed to make (``failed_total`` counts them all).
MAX_SKIPPED = 10000
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
#: Fields of a legacy ``struct bpf_map_def`` that user space may change before the program is loaded
#: (libbpf's ``bpf_map__set_type``, ``set_key_size``, ``set_value_size``, ``set_max_entries`` and
#: ``set_map_flags``): the object holds only their compiled defaults, never a value known at run time.
LOADER_SETTABLE_MAP_FIELDS = ("map_type", "key_size", "value_size", "max_entries", "map_flags")
#: The caveat every report shows beside those fields (the Markdown table and the JSON ``maps`` entries).
COMPILED_DEFAULT_NOTE = ("the type, key size, value size, max entries and flags of a legacy bpf_map_def map are "
                         "compiled defaults: libbpf lets user space change each of them before load "
                         "(bpf_map__set_type, bpf_map__set_key_size, bpf_map__set_value_size, "
                         "bpf_map__set_max_entries, bpf_map__set_map_flags), so they are not run-time facts")
#: Fields of a program that libbpf derives from its section name and that user space may change before load
#: (``bpf_program__set_type``, ``set_expected_attach_type``, ``set_attach_target`` and ``set_flags`` for
#: sleepable): the object holds only the section name's defaults, never a value known at run time.
LOADER_SETTABLE_PROGRAM_FIELDS = ("prog_type", "attach_type", "attach_target", "sleepable")
#: The caveat every report shows beside those fields (the Markdown table, the JSON ``programs`` entries, the tag).
PROGRAM_DEFAULT_NOTE = ("the program type, expected attach type, attach target and sleepable flag of a program are "
                        "defaults derived from its section name: libbpf lets user space change each of them before "
                        "load (bpf_program__set_type, bpf_program__set_expected_attach_type, "
                        "bpf_program__set_attach_target, bpf_program__set_flags), so they are not run-time facts")


@dataclass
class ApplySummary:
    """What an annotation pass changed (all zero for a report that changes nothing).

    ``skipped`` lists relocations the pass did not apply (by design: unmapped,
    already changed, refused); ``failed`` lists single changes (a symbol, a
    comment, a tag, a stub, ...) whose Binary Ninja call raised: each is
    skipped, and the rest of the pass is still applied.  ``cancelled`` is set
    when the pass was cancelled (and its changes undone).
    """

    report_only: bool = True
    functions_created: int = 0
    symbols_defined: int = 0
    tags_added: int = 0
    comments: int = 0
    data_refs: int = 0
    patches_applied: int = 0
    helper_stubs: int = 0
    extern_stubs: int = 0
    skipped: List[Tuple[str, str]] = field(default_factory=list)  # (where, why); the first MAX_SKIPPED
    notes: List[str] = field(default_factory=list)
    cancelled: bool = False
    skipped_dropped: int = 0
    failed: List[Tuple[str, str]] = field(default_factory=list)  # (where, what failed); the first MAX_SKIPPED
    failed_dropped: int = 0
    #: Read-only globals (``const volatile`` configuration) newly typed ``volatile`` so that their compiled
    #: defaults are not folded into the IL as constants.
    read_only_marked: int = 0

    def skip(self, where: str, why: str) -> None:
        """Record a change that was not made (the first ``MAX_SKIPPED`` are kept, the rest only counted)."""
        if len(self.skipped) < MAX_SKIPPED:
            self.skipped.append((where, why))
        else:
            self.skipped_dropped += 1

    @property
    def skipped_total(self) -> int:
        """How many changes were skipped, listed or not."""
        return len(self.skipped) + self.skipped_dropped

    def fail(self, where: str, why: str) -> None:
        """Record a change Binary Ninja failed to make (the first ``MAX_SKIPPED`` are kept, the rest counted)."""
        if len(self.failed) < MAX_SKIPPED:
            self.failed.append((where, why))
        else:
            self.failed_dropped += 1

    @property
    def failed_total(self) -> int:
        """How many changes failed, listed or not."""
        return len(self.failed) + self.failed_dropped


def plain(text, limit: int = 300) -> str:
    """``text`` without control characters, cut to ``limit`` characters."""
    cleaned = _CONTROL.sub(" ", str(text))
    return cleaned if len(cleaned) <= limit else cleaned[:max(0, limit - 3)] + "..."


#: Characters of an exception's text in any log line, note or message (see :func:`describe`).
MAX_EXCEPTION_TEXT = 200
#: Characters of a traceback in a log line (see :func:`bounded_text`).
MAX_TRACEBACK_TEXT = 8000


def describe(exc: BaseException, limit: int = MAX_EXCEPTION_TEXT) -> str:
    """The one rendering of an exception for a log line, note or message: one line, at most ``limit`` characters,
    its type name when it has no text (or its text cannot be read)."""
    try:
        text = str(exc)
    except Exception:  # an exception whose __str__ raises
        text = ""
    return plain(text or type(exc).__name__, limit)


def bounded_text(text, limit: int = MAX_TRACEBACK_TEXT) -> str:
    """``text`` (a traceback, say) cut to ``limit`` characters, its lines kept."""
    text = str(text)
    return text if len(text) <= limit else text[:max(0, limit - 3)] + "..."


def _cell(text, limit: int = 120) -> str:
    return plain(text, limit).replace("\\", "\\\\").replace("|", "\\|").replace("`", "'").replace("<", "&lt;")


def count_text(count: int, complete: bool) -> str:
    """The one rendering of every count the reports print: ``"N"`` when everything was read, ``"at least N"`` when a
    cap, budget or ignored table left part of the input unread (the count is then a lower bound)."""
    return str(count) if complete else f"at least {count}"


#: What each list of the reports is derived from: a list is exact only when every one of these was read in full
#: (:meth:`Completeness.covers`).  Programs, sub-programs, maps, global data and externs come from the symbol table;
#: helper and kfunc calls from the code scan; the extern references of code from the relocations (whose symbols
#: come from the symbol table) and the kfunc calls.  Every table of the Markdown report and every list of the JSON
#: report names its key here, so no list derived from a part of the input that was not read prints an exact count.
LIST_SOURCES = MappingProxyType({
    "programs": ("symbols",), "subprograms": ("symbols",), "maps": ("symbols",), "data": ("symbols",),
    "externs": ("symbols",), "helpers": ("code",), "kfuncs": ("code",), "module_kfuncs": ("code",),
    "extern_references": ("symbols", "relocations", "code"), "relocations": ("relocations",),
    "other_relocations": ("relocations",), "unsupported": ("code",),
})


@dataclass(frozen=True)
class Completeness:
    """Which counts of a report are exact: ``symbols`` and ``relocations`` (every entry of the file was read),
    ``code`` (every executable section was scanned).  :data:`LIST_SOURCES` says which of them each list needs."""

    symbols: bool = True
    relocations: bool = True
    code: bool = True

    @classmethod
    def of(cls, info: ObjectInfo) -> "Completeness":
        elf = info.elf
        return cls(bool(getattr(elf, "symbols_complete", True)), bool(getattr(elf, "relocations_complete", True)),
                   info.code_complete)

    def covers(self, key: str) -> bool:
        """Whether the list ``key`` (a :data:`LIST_SOURCES` key) was derived from input read in full."""
        return all(getattr(self, source) for source in LIST_SOURCES[key])

    @property
    def externs(self) -> bool:
        return self.covers("extern_references")


def _where(name: str, offset: int, address: Optional[int]) -> str:
    text = f"{name}+{offset:#x}"
    return text if address is None else f"{address:#x} ({text})"


def _first_rows(items: Iterable, make: Callable[[object], Tuple], cancelled: Optional[Callable[[], bool]],
                where: str, keep: Callable[[object], bool] = lambda item: True) -> Tuple[List[Tuple], int]:
    """``(rows of the first MAX_ROWS kept items, how many items are kept)``: the one pass of every report table over
    input-sized data (programs, sites, ...).  Only the listed rows are built, every item costs O(1) beyond that,
    and the pass polls ``cancelled``."""
    rows: List[Tuple] = []
    total = 0
    for item in polled(items, cancelled, where):
        if keep(item):
            if len(rows) < MAX_ROWS:
                rows.append(make(item))
            total += 1
    return rows, total


def _table(lines: List[str], header: Tuple[str, ...], rows: List[Tuple], what: str,
           total: Optional[int] = None, json_entries: Optional[int] = None,
           json_listed: Optional[int] = None, complete: bool = True) -> None:
    """A Markdown table of at most ``MAX_ROWS`` of ``rows`` (which may hold only the first rows); ``total`` counts
    the rows that exist; ``json_listed`` is how many of them the JSON report lists (all by default, cut to
    ``MAX_JSON_ITEMS``); ``json_entries`` is the length of the JSON list holding them when it holds other entries
    too."""
    total = len(rows) if total is None else max(total, len(rows))
    listed = total if json_listed is None else json_listed
    if not rows:
        if not total:
            lines.append(f"No {what}." if complete else f"No {what} among those read (not all were read, see Notes).")
        else:
            lines.append(f"{count_text(total, complete)} {what}; none is listed.")
        lines.append("")
        return
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    shown = min(len(rows), MAX_ROWS)
    for row in rows[:shown]:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    if total <= shown and not complete:  # every row is listed, but the rows read are only part of what exists
        lines.append("")
        lines.append(f"{count_text(total, complete)} {what} (not all were read, see Notes).")
    if total > shown:
        entries = listed if json_entries is None else json_entries
        if listed == total and entries <= MAX_JSON_ITEMS:
            in_json = "all are in the JSON report"
        elif listed < total and entries <= MAX_JSON_ITEMS:
            in_json = f"the JSON report lists the first {listed}"
        else:
            in_json = f"the JSON report lists at most {MAX_JSON_ITEMS} entries per list"
        lines.append("")
        lines.append(f"{count_text(total, complete)} {what} in total; the first {shown} are listed ({in_json}).")
    lines.append("")


def _notes(info: ObjectInfo, summary: ApplySummary) -> BoundedNotes:
    """The input's warnings and the pass's notes, bounded (each list keeps the count of what it dropped)."""
    notes = BoundedNotes()
    notes.extend(info.warnings)
    notes.extend(summary.notes)
    return notes


def loader_settable_fields(record) -> Tuple[str, ...]:
    """The one provenance rule of every loader-settable field: which fields of ``record`` (a map, whose
    :data:`LOADER_SETTABLE_MAP_FIELDS` are compiled defaults, or a program, whose
    :data:`LOADER_SETTABLE_PROGRAM_FIELDS` are the section name's defaults) the reports show and must label as
    defaults the loader may change."""
    fields = LOADER_SETTABLE_PROGRAM_FIELDS if hasattr(record, "prog_type") else LOADER_SETTABLE_MAP_FIELDS
    return tuple(name for name in fields if _shown(getattr(record, name, None)))


def _shown(value) -> bool:
    """Whether a report shows ``value`` (a field that was not decoded, an empty text or a False flag is not)."""
    return value is not None and value is not False and value != ""


#: Characters of a program tag's text (the section name and attach target are input-sized).
MAX_TAG_TEXT = 300


def program_tag_text(program) -> str:
    """The text of the "eBPF program" tag written into a view: the program type, section and attach target,
    labelled as the section name's defaults (see :data:`PROGRAM_DEFAULT_NOTE`), bounded."""
    target = f" {program.attach_target}" if program.attach_target else ""
    text = f"{program.prog_type or 'UNKNOWN'} {program.section_name}{target}".strip()
    return plain(text + " (section-name defaults; user space may change them before load)", MAX_TAG_TEXT)


def _program_name(program) -> str:
    """A program's name as the report shows it: a placeholder made up for a symbol whose name could not be read is
    marked so (a section without function symbols is named after the section, which is not marked)."""
    if program.placeholder and program.from_symbol:
        return f"{program.name} (name not read)"
    return program.name


def _address_of(section_address: Optional[Callable[[int], Optional[int]]], index: int,
                offset: int) -> Optional[int]:
    if section_address is None:
        return None
    base = section_address(index)
    return None if base is None else base + offset


def markdown_report(title: str, source: str, info: ObjectInfo, sites: Tuple[RelocSite, ...],
                    others: Tuple[Tuple[str, int], ...], summary: ApplySummary, btf_hint: str = "",
                    section_address: Optional[Callable[[int], Optional[int]]] = None,
                    cancelled: Optional[Callable[[], bool]] = None) -> str:
    """The Markdown report.  Every pass over input-sized data (programs, sites, externs) goes through
    :func:`_first_rows` or :func:`errors.polled`: only the listed rows are built and ``cancelled`` is polled."""
    elf = info.elf
    stats = info.stats(cancelled)
    known = Completeness.of(info)
    lines = [f"# {_cell(title, 200)}", "", f"Source: `{_cell(source, 300)}`", ""]
    if summary.report_only:
        lines += ["Report only: nothing in the view was changed.", ""]
    elif summary.cancelled:
        lines += ["The annotation was cancelled; the changes made so far were undone, so the view is as it was.",
                  ""]
    lines += ["## Object", "",
              f"- ELF{elf.elf_class}, {'big' if elf.big_endian else 'little'} endian, e_machine {elf.machine}"
              + ("" if info.is_ebpf else " (not EM_BPF)"),
              f"- {len(elf.sections)} sections, {count_text(len(elf.symbols), known.symbols)} symbols, "
              f"{count_text(len(elf.relocations), known.relocations)} relocations",
              f"- License: {_cell(info.license) if info.license else 'none'}",
              f"- {'' if info.code_complete else 'at least '}{stats.instructions} instructions in {len(info.code)} "
              "executable sections"
              + ("" if info.code_complete else f" ({info.sections_not_scanned} more were not scanned, see Notes)")]
    if info.has_btf:
        lines.append(f"- BTF type information: present{' with .BTF.ext' if info.has_btf_ext else ''}. "
                     f"{btf_hint}".rstrip())
    lines.append("")
    lines += ["## Programs", ""]
    if not known.symbols:
        lines += [LOWER_BOUND_SYMBOLS, ""]
    rows, total = _first_rows(info.programs, lambda p: (
        _program_name(p), p.section_name, (p.prog_type or "?") + (" (sleepable)" if p.sleepable else ""),
        p.attach_target or "-", _where(p.section_name, p.offset, _address_of(section_address, p.section_index,
                                                                               p.offset)), p.size),
        cancelled, "writing the report (programs)", lambda p: p.kind == "program")
    _table(lines, ("Name", "Section", "Program type (default)", "Attach target (default)", "Where", "Size"), rows,
           "programs", total, json_entries=len(info.programs), complete=known.covers("programs"))
    if any(p.kind == "program" and loader_settable_fields(p)
           for p in polled(info.programs, cancelled, "writing the report (program notes)")):
        lines += ["Section-name defaults: " + PROGRAM_DEFAULT_NOTE + ".", ""]
    lines += ["## Sub-programs", ""]
    rows, total = _first_rows(info.programs, lambda p: (
        _program_name(p), p.section_name, "global" if p.is_global else "static",
        _where(p.section_name, p.offset, _address_of(section_address, p.section_index, p.offset)), p.size),
        cancelled, "writing the report (sub-programs)", lambda p: p.kind == "subprogram")
    _table(lines, ("Name", "Section", "Binding", "Where", "Size"), rows, "sub-programs", total,
           json_entries=len(info.programs), complete=known.covers("subprograms"))
    lines += ["## Maps", ""]
    rows, total = _first_rows(info.maps, lambda m: (
        m.name, m.section_name, "BTF" if m.kind == "btf" else "legacy bpf_map_def", m.size, m.map_type or "-",
        "-" if m.key_size is None else m.key_size, "-" if m.value_size is None else m.value_size,
        "-" if m.max_entries is None else m.max_entries), cancelled, "writing the report (maps)")
    _table(lines, ("Name", "Section", "Definition", "Size", "Type (default)", "Key (default)", "Value (default)",
                   "Max entries (default)"), rows, "maps", total, complete=known.covers("maps"))
    if any(loader_settable_fields(m) for m in polled(info.maps, cancelled, "writing the report (map notes)")):
        lines += ["Compiled defaults: " + COMPILED_DEFAULT_NOTE + ".", ""]
    if any(m.kind == "btf" for m in polled(info.maps, cancelled, "writing the report (map notes)")):
        lines += ["The key, value and type of BTF-defined maps are encoded in the object's BTF. " + btf_hint, ""]
    lines += ["## Global data", ""]
    rows, total = _first_rows(info.data_symbols, lambda d: (d.name, d.section_name, f"{d.offset:#x}", d.size),
                              cancelled, "writing the report (global data)")
    _table(lines, ("Name", "Section", "Offset", "Size"), rows, "global variables", total,
           complete=known.covers("data"))
    lines += ["## Helpers used", ""]

    def helper_row(item) -> Tuple:
        found = helpers.helper(item[0])
        return (item[0], found.name if found else "unknown", count_text(item[1], known.code),
                found.prototype if found else "-")

    if not known.code:
        lines += [LOWER_BOUND_CODE, ""]
    rows, total = _first_rows(stats.helper_calls, helper_row, cancelled, "writing the report (helpers)")
    _table(lines, ("ID", "Helper", "Calls", "Prototype"), rows, "helper calls", total,
           complete=known.covers("helpers"))
    externs = _extern_calls(sites, cancelled)
    lines += ["## Kernel functions and externs", ""]
    if not known.externs:
        lines += [LOWER_BOUND_EXTERNS, ""]
    items = ([("extern", key, count) for key, count in externs.items()]
             + [("kfunc", imm, count) for imm, count in stats.kfunc_calls]
             + [("module", key, count) for key, count in stats.module_kfunc_calls])
    rows, total = _first_rows(items, _extern_row(known), cancelled, "writing the report (externs)")
    _table(lines, ("Name", "Kind", "References"), rows, "externs", total,
           json_entries=max(len(info.externs), len(stats.kfunc_calls), len(stats.module_kfunc_calls)),
           complete=known.externs)
    lines += ["## Relocations", ""]
    kinds: Dict[str, int] = {}
    for site in polled(sites, cancelled, "writing the report (relocation kinds)"):
        kinds[site.kind] = kinds.get(site.kind, 0) + 1
    if not known.relocations:
        lines += [LOWER_BOUND_RELOCATIONS, ""]
    if kinds:  # an empty list is said once, by the table below
        lines.append(", ".join(f"{count_text(count, known.relocations)} {kind}"
                               for kind, count in sorted(kinds.items())))
        lines.append("")
    rows = [(_where(s.section_name, s.offset, _address_of(section_address, s.section_index, s.offset)), s.type_name,
             s.kind, s.target_name or s.symbol_name or "?")
            for s in polled(islice(sites, MAX_ROWS), cancelled, "writing the report (relocations)")]
    _table(lines, ("Where", "Type", "Kind", "Target"), rows, "code relocations", len(sites),
           complete=known.covers("relocations"))
    if others:
        outside = sum(count for _key, count in polled(others, cancelled, 'writing the report'))
        lines += [f"{count_text(outside, known.relocations)} relocations outside code (not applied), by type and "
                  "section:", ""]
        rows, total = _first_rows(others, lambda item: (f"{count_text(item[1], known.relocations)} {item[0]}",),
                                  cancelled, "writing the report (relocations outside code)")
        _table(lines, ("Count, type and section",), rows, "kinds of relocations outside code", total,
               complete=known.covers("other_relocations"))
    lines += ["## Unsupported instructions", ""]
    if not info.code_complete:
        lines += [f"{info.sections_not_scanned} executable sections were not scanned; the counts below are lower "
                  "bounds.", ""]
    if stats.unsupported_total:
        section_names = {s.index: s.name for s in elf.sections}
        lines.append(f"{count_text(stats.unsupported_total, known.covers('unsupported'))} instructions could not "
                     "be decoded"
                     + ("" if len(stats.unsupported) >= stats.unsupported_total else
                        f"; the first {len(stats.unsupported)} are listed") + ".")
        lines.append("")
        _table(lines, ("Where", "Opcode", "Reason"),
               [(_where(section_names.get(u.section_index, "?"), u.offset,
                        _address_of(section_address, u.section_index, u.offset)), f"0x{u.opcode:02x}", u.reason)
                for u in stats.unsupported], "unsupported instructions", stats.unsupported_total,
               json_listed=min(len(stats.unsupported), MAX_JSON_ITEMS), complete=known.covers("unsupported"))
    else:
        lines += ["Every instruction decoded." if info.code_complete else "Every scanned instruction decoded.", ""]
    notes = []
    if stats.legacy_loads:
        notes.append(f"{stats.legacy_loads} legacy packet loads (LD_ABS/LD_IND) lift as unimplemented.")
    if stats.address_space_casts:
        notes.append(f"{stats.address_space_casts} addr_space_cast instructions lift as unimplemented.")
    pseudo = [f"{count} {form}" for form, count in stats.pseudo_loads if form not in ("imm64", "func")]
    if pseudo:
        notes.append("LD_IMM64 pseudo forms without a static value (lifted as unimplemented): " + ", ".join(pseudo))
    if not summary.report_only and not summary.cancelled:
        lines += ["## Changes", "",
                  f"- Functions created: {summary.functions_created}",
                  f"- Symbols defined: {summary.symbols_defined}",
                  f"- Tags added: {summary.tags_added}",
                  f"- Comments: {summary.comments}, data references: {summary.data_refs}",
                  f"- Relocations applied: {summary.patches_applied}",
                  f"- Stubs: {summary.helper_stubs} helpers, {summary.extern_stubs} externs",
                  f"- Read-only globals marked volatile: {summary.read_only_marked}", ""]
        if summary.skipped_total:
            lines += [f"{summary.skipped_total} relocations were not applied:", ""]
            _table(lines, ("Where", "Why"), summary.skipped[:MAX_ROWS], "skipped relocations", summary.skipped_total,
                   json_listed=min(len(summary.skipped), MAX_JSON_ITEMS))
        if summary.failed_total:
            lines += ["## Failed changes", "",
                      f"Binary Ninja failed to make {summary.failed_total} changes; each was skipped and the rest "
                      "of the annotation was applied:", ""]
            _table(lines, ("Where", "What failed"), summary.failed[:MAX_ROWS], "failed changes",
                   summary.failed_total, json_listed=min(len(summary.failed), MAX_JSON_ITEMS))
    found = _notes(info, summary)
    total = len(notes) + found.total
    notes += list(found.items)
    if notes:
        lines += ["## Notes", ""] + [f"- {_cell(note, 500)}" for note in notes[:MAX_ROWS]]
        if total > min(len(notes), MAX_ROWS):
            lines.append(f"- {total} notes in total; the first {min(len(notes), MAX_ROWS)} are listed.")
        lines.append("")
    return "\n".join(lines)


#: The lines that mark a report section's counts as lower bounds.
LOWER_BOUND_SYMBOLS = ("Not every symbol of the file was read (see Notes): the programs, sub-programs, maps, global "
                       "data and externs below are derived from the symbols, so every count of them is a lower bound "
                       "(at least).")
LOWER_BOUND_CODE = ("Some executable sections were not scanned (see Notes): every count below is a lower bound "
                    "(at least).")
LOWER_BOUND_EXTERNS = ("Not every relocation was read or not every executable section was scanned (see Notes): "
                       "every count below is a lower bound (at least).")
LOWER_BOUND_RELOCATIONS = ("Not every relocation of the file was read (see Notes): every count below is a lower "
                           "bound (at least).")


def _extern_row(known: Completeness) -> Callable[[Tuple], Tuple]:
    """The row of one entry of the externs table: an extern reference (from the relocations), a vmlinux kfunc
    call by BTF ID, or a kfunc call into a module's BTF, whose identity is not known (:data:`isa.MODULE_KFUNC_NOTE`)."""
    def row(item: Tuple) -> Tuple:
        source, key, count = item
        if source == "extern":
            return key[0], key[1], count_text(count, known.externs)
        if source == "kfunc":
            return f"kfunc#{key}", "kfunc call by BTF ID", count_text(count, known.covers("kfuncs"))
        off, imm = key
        return (f"kfunc#{imm} (module BTF {off})", "kfunc call by a module's BTF ID; which function is not known "
                "statically", count_text(count, known.covers("module_kfuncs")))
    return row


def _extern_calls(sites, cancelled: Optional[Callable[[], bool]] = None) -> Dict[Tuple[str, str], int]:
    found: Dict[Tuple[str, str], int] = {}
    for site in polled(sites, cancelled, "writing the report (externs)"):
        if site.kind in ("extern_call", "extern_var"):
            key = (site.symbol_name, "kernel function" if site.kind == "extern_call" else "extern variable")
            found[key] = found.get(key, 0) + 1
    return found


def plaintext_of(markdown: str) -> str:
    """The plain-text form of a rendered :func:`markdown_report` (so a caller showing both renders it once)."""
    return markdown.replace("`", "")


def plaintext_report(title: str, source: str, info: ObjectInfo, sites, others, summary: ApplySummary,
                     btf_hint: str = "", section_address=None, cancelled: Optional[Callable[[], bool]] = None) -> str:
    return plaintext_of(markdown_report(title, source, info, sites, others, summary, btf_hint, section_address,
                                        cancelled))


def _bounded(result: dict, key: str, items, make: Callable, total: Optional[int] = None,
             complete: bool = True) -> None:
    """``result[key]`` = ``make`` of the first ``MAX_JSON_ITEMS`` of ``items``, ``result[key + "_total"]`` = how many
    exist (``total`` when ``items`` is itself only the first part), ``result[key + "_at_least"]`` = whether that
    total is only a lower bound (``complete`` False: derived from input that was not read in full, see
    :data:`LIST_SOURCES`); a cut list is named in ``result["truncated"]``."""
    count = len(items) if total is None else max(total, len(items))
    result[key] = [make(item) for item in items[:MAX_JSON_ITEMS]]
    result[f"{key}_total"] = count
    result[f"{key}_at_least"] = not complete
    if count > len(result[key]):
        result["truncated"].append(f"{key}: {count} entries, the first {len(result[key])} are listed")


def json_report(source: str, info: ObjectInfo, sites, others, summary: ApplySummary,
                section_address: Optional[Callable[[int], Optional[int]]] = None,
                cancelled: Optional[Callable[[], bool]] = None) -> dict:
    """A JSON-compatible dictionary (strings, ints, bools, lists, dicts) of the whole report.

    Every list holds at most ``MAX_JSON_ITEMS`` entries and has a ``<list>_total`` count beside it; the lists that
    were cut are named in ``truncated`` (and in ``notes``), so the stored report stays bounded for any input.
    """
    stats = info.stats(cancelled)
    known = Completeness.of(info)
    notes = _notes(info, summary)

    def where(index: int, offset: int) -> dict:
        found = _address_of(section_address, index, offset)
        result = {"section": plain(info.elf.section(index).name if info.elf.section(index) else "?"),
                  "offset": offset}
        if found is not None:
            result["address"] = found
        return result

    result: dict = {
        "version": REPORT_VERSION,
        "source": plain(source, 1000),
        "elf": {"class": info.elf.elf_class, "big_endian": info.elf.big_endian, "machine": info.elf.machine,
                "sections": len(info.elf.sections), "symbols": len(info.elf.symbols),
                "relocations": len(info.elf.relocations),
                # False: the count above is a lower bound ("at least"), part of the file was not read
                "symbols_complete": known.symbols, "relocations_complete": known.relocations},
        "license": plain(info.license),
        "btf": info.has_btf,
        "btf_ext": info.has_btf_ext,
        "truncated": [],
    }
    _bounded(result, "programs", info.programs, lambda p: dict(
        name=plain(p.name), name_placeholder=p.placeholder, kind=p.kind, prog_type=p.prog_type, attach_type=p.attach_type,
        attach_target=plain(p.attach_target), sleepable=p.sleepable, size=p.size,
        section_name_defaults=list(loader_settable_fields(p)) if p.kind == "program" else [],
        **where(p.section_index, p.offset)), complete=known.covers("programs"))
    if any(p.kind == "program" and loader_settable_fields(p)
           for p in polled(info.programs, cancelled, "writing the JSON report (program notes)")):
        result["programs_note"] = PROGRAM_DEFAULT_NOTE
    _bounded(result, "maps", info.maps, lambda m: dict(
        name=plain(m.name), kind=m.kind, size=m.size, map_type=m.map_type,
        key_size=m.key_size if m.key_size is not None else -1,
        value_size=m.value_size if m.value_size is not None else -1,
        max_entries=m.max_entries if m.max_entries is not None else -1,
        map_flags=m.map_flags if m.map_flags is not None else -1,
        compiled_defaults=list(loader_settable_fields(m)), **where(m.section_index, m.offset)),
        complete=known.covers("maps"))
    if any(loader_settable_fields(m) for m in polled(info.maps, cancelled, "writing the JSON report (map notes)")):
        result["maps_note"] = COMPILED_DEFAULT_NOTE
    _bounded(result, "data", info.data_symbols,
             lambda d: dict(name=plain(d.name), size=d.size, **where(d.section_index, d.offset)),
             complete=known.covers("data"))
    _bounded(result, "helpers", stats.helper_calls, lambda item: dict(
        id=item[0], name=helpers.helper_name(item[0]), calls=item[1], calls_at_least=not known.covers("helpers")),
        complete=known.covers("helpers"))
    _bounded(result, "kfuncs", stats.kfunc_calls,
             lambda item: dict(btf_id=item[0], calls=item[1], calls_at_least=not known.covers("kfuncs")),
             complete=known.covers("kfuncs"))
    _bounded(result, "module_kfuncs", stats.module_kfunc_calls,
             lambda item: dict(btf_offset=item[0][0], btf_id=item[0][1], calls=item[1],
                               calls_at_least=not known.covers("module_kfuncs"), identity_known=False),
             complete=known.covers("module_kfuncs"))
    if stats.module_kfunc_calls:
        result["module_kfuncs_note"] = isa.MODULE_KFUNC_NOTE
    _bounded(result, "externs", info.externs, lambda e: dict(name=plain(e.name), function=e.is_function),
             complete=known.covers("externs"))
    _bounded(result, "relocations", sites, lambda s: dict(
        kind=s.kind, type=s.type_name, target=plain(s.target_name or s.symbol_name), **where(s.section_index, s.offset)),
        complete=known.covers("relocations"))
    _bounded(result, "other_relocations", others, lambda item: dict(what=plain(item[0]), count=item[1]),
             complete=known.covers("other_relocations"))
    result["instructions"] = stats.instructions
    result["code_complete"] = info.code_complete
    result["unscanned_sections"] = info.unscanned_sections
    result["unscanned_bytes"] = info.unscanned_bytes
    result["unreadable_sections"] = info.unreadable_sections
    result["unsupported_total"] = stats.unsupported_total
    result["unsupported_at_least"] = not known.covers("unsupported")
    result["unsupported"] = [dict(opcode=u.opcode, reason=u.reason, **where(u.section_index, u.offset))
                             for u in stats.unsupported[:MAX_JSON_ITEMS]]
    changes = {"report_only": summary.report_only, "functions_created": summary.functions_created,
               "symbols_defined": summary.symbols_defined, "tags_added": summary.tags_added,
               "comments": summary.comments, "data_refs": summary.data_refs,
               "patches_applied": summary.patches_applied, "helper_stubs": summary.helper_stubs,
               "extern_stubs": summary.extern_stubs, "read_only_marked": summary.read_only_marked,
               "cancelled": summary.cancelled, "truncated": []}
    _bounded(changes, "skipped", summary.skipped, lambda item: dict(where=plain(item[0]), why=plain(item[1])),
             summary.skipped_total)
    _bounded(changes, "failed", summary.failed, lambda item: dict(where=plain(item[0]), why=plain(item[1])),
             summary.failed_total)
    result["truncated"].extend(f"changes.{text}" for text in changes.pop("truncated"))
    result["changes"] = changes
    for text in result["truncated"]:
        notes.append(f"JSON report: {text}")
    result["notes"] = [plain(note, 500) for note in notes.freeze()]
    result["notes_total"] = notes.total
    return result
