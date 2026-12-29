"""What an eBPF object holds: programs, sub-programs, maps, global data, externs and code statistics.

Built from an :class:`~.elf_records.ElfFile` and the file bytes.  Programs
follow libbpf's rules: every executable section other than ``.text`` is a
program section (one program per function symbol in it, or one for the whole
section when it has none); the functions in ``.text`` are sub-programs.  Maps
are the symbols of ``.maps`` (BTF-defined maps) and of the legacy ``maps``
sections, whose ``struct bpf_map_def`` fields are decoded.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

from . import isa
from .elf_records import (EM_BPF, SHN_LORESERVE, SHN_UNDEF, STT_FUNC, STT_OBJECT, ElfFile, Section, Symbol,
                          next_distinct, symbols_by_section)
from .errors import POLL_EVERY as _POLL_EVERY
from .errors import BoundedNotes, ParseError, poll, polled
from .reader import ByteReader
from .sections import classify, function_name

__all__ = ["CodeStats", "DataSymbol", "Extern", "MAP_TYPES", "MapDef", "ObjectInfo", "Program", "analyze",
           "scan_code"]

#: ``enum bpf_map_type`` names by value (without the ``BPF_MAP_TYPE_`` prefix).
MAP_TYPES = ("UNSPEC", "HASH", "ARRAY", "PROG_ARRAY", "PERF_EVENT_ARRAY", "PERCPU_HASH", "PERCPU_ARRAY",
             "STACK_TRACE", "CGROUP_ARRAY", "LRU_HASH", "LRU_PERCPU_HASH", "LPM_TRIE", "ARRAY_OF_MAPS",
             "HASH_OF_MAPS", "DEVMAP", "SOCKMAP", "CPUMAP", "XSKMAP", "SOCKHASH", "CGROUP_STORAGE",
             "REUSEPORT_SOCKARRAY", "PERCPU_CGROUP_STORAGE", "QUEUE", "STACK", "SK_STORAGE", "DEVMAP_HASH",
             "STRUCT_OPS", "RINGBUF", "INODE_STORAGE", "TASK_STORAGE", "BLOOM_FILTER", "USER_RINGBUF",
             "CGRP_STORAGE", "ARENA", "INSN_ARRAY", "RHASH")
#: Sections libbpf turns into global-data maps.
DATA_PREFIXES = (".data", ".rodata", ".bss", ".kconfig", ".addr_space")
#: Unsupported instructions listed per object (all are counted).
MAX_LISTED_UNSUPPORTED = 1000
LEGACY_MAP_DEF_SIZE = 20
#: The code scan decodes at most this many bytes per byte of input, over all executable sections together.
#: Section headers may all point at one file range, so scanning each section in full would cost (number of
#: sections) x (range size): the budget keeps the scan linear in the file.  Sections that repeat a range already
#: scanned reuse its statistics without decoding it again; a section that no longer fits the budget is not
#: scanned, and a warning says how many were left out (the statistics are then lower bounds).
CODE_SCAN_BYTES_PER_INPUT_BYTE = 1
#: Bytes of the ``license`` section read; a longer license is cut there (with a warning).
MAX_LICENSE = 256


@dataclass(frozen=True, slots=True)  # one per symbol (up to elf_records.MAX_SYMBOLS)
class Program:
    name: str
    section_index: int
    section_name: str
    offset: int
    size: int
    kind: str  # "program" or "subprogram"
    prog_type: str = ""
    attach_type: str = ""
    attach_target: str = ""
    sleepable: bool = False
    is_global: bool = False
    from_symbol: bool = True
    #: The other function symbols at this address (aliases): a loader may have named the function after any of
    #: them, and that (export) name is never replaced by this one.
    aliases: Tuple[str, ...] = ()
    #: The name was made up here, not read from the object: the function symbol's name could not be read (its
    #: string offset lies outside the string table, or the name budget was spent), or the program has no function
    #: symbol at all.  A made-up name only fills an address that has no name yet; it never replaces one.
    placeholder: bool = False


@dataclass(frozen=True, slots=True)  # one per symbol (up to elf_records.MAX_SYMBOLS)
class MapDef:
    name: str
    section_index: int
    section_name: str
    offset: int
    size: int
    kind: str  # "btf" or "legacy"
    map_type: str = ""
    key_size: Optional[int] = None
    value_size: Optional[int] = None
    max_entries: Optional[int] = None
    map_flags: Optional[int] = None


@dataclass(frozen=True, slots=True)  # one per symbol (up to elf_records.MAX_SYMBOLS)
class DataSymbol:
    name: str
    section_index: int
    section_name: str
    offset: int
    size: int


@dataclass(frozen=True, slots=True)  # one per symbol (up to elf_records.MAX_SYMBOLS)
class Extern:
    name: str
    symbol_index: int
    is_function: bool


@dataclass(frozen=True, slots=True)  # at most MAX_LISTED_UNSUPPORTED per scan
class Unsupported:
    section_index: int
    offset: int
    opcode: int
    reason: str


@dataclass(frozen=True)
class CodeStats:
    instructions: int = 0
    helper_calls: Tuple[Tuple[int, int], ...] = ()
    kfunc_calls: Tuple[Tuple[int, int], ...] = ()
    local_calls: int = 0
    pseudo_loads: Tuple[Tuple[str, int], ...] = ()
    legacy_loads: int = 0
    address_space_casts: int = 0
    unsupported: Tuple[Unsupported, ...] = ()
    unsupported_total: int = 0
    #: ``((off, imm), count)`` of the kfunc calls into another BTF object than vmlinux (a nonzero offset field):
    #: their identity is not known statically (:func:`isa.kfunc_identity_known`), so they are never merged with
    #: ``kfunc_calls`` (vmlinux BTF IDs) nor given a stub.
    module_kfunc_calls: Tuple[Tuple[Tuple[int, int], int], ...] = ()


@dataclass(frozen=True)
class ObjectInfo:
    elf: ElfFile
    programs: Tuple[Program, ...]
    maps: Tuple[MapDef, ...]
    data_symbols: Tuple[DataSymbol, ...]
    externs: Tuple[Extern, ...]
    code: Tuple[Tuple[int, CodeStats], ...]
    license: str = ""
    kernel_version: Optional[int] = None
    has_btf: bool = False
    has_btf_ext: bool = False
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    #: Executable sections (and their bytes) whose code was not scanned (the scan budget was spent).
    unscanned_sections: int = 0
    unscanned_bytes: int = 0
    #: Executable sections whose code could not be read (their range lies outside the input): not scanned either.
    unreadable_sections: int = 0

    @property
    def sections_not_scanned(self) -> int:
        """Executable sections whose code is missing from the statistics (over the budget or unreadable)."""
        return self.unscanned_sections + self.unreadable_sections

    @property
    def code_complete(self) -> bool:
        """Whether every executable section's code was scanned (else the code statistics are lower bounds)."""
        return not self.sections_not_scanned

    @property
    def is_ebpf(self) -> bool:
        return self.elf.machine == EM_BPF

    def stats(self, cancelled: Optional[Callable[[], bool]] = None) -> CodeStats:
        """All code sections' statistics combined: merged once per object (every report, the stub pass and the
        kfunc slots ask for them), the merge polling ``cancelled``; a cancelled merge stores nothing."""
        memo = self.__dict__.get("_stats")
        if memo is None:
            memo = merge_stats((stats for _index, stats in self.code), cancelled)
            self.__dict__["_stats"] = memo  # a frozen dataclass: the memo is not a field
        return memo


def scan_code(code, big_endian: bool, section_index: int = 0, base: int = 0,
              cancelled: Optional[Callable[[], bool]] = None, listed_limit: int = MAX_LISTED_UNSUPPORTED) -> CodeStats:
    """Linear sweep over ``code``: instruction count, helper and kfunc calls, pseudo loads, unsupported opcodes."""
    view = memoryview(bytes(code))
    helpers: Counter = Counter()
    kfuncs: Counter = Counter()
    modules: Counter = Counter()
    pseudo: Counter = Counter()
    unsupported: List[Unsupported] = []
    total_bad = local = legacy = casts = count = 0
    offset = 0
    while offset + isa.INSN_SIZE <= len(view):
        poll(cancelled, count, "scanning the code", POLL_EVERY)
        insn = isa.decode(view[offset:offset + 16], base + offset, big_endian)
        count += 1
        step = insn.length or isa.INSN_SIZE
        if not insn.valid:
            total_bad += 1
            if len(unsupported) < listed_limit:
                unsupported.append(Unsupported(section_index, offset, insn.opcode, insn.reason))
        elif insn.kind == "call_helper":
            helpers[insn.imm] += 1
        elif insn.kind == "call_kfunc" and isa.kfunc_identity_known(insn):
            kfuncs[insn.imm] += 1
        elif insn.kind == "call_kfunc":
            modules[(insn.off, insn.imm)] += 1
        elif insn.kind == "call_local":
            local += 1
        elif insn.kind == "ldimm64":
            pseudo[insn.op] += 1
        elif insn.kind == "ld_legacy":
            legacy += 1
        elif insn.kind == "addr_space_cast":
            casts += 1
        offset += step
    if offset < len(view):
        total_bad += 1
        if len(unsupported) < listed_limit:
            unsupported.append(Unsupported(section_index, offset, view[offset], "truncated instruction"))
    return CodeStats(count, tuple(sorted(helpers.items())), tuple(sorted(kfuncs.items())), local,
                     tuple(sorted(pseudo.items())), legacy, casts, tuple(unsupported), total_bad,
                     tuple(sorted(modules.items())))


def merge_stats(parts, cancelled: Optional[Callable[[], bool]] = None) -> CodeStats:
    """The statistics of ``parts`` (one per executable section, up to ``MAX_SECTIONS``) combined; polls
    ``cancelled``."""
    helpers: Counter = Counter()
    kfuncs: Counter = Counter()
    modules: Counter = Counter()
    pseudo: Counter = Counter()
    unsupported: List[Unsupported] = []
    count = local = legacy = casts = bad = 0
    for stats in polled(parts, cancelled, "combining the code statistics"):
        count += stats.instructions
        helpers.update(dict(stats.helper_calls))
        kfuncs.update(dict(stats.kfunc_calls))
        modules.update(dict(stats.module_kfunc_calls))
        pseudo.update(dict(stats.pseudo_loads))
        local += stats.local_calls
        legacy += stats.legacy_loads
        casts += stats.address_space_casts
        bad += stats.unsupported_total
        room = MAX_LISTED_UNSUPPORTED - len(unsupported)
        unsupported.extend(stats.unsupported[:max(0, room)])
    return CodeStats(count, tuple(sorted(helpers.items())), tuple(sorted(kfuncs.items())), local,
                     tuple(sorted(pseudo.items())), legacy, casts, tuple(unsupported), bad,
                     tuple(sorted(modules.items())))


#: Cancellation is polled every this many symbols while programs are found.
POLL_EVERY = _POLL_EVERY


def _poll(cancelled: Optional[Callable[[], bool]], count: int, where: str) -> None:
    poll(cancelled, count, where, POLL_EVERY)


def _section_programs(section: Section, members: List[Symbol], warnings: BoundedNotes,
                      cancelled: Optional[Callable[[], bool]] = None) -> List[Program]:
    kind = "subprogram" if section.name == ".text" else "program"
    spec = classify(section.name) if kind == "program" else None
    functions = []
    for count, symbol in enumerate(members):
        _poll(cancelled, count, "finding programs")
        if symbol.type != STT_FUNC:
            continue
        if symbol.value < section.size:
            functions.append(symbol)
        else:
            warnings.append(f"function symbol {symbol.name or symbol.index!r} at {symbol.value:#x} lies outside "
                            f"section {section.name!r} ({section.size:#x} bytes); no function is made for it")
    extra = dict(prog_type=spec.prog_type if spec else ("" if kind == "subprogram" else "UNKNOWN"),
                 attach_type=spec.attach_type if spec else "", attach_target=spec.attach_target if spec else "",
                 sleepable=spec.sleepable if spec else False)
    if not functions:
        if kind == "subprogram":
            return []
        return [Program(function_name(section.name), section.index, section.name, 0, section.size, kind,
                        from_symbol=False, placeholder=True, **extra)]
    first = functions[0].value  # members are sorted by value
    if first:
        warnings.append(f"section {section.name!r} has {first:#x} bytes of code before its first function symbol; "
                        "no function is made for them")
    programs = []
    ends = next_distinct([symbol.value for symbol in functions], section.size, cancelled)  # sorted by value
    aliases: Dict[int, List[str]] = {}
    primary: Dict[int, Symbol] = {}  # per address, the first symbol whose name was read (else the first one)
    for count, symbol in enumerate(functions):
        _poll(cancelled, count, "finding function aliases")
        if symbol.value not in primary or (symbol.name and not primary[symbol.value].name):
            primary[symbol.value] = symbol
    for count, symbol in enumerate(functions):
        _poll(cancelled, count, "finding function aliases")
        if symbol is not primary[symbol.value] and symbol.name:  # a made-up name is nothing a loader could show
            aliases.setdefault(symbol.value, []).append(symbol.name)
    for count, symbol in enumerate(functions):
        _poll(cancelled, count, "finding programs")
        name = _program_name(section, symbol)
        kept = primary[symbol.value]
        if symbol is not kept:  # an alias of one function: its name is kept in the warnings, not dropped
            warnings.append(f"function symbol {name[:80]!r} at {symbol.value:#x} in section "
                            f"{section.name[:80]!r} is an alias of {_program_name(section, kept)[:80]!r}; the "
                            "function keeps that name")
            continue
        if not symbol.name:
            warnings.append(f"the name of function symbol {symbol.index} at {symbol.value:#x} in section "
                            f"{section.name[:80]!r} could not be read; it is listed as {name[:80]!r}, a placeholder "
                            "that never replaces a name the view already has")
        end = ends[symbol.value]
        size = symbol.size if 0 < symbol.size <= section.size - symbol.value else end - symbol.value
        programs.append(Program(name, section.index, section.name, symbol.value, size, kind,
                                is_global=symbol.bind != 0, aliases=tuple(aliases.get(symbol.value, ())),
                                placeholder=not symbol.name, **extra))
    return programs


def _program_name(section: Section, symbol: Symbol) -> str:
    """The function symbol's name, or (when it could not be read) a placeholder made of the section and offset."""
    return symbol.name or f"{function_name(section.name)}_{symbol.value:x}"


def _legacy_fields(reader: Optional[ByteReader], section: Section, symbol: Symbol) -> Tuple[List[int], str]:
    """The five ``struct bpf_map_def`` words of a legacy map symbol, or ``([], why they are not read)``."""
    if reader is None:
        return [], "its section has no file data"
    if symbol.size < LEGACY_MAP_DEF_SIZE:
        return [], f"its symbol is {symbol.size} bytes, smaller than struct bpf_map_def ({LEGACY_MAP_DEF_SIZE})"
    if symbol.value > section.size - LEGACY_MAP_DEF_SIZE:
        return [], f"its definition at {symbol.value:#x} runs past the end of the section"
    try:
        return [reader.u32(section.offset + symbol.value + 4 * i, "legacy map definition") for i in range(5)], ""
    except ParseError as exc:
        return [], str(exc)


def _legacy_map(reader: Optional[ByteReader], section: Section, symbol: Symbol, warnings: BoundedNotes) -> MapDef:
    fields: Dict[str, Optional[int]] = dict(key_size=None, value_size=None, max_entries=None, map_flags=None)
    map_type = ""
    values, why = _legacy_fields(reader, section, symbol)
    if values:
        map_type = MAP_TYPES[values[0]] if values[0] < len(MAP_TYPES) else f"type {values[0]}"
        fields = dict(key_size=values[1], value_size=values[2], max_entries=values[3], map_flags=values[4])
    else:
        warnings.append(f"legacy map {symbol.name!r} in {section.name!r}: the fields are not decoded ({why})")
    return MapDef(symbol.name, section.index, section.name, symbol.value, symbol.size, "legacy", map_type, **fields)


def analyze(data, elf: ElfFile, cancelled: Optional[Callable[[], bool]] = None) -> ObjectInfo:
    """Programs, maps, data symbols, externs and code statistics of the eBPF object ``data``."""
    reader = ByteReader(data, big_endian=elf.big_endian)
    warnings = BoundedNotes(initial=elf.warnings)
    if elf.machine != EM_BPF:
        warnings.append(f"e_machine is {elf.machine}, not EM_BPF ({EM_BPF})")
    grouped = symbols_by_section(elf, cancelled, "finding programs (grouping the symbols by section)")
    programs: List[Program] = []
    maps: List[MapDef] = []
    data_symbols: List[DataSymbol] = []
    code: List[Tuple[int, CodeStats]] = []
    scanner = _CodeScanner(data, elf, cancelled)
    unnamed_maps = unnamed_data = unnamed_externs = 0
    for section in polled(elf.sections, cancelled, "finding programs, maps and global data"):
        members = grouped.get(section.index, [])
        if section.executable and section.size and not section.has_file_data:
            warnings.append(f"executable section {section.name!r} has no file data (SHT_NOBITS); no program is "
                            "made for it and it is not scanned")
        elif section.executable and section.size:
            programs.extend(_section_programs(section, members, warnings, cancelled))
            stats = scanner.scan(section, warnings)
            if stats is not None:
                code.append((section.index, stats))
        elif section.name == ".maps":
            for s in polled(members, cancelled, "finding the maps"):
                if s.type in (STT_OBJECT, 0):
                    if s.name:
                        maps.append(MapDef(s.name, section.index, section.name, s.value, s.size, "btf"))
                    else:
                        unnamed_maps += 1
        elif section.name == "maps" or section.name.startswith("maps/"):
            legacy_reader = reader if section.has_file_data else None
            for s in polled(members, cancelled, "decoding the legacy maps"):
                if s.name:
                    maps.append(_legacy_map(legacy_reader, section, s, warnings))
                else:
                    unnamed_maps += 1
        elif section.name.startswith(DATA_PREFIXES):
            for s in polled(members, cancelled, "finding the global data"):
                if s.type in (STT_OBJECT, 0):
                    if s.name:
                        data_symbols.append(DataSymbol(s.name, section.index, section.name, s.value, s.size))
                    else:
                        unnamed_data += 1
    scanner.finish(warnings)
    externs_found: List[Extern] = []
    for s in polled(elf.symbols, cancelled, "finding the externs"):
        if s.index and s.shndx == SHN_UNDEF:
            if s.name:
                externs_found.append(Extern(s.name, s.index, s.type == STT_FUNC))
            else:
                unnamed_externs += 1
    externs = tuple(externs_found)
    for count, what in ((unnamed_maps, "map symbols"), (unnamed_data, "global data symbols"),
                        (unnamed_externs, "undefined (extern) symbols")):
        if count:  # never dropped silently: each category is counted
            warnings.append(f"{count} {what} have no name (or their name could not be read); they are not listed")
    license_text = ""
    version = None
    for section in polled(elf.sections, cancelled, "reading the license and version"):
        if section.name == "license" and section.has_file_data and section.size:
            try:
                license_text, complete = reader.cstring(section.offset, min(section.size, MAX_LICENSE), "license")
            except ParseError as exc:
                warnings.append(f"license: {exc}")
                continue
            if not complete and (section.size > MAX_LICENSE or section.offset + section.size > len(reader)):
                warnings.append(f"the license is not terminated within {min(section.size, MAX_LICENSE)} bytes; "
                                "only that much is shown")
        elif section.name == "version" and section.has_file_data and section.size >= 4:
            try:
                version = reader.u32(section.offset, "version")
            except ParseError as exc:
                warnings.append(f"version: {exc}")
    return ObjectInfo(elf, tuple(programs), tuple(maps), tuple(data_symbols), externs, tuple(code), license_text,
                      version, elf.section_named(".BTF") is not None, elf.section_named(".BTF.ext") is not None,
                      warnings.freeze(), scanner.unscanned_sections, scanner.unscanned_bytes,
                      scanner.unreadable_sections)


class _CodeScanner:
    """Scans the executable sections' code within one budget (see ``CODE_SCAN_BYTES_PER_INPUT_BYTE``).

    A section whose file range was scanned before reuses that range's
    statistics (decoded once); the unsupported instructions listed stay within
    ``MAX_LISTED_UNSUPPORTED`` over all sections.
    """

    def __init__(self, data, elf: ElfFile, cancelled: Optional[Callable[[], bool]]) -> None:
        self.data = data
        self.elf = elf
        self.cancelled = cancelled
        self.budget = CODE_SCAN_BYTES_PER_INPUT_BYTE * len(data)
        self.listed = 0
        self.ranges: Dict[Tuple[int, int], CodeStats] = {}
        self.unscanned_sections = 0
        self.unscanned_bytes = 0
        self.unreadable_sections = 0
        self.reused = 0

    def _unscanned(self, section: Section, warnings: BoundedNotes, why: Optional[str]) -> None:
        """The one record of an executable section whose code is not scanned: over the budget (``why`` None,
        counted in ``unscanned_sections``/``unscanned_bytes``) or unreadable (its range lies outside the input;
        counted in ``unreadable_sections``, with the reason as a warning).  Either way the object's code counts
        become lower bounds ("at least", :attr:`ObjectInfo.code_complete`)."""
        if why is None:
            self.unscanned_sections += 1
            self.unscanned_bytes += section.size
        else:
            self.unreadable_sections += 1
            warnings.append(why)
        return None

    def scan(self, section: Section, warnings: BoundedNotes) -> Optional[CodeStats]:
        room = max(0, MAX_LISTED_UNSUPPORTED - self.listed)
        key = (section.offset, section.size)
        known = self.ranges.get(key)
        if known is not None:
            self.reused += 1
            listed = tuple(Unsupported(section.index, u.offset, u.opcode, u.reason) for u in known.unsupported[:room])
            self.listed += len(listed)
            return replace(known, unsupported=listed)
        try:  # a header running past the end of the input is a ParseError, not an "overlap" of the budget
            ByteReader(self.data).check(section.offset, section.size, f"section {section.name!r}")
        except ParseError as exc:
            return self._unscanned(section, warnings, f"{exc}; its code is not scanned")
        if section.size > self.budget:
            return self._unscanned(section, warnings, None)
        try:
            body = self.elf.section_data(self.data, section)
        except ParseError as exc:
            return self._unscanned(section, warnings, f"{exc}; its code is not scanned")
        self.budget -= section.size
        stats = scan_code(body, self.elf.big_endian, section.index, cancelled=self.cancelled, listed_limit=room)
        self.listed += len(stats.unsupported)
        self.ranges[key] = stats
        return stats

    def finish(self, warnings: BoundedNotes) -> None:
        if self.unscanned_sections:
            warnings.append(f"the code of {self.unscanned_sections} executable sections ({self.unscanned_bytes} "
                            "bytes) was not scanned: their file ranges overlap, and the scan decodes at most "
                            f"{CODE_SCAN_BYTES_PER_INPUT_BYTE * len(self.data)} bytes in all (the input's size); the "
                            "instruction, helper-call and unsupported-instruction counts are lower bounds (at least)")
        if self.unreadable_sections:
            warnings.append(f"{self.unreadable_sections} executable sections could not be read (see above); the "
                            "instruction, helper-call, kfunc-call and unsupported-instruction counts are lower "
                            "bounds (at least)")
        if self.reused:
            warnings.append(f"{self.reused} executable sections repeat the file range of another one; their code "
                            "was decoded once and counted for each section")


def section_for(elf: ElfFile, index: int) -> Optional[Section]:
    if index <= 0 or index >= SHN_LORESERVE:
        return None
    return elf.section(index)
