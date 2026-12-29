"""A bounded walk over an ELF file's section headers, symbol table and relocation tables.

Works on caller-supplied bytes (ELF32 and ELF64, either byte order) and never
trusts a size or offset from the file: every table is checked against the
input before it is read, entry counts are capped, and every problem with a
table (rather than with the file header) becomes a warning so that the rest of
the file is still usable.  Only :class:`ParseError` (and :class:`LimitError`)
leave this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import attrgetter
from types import MappingProxyType
from typing import Callable, Dict, List, Optional, Set, Tuple

from .errors import POLL_EVERY as _POLL_EVERY
from .errors import BoundedNotes, LimitError, ParseError, poll, polled
from .reader import ByteReader

__all__ = [
    "EM_BPF", "RELOCATION_TYPES", "next_distinct", "names_at", "symbol_section", "symbol_section_index",
    "symbols_by_section", "ElfFile", "MAX_INPUT", "MAX_NAME_TOTAL", "MAX_RELOCATIONS", "MAX_SECTIONS", "MAX_SYMBOLS", "Relocation", "Section",
    "Symbol", "UNREAD_RELOCATION_SECTION_TYPES", "parse_elf",
]

EM_BPF = 247
ET_REL = 1
SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_RELA, SHT_NOBITS, SHT_REL, SHT_SYMTAB_SHNDX = 1, 2, 3, 4, 8, 9, 18
SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR = 0x1, 0x2, 0x4
SHN_UNDEF, SHN_LORESERVE, SHN_ABS, SHN_COMMON, SHN_XINDEX = 0, 0xFF00, 0xFFF1, 0xFFF2, 0xFFFF
STT_NOTYPE, STT_OBJECT, STT_FUNC, STT_SECTION, STT_FILE = 0, 1, 2, 3, 4
STB_LOCAL, STB_GLOBAL, STB_WEAK = 0, 1, 2

#: Largest input accepted (bytes).
MAX_INPUT = 256 * 1024 * 1024
MAX_SECTIONS = 65536
MAX_SYMBOLS = 1_000_000
MAX_RELOCATIONS = 2_000_000
MAX_NAME = 4096
#: Characters decoded per string table over all distinct names (see :class:`_NameTable`).
MAX_NAME_TOTAL = 16 * 1024 * 1024
#: Cancellation is polled every this many table entries (the core-wide :data:`errors.POLL_EVERY`).
POLL_EVERY = _POLL_EVERY
#: Relocation table bytes read per byte of input, over all tables together (see :class:`_TableBudget`): tables
#: that do not overlap always fit, so only headers that share or overlap file ranges can exceed it.
RELOCATION_TABLE_BYTES_PER_INPUT_BYTE = 1

#: Section types that hold relocations in a form this module does not read (LLVM's compact SHT_CREL, SHT_RELR and
#: the Android packed forms): such a table is never skipped silently, it is an unread table (see :class:`_Unread`).
UNREAD_RELOCATION_SECTION_TYPES = MappingProxyType({19: "SHT_RELR", 0x40000014: "SHT_CREL",
                                                    0x60000001: "SHT_ANDROID_REL", 0x60000002: "SHT_ANDROID_RELA",
                                                    0x6FFFFF00: "SHT_ANDROID_RELR"})

RELOCATION_TYPES = MappingProxyType({0: "R_BPF_NONE", 1: "R_BPF_64_64", 2: "R_BPF_64_ABS64", 3: "R_BPF_64_ABS32",
                                     4: "R_BPF_64_NODYLD32", 10: "R_BPF_64_32"})


@dataclass(frozen=True)
class Section:
    index: int
    name: str
    type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    entsize: int

    @property
    def executable(self) -> bool:
        return bool(self.flags & SHF_EXECINSTR)

    @property
    def has_file_data(self) -> bool:
        return self.type != SHT_NOBITS


@dataclass(frozen=True, slots=True)  # up to MAX_SYMBOLS of them
class Symbol:
    index: int
    name: str
    value: int
    size: int
    bind: int
    type: int
    shndx: int
    #: Whether ``shndx`` came from the extended index table (``SHN_XINDEX``): then it is a real section index even
    #: at or above ``SHN_LORESERVE``, which otherwise names a reserved index (``SHN_ABS``, ``SHN_COMMON``, ...).
    extended: bool = False

    @property
    def defined(self) -> bool:
        return self.shndx != SHN_UNDEF


def symbol_section_index(symbol: Symbol) -> Optional[int]:
    """The section index ``symbol`` is defined in, or None when it names no real section: undefined, or a reserved
    index (``SHN_ABS``, ``SHN_COMMON``, anything at or above ``SHN_LORESERVE``) that was not read from the extended
    index table.  The one rule of every reader that resolves a symbol to a section."""
    if not symbol.defined:
        return None
    if symbol.shndx >= SHN_LORESERVE and not symbol.extended:
        return None
    return symbol.shndx


def symbol_section(elf: "ElfFile", symbol: Symbol) -> Optional["Section"]:
    """The section ``symbol`` is defined in (see :func:`symbol_section_index`), or None."""
    index = symbol_section_index(symbol)
    return None if index is None else elf.section(index)


@dataclass(frozen=True, slots=True)  # up to MAX_RELOCATIONS of them
class Relocation:
    section: int  # the section the relocation applies to
    offset: int
    type: int
    symbol: int
    addend: Optional[int] = None  # None for REL entries (the addend is in the instruction)

    @property
    def type_name(self) -> str:
        return RELOCATION_TYPES.get(self.type, f"type {self.type}")


@dataclass(frozen=True)
class ElfFile:
    elf_class: int  # 32 or 64
    big_endian: bool
    etype: int
    machine: int
    sections: Tuple[Section, ...]
    symbols: Tuple[Symbol, ...]
    relocations: Tuple[Relocation, ...]
    warnings: Tuple[str, ...]
    #: Indexes of the sections whose relocations were not all read (a table ignored, the budget or the relocation
    #: cap reached): a code site there may have a relocation this file does not list, so its encoded value is
    #: not a fact (see :mod:`.provenance`).
    incomplete: Tuple[int, ...] = ()
    #: Whether every symbol of the file was read (False: a second symbol table, a table that was ignored, or the
    #: ``MAX_SYMBOLS`` cap); when False, ``len(symbols)`` is only a lower bound ("at least N").
    symbols_complete: bool = True
    #: Whether every relocation of the file was read (False: a table ignored, left out by the table budget, or cut
    #: at ``MAX_RELOCATIONS``); when False, ``len(relocations)`` and every count of them is a lower bound.
    relocations_complete: bool = True

    def section(self, index: int) -> Optional[Section]:
        return self.sections[index] if 0 <= index < len(self.sections) else None

    def section_named(self, name: str) -> Optional[Section]:
        for section in self.sections:
            if section.name == name:
                return section
        return None

    def section_data(self, data, section: Section) -> bytes:
        """The file bytes of ``section`` (empty for SHT_NOBITS); ParseError when they lie outside ``data``."""
        if not section.has_file_data or section.size == 0:
            return b""
        return ByteReader(data).bytes_at(section.offset, section.size, f"section {section.name!r}")


def _poll(cancelled: Optional[Callable[[], bool]], count: int) -> None:
    poll(cancelled, count, "reading the ELF tables", POLL_EVERY)


def parse_elf(data, cancelled: Optional[Callable[[], bool]] = None) -> ElfFile:
    """Parse the section headers, the first symbol table and every REL/RELA table of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("parse_elf needs bytes, bytearray or memoryview")
    if len(data) > MAX_INPUT:
        raise LimitError(f"the input is {len(data)} bytes, more than the {MAX_INPUT} bytes accepted")
    if len(data) < 16 or bytes(data[:4]) != b"\x7fELF":
        raise ParseError("not an ELF file (no ELF magic)")
    ident_class, ident_data = data[4], data[5]
    if ident_class not in (1, 2):
        raise ParseError(f"unknown ELF class {ident_class}")
    if ident_data not in (1, 2):
        raise ParseError(f"unknown ELF data encoding {ident_data}")
    wide = ident_class == 2
    reader = ByteReader(data, big_endian=ident_data == 2)
    warnings = BoundedNotes()  # one warning per bad name or table, so bounded
    header_size = 64 if wide else 52
    reader.check(0, header_size, "ELF header")
    etype = reader.u16(16)
    machine = reader.u16(18)
    if wide:
        shoff, shentsize, shnum, shstrndx = reader.u64(0x28), reader.u16(0x3A), reader.u16(0x3C), reader.u16(0x3E)
    else:
        shoff, shentsize, shnum, shstrndx = reader.u32(0x20), reader.u16(0x2E), reader.u16(0x30), reader.u16(0x32)
    entry_size = 64 if wide else 40
    if shoff == 0:
        raise ParseError("the ELF file has no section header table")
    if shentsize < entry_size:
        raise ParseError(f"section header entries are {shentsize} bytes, fewer than the {entry_size} needed")
    reader.check(shoff, entry_size, "section header 0")
    first = _section_header(reader, shoff, wide, 0)
    if shnum == 0:
        shnum = first.size  # the extended count lives in section 0's sh_size
    if shstrndx == SHN_XINDEX:
        shstrndx = first.link
    if shnum > MAX_SECTIONS:
        raise LimitError(f"the file declares {shnum} sections, more than the {MAX_SECTIONS} supported")
    if shnum * shentsize > len(data) - min(shoff, len(data)):
        raise ParseError(f"the section header table ({shnum} entries) runs past the end of the input")
    raw = []
    for index in range(shnum):
        _poll(cancelled, index)
        raw.append(_section_header(reader, shoff + index * shentsize, wide, index))
    names = _NameTable(reader, _string_table(reader, raw, shstrndx, warnings, "section names"), warnings,
                       "section names")
    sections = tuple(Section(s.index, names(s.name_offset), s.type, s.flags, s.addr,
                             s.offset, s.size, s.link, s.info, s.entsize)
                     for s in polled(raw, cancelled, "decoding the section names", POLL_EVERY))
    names.finish()
    status: Dict[str, object] = {"symbols": True, "relocations": True}  # whether each table kind was read in full
    symbols = _symbols(reader, sections, wide, warnings, cancelled, status)
    incomplete: Set[int] = set()
    relocations = _relocations(reader, sections, wide, warnings, cancelled, incomplete, status)
    return ElfFile(64 if wide else 32, reader.big_endian, etype, machine, sections, symbols, relocations,
                   warnings.freeze(), tuple(sorted(incomplete)), bool(status["symbols"]),
                   bool(status["relocations"]))


@dataclass(frozen=True)
class _RawSection:
    index: int
    name_offset: int
    type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    entsize: int


def _section_header(reader: ByteReader, at: int, wide: bool, index: int) -> _RawSection:
    if wide:
        return _RawSection(index, reader.u32(at), reader.u32(at + 4), reader.u64(at + 8), reader.u64(at + 16),
                           reader.u64(at + 24), reader.u64(at + 32), reader.u32(at + 40), reader.u32(at + 44),
                           reader.u64(at + 56))
    return _RawSection(index, reader.u32(at), reader.u32(at + 4), reader.u32(at + 8), reader.u32(at + 12),
                       reader.u32(at + 16), reader.u32(at + 20), reader.u32(at + 24), reader.u32(at + 28),
                       reader.u32(at + 36))


def _table_range(reader: ByteReader, offset: int, size: int) -> Optional[Tuple[int, int]]:
    if offset < 0 or size < 0 or offset > len(reader) or size > len(reader) - offset:
        return None
    return offset, size


def _string_table(reader: ByteReader, raw, index: int, warnings: BoundedNotes,
                  what: str) -> Optional[Tuple[int, int]]:
    if not 0 < index < len(raw):
        warnings.append(f"no string table for the {what} (index {index})")
        return None
    table = raw[index]
    found = _table_range(reader, table.offset, table.size)
    if table.type == SHT_NOBITS or found is None:
        warnings.append(f"the string table of the {what} lies outside the input")
        return None
    return found


class _NameTable:
    """Decodes the names of one string table, at most once per offset and within a total budget.

    Every name read from a string table goes through this class.  Many
    entries may share one string offset (or point into the same long string at
    different offsets), so decoding each one separately would let a small
    input expand into gigabytes of text: the decoded name of each offset is
    kept and shared, and once ``MAX_NAME_TOTAL`` characters have been decoded
    for distinct offsets, further new offsets get no name (counted, and
    reported once by :meth:`finish` with "at least N").
    """

    __slots__ = ("_reader", "_table", "_warnings", "_what", "_cache", "_lost", "_budget", "dropped")

    def __init__(self, reader: ByteReader, table: Optional[Tuple[int, int]], warnings: BoundedNotes,
                 what: str) -> None:
        self._reader = reader
        self._table = table
        self._warnings = warnings
        self._what = what
        self._cache: Dict[int, str] = {}
        self._lost: Set[int] = set()  # offsets of non-empty names left undecoded
        self._budget = MAX_NAME_TOTAL
        #: Calls (symbols) that got no name although their string is not empty.
        self.dropped = 0

    def __call__(self, offset: int) -> str:
        if self._table is None or offset == 0:
            return ""
        found = self._cache.get(offset)
        if found is not None:
            return found
        if offset not in self._lost:
            text = self._decode(offset)
            if text is not None:
                self._cache[offset] = text
                return text
            self._lost.add(offset)
        self.dropped += 1
        return ""

    def _decode(self, offset: int) -> Optional[str]:
        """The name at ``offset``, or None when it is not empty but the budget does not cover it."""
        start, size = self._table
        if offset >= size:
            self._warnings.append(f"a name offset ({offset:#x}) lies outside its string table")
            return ""
        if self._budget <= 0:
            return "" if self._reader.u8(start + offset, "name") == 0 else None
        limit = min(MAX_NAME, size - offset)
        cut = limit > self._budget
        text, complete = self._reader.cstring(start + offset, min(limit, self._budget), "name")
        if cut and not complete:
            self._budget = 0  # the name goes on past the budget: keep no cut-off part of it
            return None
        self._budget -= len(text)
        if not complete:
            self._warnings.append(f"a name at string offset {offset:#x} is not terminated within {MAX_NAME} bytes")
        return text

    def finish(self) -> None:
        """Warn (once) about the names that were not decoded because the budget was spent."""
        if self.dropped:
            self._warnings.append(f"at least {self.dropped} {self._what} were not decoded: the names already decoded "
                                  f"hold {MAX_NAME_TOTAL} characters, the most kept per string table")


def _symbols(reader: ByteReader, sections: Tuple[Section, ...], wide: bool, warnings: BoundedNotes,
             cancelled: Optional[Callable[[], bool]], status: Optional[Dict[str, bool]] = None) -> Tuple[Symbol, ...]:
    """The symbols of the first symbol table; ``status["symbols"]`` is set False when not all were read, and
    ``status["symtab"]`` is the index of the table whose symbols were read when the file has more than one: a
    relocation table linked to any other table is then not resolved against these symbols (see
    :func:`_relocations`).  With a single symbol table every relocation is resolved against it, as libbpf does."""
    status = {} if status is None else status
    tables = [s for s in sections if s.type == SHT_SYMTAB]
    if not tables:
        return ()
    if len(tables) > 1:
        warnings.append(f"{len(tables)} symbol tables; only the first ({tables[0].name}) is read, and relocation "
                        "tables linked to another one are not read")
        status["symbols"] = False
        status["symtab"] = tables[0].index  # with one table, libbpf (like this module) resolves every relocation
    table = tables[0]                       # against it whatever its sh_link says
    entry = 24 if wide else 16
    if table.entsize not in (0, entry):
        warnings.append(f"the symbol table's entries are {table.entsize} bytes, not {entry}; it is ignored")
        status["symbols"] = False
        return ()
    if _table_range(reader, table.offset, table.size) is None or table.type == SHT_NOBITS:
        warnings.append("the symbol table lies outside the input; it is ignored")
        status["symbols"] = False
        return ()
    count = table.size // entry
    if count > MAX_SYMBOLS:
        warnings.append(f"the symbol table holds at least {count} symbols; only the first {MAX_SYMBOLS} are read")
        status["symbols"] = False
        count = MAX_SYMBOLS
    names = _NameTable(reader, _string_table(reader, sections, table.link, warnings, "symbol names"), warnings,
                       "symbol names")
    extended = _extended_indexes(reader, sections, table.index, count, warnings)
    result = []
    for index in range(count):
        _poll(cancelled, index)
        at = table.offset + index * entry
        if wide:
            name, info, shndx = reader.u32(at), reader.u8(at + 4), reader.u16(at + 6)
            value, size = reader.u64(at + 8), reader.u64(at + 16)
        else:
            name, value, size = reader.u32(at), reader.u32(at + 4), reader.u32(at + 8)
            info, shndx = reader.u8(at + 12), reader.u16(at + 14)
        from_table = shndx == SHN_XINDEX and extended is not None
        if from_table:
            shndx = extended(index)
        result.append(Symbol(index, names(name), value, size, info >> 4, info & 0xF, shndx, from_table))
    names.finish()
    return tuple(result)


def _extended_indexes(reader: ByteReader, sections: Tuple[Section, ...], symtab: int, count: int,
                      warnings: BoundedNotes) -> Optional[Callable[[int], int]]:
    for section in sections:
        if section.type == SHT_SYMTAB_SHNDX and section.link == symtab:
            if _table_range(reader, section.offset, section.size) is None or section.size < 4 * count:
                warnings.append("the extended section index table is too short; it is ignored")
                return None
            base = section.offset
            return lambda index: reader.u32(base + 4 * index)
    return None


class _TableBudget:
    """Which relocation tables are read: each distinct table once, and at most the input's size in table bytes.

    Section headers may all point at one file range, so reading each table in
    full would cost (number of tables) x (range size), up to the relocation
    cap from a small input.  A table that repeats an earlier one (same file
    range, kind and target section) is skipped, and a table that no longer
    fits ``RELOCATION_TABLE_BYTES_PER_INPUT_BYTE`` x the input's size is not
    read.  :meth:`finish` warns about both, with "at least N" relocations.
    """

    def __init__(self, input_size: int) -> None:
        self.left = RELOCATION_TABLE_BYTES_PER_INPUT_BYTE * input_size
        self.seen: Set[Tuple[int, int, int, int]] = set()
        self.unread: Set[Tuple[int, int, int, int]] = set()
        self.repeated = 0
        self.unread_tables = 0
        self.unread_entries = 0

    def admit(self, table: Section, count: int) -> bool:
        key = (table.offset, table.size, table.type, table.info)
        if key in self.seen:  # read already, or counted as unread already: never counted twice
            self.repeated += 1
            return False
        self.seen.add(key)
        if table.size > self.left:
            self.unread_tables += 1
            self.unread_entries += count
            self.unread.add(key)
            return False
        self.left -= table.size
        return True

    def was_unread(self, table: Section) -> bool:
        """Whether ``table`` (or the table it repeats) was left unread by the budget."""
        return (table.offset, table.size, table.type, table.info) in self.unread

    def finish(self, total: int, warnings: BoundedNotes) -> None:
        if self.repeated:
            warnings.append(f"{self.repeated} relocation tables repeat the file range, kind and target section of "
                            "another one; each is read once")
        if self.unread_tables:
            warnings.append(f"{self.unread_tables} relocation tables ({self.unread_entries} entries) were not read: "
                            "their file ranges overlap, and at most the input's size in relocation table bytes is "
                            f"read; the file holds at least {total + self.unread_entries} relocations, of which "
                            f"{total} are read")


def _relocations(reader: ByteReader, sections: Tuple[Section, ...], wide: bool, warnings: BoundedNotes,
                 cancelled: Optional[Callable[[], bool]], incomplete: Optional[Set[int]] = None,
                 status: Optional[Dict[str, object]] = None) -> Tuple[Relocation, ...]:
    """Every REL/RELA entry, within the caps; the target sections of the tables (or parts) not read are added
    to ``incomplete`` (every executable section when the target is not known), and ``status["relocations"]`` is
    set False when any table (or part) was not read.  In a file with several symbol tables, a table linked to
    another one than the table read (``status["symtab"]``) is not read: its symbol indexes would name the wrong
    symbols."""
    incomplete = set() if incomplete is None else incomplete
    status = {} if status is None else status
    unread = _Unread(incomplete, status, sections)
    symtab = status.get("symtab")
    result: List[Relocation] = []
    total = 0
    budget = _TableBudget(len(reader))
    capped = False
    after_cap = 0
    for table in polled(sections, cancelled, "reading the relocation tables", POLL_EVERY):
        valid_target = 0 < table.info < len(sections)
        if table.type in UNREAD_RELOCATION_SECTION_TYPES:
            if table.size:
                warnings.append(f"relocation table {table.name!r} is of type "
                                f"{UNREAD_RELOCATION_SECTION_TYPES[table.type]}, which is not read; it is ignored")
                unread(table.info if valid_target else None)
            continue
        if table.type not in (SHT_REL, SHT_RELA):
            continue
        if capped:  # past the relocation cap: this table is not read either
            if table.size:
                after_cap += 1
                unread(table.info if valid_target else None)
            continue
        rela = table.type == SHT_RELA
        entry = (24 if rela else 16) if wide else (12 if rela else 8)
        if table.entsize not in (0, entry):
            warnings.append(f"relocation table {table.name!r} has {table.entsize}-byte entries, not {entry}; "
                            "it is ignored")
            unread(table.info if valid_target else None)
            continue
        if _table_range(reader, table.offset, table.size) is None:
            warnings.append(f"relocation table {table.name!r} lies outside the input; it is ignored")
            unread(table.info if valid_target else None)
            continue
        if not valid_target:
            warnings.append(f"relocation table {table.name!r} names no valid target section; it is ignored, and "
                            "every executable section may hold a relocation that is not read")
            if table.size:
                unread(None)
            continue
        if symtab is not None and table.link != symtab and table.size:
            warnings.append(f"relocation table {table.name!r} is linked to section {table.link}, not to the symbol "
                            f"table that is read (section {symtab}); it is ignored")
            unread(table.info)
            continue
        count = table.size // entry
        if not budget.admit(table, count):
            if budget.was_unread(table):
                unread(table.info)
            continue
        if total + count > MAX_RELOCATIONS:
            warnings.append(f"the file holds at least {total + count} relocations; only the first "
                            f"{MAX_RELOCATIONS} are read")
            count = max(0, MAX_RELOCATIONS - total)
            unread(table.info)
        for index in range(count):
            _poll(cancelled, total + index)
            at = table.offset + index * entry
            if wide:
                offset, info = reader.u64(at), reader.u64(at + 8)
                sym, rtype = info >> 32, info & 0xFFFF_FFFF
                addend = reader.sint(at + 16, 8) if rela else None
            else:
                offset, info = reader.u32(at), reader.u32(at + 4)
                sym, rtype = info >> 8, info & 0xFF
                addend = reader.sint(at + 8, 4) if rela else None
            result.append(Relocation(table.info, offset, rtype, sym, addend))
        total += count
        if total >= MAX_RELOCATIONS:
            capped = True
    if after_cap:
        warnings.append(f"{after_cap} more relocation tables were not read: the first {MAX_RELOCATIONS} relocations "
                        "were read already (the file holds at least that many)")
    budget.finish(total, warnings)
    return tuple(result)


class _Unread:
    """The one record of a relocation table (or part) that was not read: its target section becomes incomplete,
    and the file's relocations as a whole are marked incomplete (every count of them is "at least").  When the
    target is not known (None), every executable section becomes incomplete: any of them may hold a relocation
    that was lost, so no encoded value there is a fact (see :mod:`.provenance`)."""

    __slots__ = ("incomplete", "status", "sections", "all_code")

    def __init__(self, incomplete: Set[int], status: Dict[str, object], sections: Tuple[Section, ...] = ()) -> None:
        self.incomplete = incomplete
        self.status = status
        self.sections = sections
        self.all_code = False  # every executable section is incomplete already (done once: linear, not per table)

    def __call__(self, target: Optional[int]) -> None:
        self.status["relocations"] = False
        if target is not None:
            self.incomplete.add(target)
        elif not self.all_code:
            self.all_code = True
            self.incomplete.update(section.index for section in self.sections if section.executable)


#: Sort key of the symbols of a section: by value, then by symbol index.
_BY_VALUE = attrgetter("value", "index")


def symbols_by_section(elf: ElfFile, cancelled: Optional[Callable[[], bool]] = None,
                       where: str = "grouping the symbols by section") -> Dict[int, List[Symbol]]:
    """Defined, non-section symbols grouped by section index, sorted by value (callers must not change it).

    Built once per :class:`ElfFile` (the object analysis, the relocation join
    and the read-only ranges all use it) and memoized on it; the build polls
    ``cancelled`` (``where`` names the calling pass) and a cancelled build stores nothing.
    """
    memo = elf.__dict__.get("_symbols_by_section")
    if memo is not None:
        return memo
    grouped: Dict[int, List[Symbol]] = {}
    for symbol in polled(elf.symbols, cancelled, where):
        index = symbol_section_index(symbol)
        if index is not None and symbol.type not in (STT_SECTION, STT_FILE):
            grouped.setdefault(index, []).append(symbol)
    for members in polled(grouped.values(), cancelled, where):
        members.sort(key=_BY_VALUE)  # a C-level key: one sort of up to MAX_SYMBOLS stays short
    elf.__dict__["_symbols_by_section"] = grouped  # a frozen dataclass: the memo is not a field
    return grouped


# Symbol lookups.  Every per-symbol or per-relocation search over the symbols of a section goes through these
# helpers, which do one linear pass (or one sort) up front: a nested scan over up to MAX_SYMBOLS symbols for
# each of up to MAX_RELOCATIONS relocations would be quadratic in the input.


def names_at(grouped: Dict[int, List[Symbol]], cancelled: Optional[Callable[[], bool]] = None,
             where: str = "indexing the symbol names") -> Dict[Tuple[int, int], str]:
    """``(section index, value) -> name`` of the first named symbol (in :func:`symbols_by_section` order) there."""
    names: Dict[Tuple[int, int], str] = {}
    members = ((index, symbol) for index, group in grouped.items() for symbol in group)
    for index, symbol in polled(members, cancelled, where):
        if symbol.name:
            names.setdefault((index, symbol.value), symbol.name)
    return names


def next_distinct(values: List[int], limit: int, cancelled: Optional[Callable[[], bool]] = None) -> Dict[int, int]:
    """For each value of the sorted ``values``, the next larger one in the list (``limit`` for the largest);
    the pass polls ``cancelled``."""
    result: Dict[int, int] = {}
    distinct: List[int] = []
    for value in polled(values, cancelled, "finding where each function ends"):
        if not distinct or value != distinct[-1]:
            distinct.append(value)
    for position, value in enumerate(polled(distinct, cancelled, "finding where each function ends")):
        result[value] = distinct[position + 1] if position + 1 < len(distinct) else limit
    return result
