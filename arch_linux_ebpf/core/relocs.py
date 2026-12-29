"""Join an object's relocations to the instructions they patch, and plan how to apply them to a view.

Relocatable eBPF objects leave map, global-data, sub-program and kernel
function references to the loader (libbpf).  :func:`join` reads every
relocation against an executable section and classifies it the way libbpf
does:

* ``R_BPF_64_64`` on ``LD_IMM64``: a map (``.maps`` or a legacy ``maps``
  section), global data (``.data``, ``.rodata``, ``.bss``, ...), a function
  address (a symbol in an executable section) or an extern variable;
* ``R_BPF_64_32`` on a ``call`` with source register 1: a sub-program call
  (target instruction = symbol offset / 8 + imm + 1, in the symbol's section)
  or, against an undefined symbol, a call to an extern kernel function.

:func:`plan_patches` turns those records into byte patches once the caller
knows where each section is mapped: ``LD_IMM64`` values become the target's
address, sub-program calls get the PC-relative immediate that reaches the
target, and extern calls become kfunc calls whose immediate is a stub slot.

:func:`call_targets` gives, for every relocated call, the address it reaches:
the immediate of such a call is relative to its relocation's symbol, not to
the instruction, so a disassembler must not read it as PC-relative.
:func:`load_targets` gives the same for relocated ``LD_IMM64`` instructions,
whose encoded immediate is only the offset inside the target section.

Memory and time are linear in the relocation count (at most
``elf_records.MAX_RELOCATIONS``): the records are slotted, and a relocation
repeating an instruction that already has one is dropped by :func:`join` (and
counted in a warning; one that disagrees with it leaves the instruction
unresolved), so a table of identical entries cannot multiply the work of the
later passes.
"""

from __future__ import annotations

from bisect import bisect_right
from itertools import islice
from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from . import isa
from .elf_records import (MAX_RELOCATIONS, SHF_WRITE, SHN_LORESERVE, STT_SECTION, ElfFile, Symbol, names_at,
                          symbol_section, symbols_by_section)
from .errors import POLL_EVERY as _POLL_EVERY
from .errors import AnalysisCancelled, BoundedNotes, ParseError, poll, polled
from .reader import ByteReader

__all__ = ["ObjectData", "Patch", "PatchRecord", "RelocSite", "bytes_doubt", "call_targets", "extern_slots", "iter_patches", "join", "load_targets",
           "merge_patch_record", "patch_file_offset", "plan_patches", "read_only_ranges", "read_only_shape",
           "read_patch_record",
           "restore_original"]

R_BPF_64_64 = 1
R_BPF_64_32 = 10
MAP_SECTIONS = (".maps", "maps")
MASK32 = 0xFFFF_FFFF
#: Cancellation is polled every this many relocations (the core-wide :data:`errors.POLL_EVERY`).
POLL_EVERY = _POLL_EVERY
#: Note of an ``LD_IMM64`` site whose target is read-only data (``.rodata``): libbpf turns that section into a
#: map that user space may fill before the program is loaded (``const volatile`` configuration globals), so the
#: bytes in the object are only the compiled default, not a value the program is known to read.
READ_ONLY_DATA_NOTE = ("read-only data the loader may set before load: the view holds only the compiled "
                       "default, not the run-time value")
#: Note of an ``LD_IMM64`` site whose read-only data target lies outside its section: it is left unresolved.
OUTSIDE_READ_ONLY_NOTE = ("its read-only data target lies outside its section, so it cannot be marked volatile; the "
                          "load is left unresolved")
#: Note of a call site whose target lies outside its (executable) section: it is left unresolved.
OUTSIDE_CALL_NOTE = "the call target lies outside its section"
#: Note of a map, data or function-address ``LD_IMM64`` site whose target lies outside its section: the loader
#: would reject the reference, so its address is not a run-time fact; it is left unresolved.
OUTSIDE_TARGET_NOTE = ("its target lies outside its section, so the loader would reject the reference and its address "
                       "is not a fact; the load is left unresolved")
#: Every note of a site left unresolved because its target lies outside its section (see :func:`_target`).
OUTSIDE_NOTES = (OUTSIDE_READ_ONLY_NOTE, OUTSIDE_CALL_NOTE, OUTSIDE_TARGET_NOTE)
#: The ``LD_IMM64`` relocation kinds (their 64-bit immediate becomes an address).
LOAD_KINDS = ("map", "data", "func_addr", "extern_var")
#: Note of a relocation site whose value would be computed from its instruction's bytes (a call's immediate, a REL
#: addend) while those bytes may still hold a patch an earlier annotation pass applied (see :func:`bytes_doubt`):
#: the value is not a fact, so the site is left unresolved.
UNTRUSTED_BYTES_NOTE = ("its value comes from instruction bytes that may still hold a relocation patch an earlier "
                        "pass applied (the record of applied patches is not complete), so it is not a fact; it is "
                        "left unresolved")


class ObjectData(bytes):
    """The bytes of an object as :func:`restore_original` gives them back.

    ``doubt`` is ``""`` when they are, for certain, the file's own bytes (no
    patch an annotation pass wrote can be left in them), else why they may
    still hold patched relocation values.  :func:`join` reads it through
    :func:`bytes_doubt`, the one rule, so that no value derived from such
    bytes is shown as a fact.
    """

    def __new__(cls, data, doubt: str = "") -> "ObjectData":
        made = super().__new__(cls, data)
        made.doubt = doubt
        return made


def bytes_doubt(data) -> str:
    """Why ``data`` may hold patched relocation values (``""``: it is the file's own bytes, or plain bytes that never
    went through an annotation pass's record)."""
    return str(getattr(data, "doubt", "") or "")


def _poll(cancelled: Optional[Callable[[], bool]], count: int, where: str) -> None:
    poll(cancelled, count, where, POLL_EVERY)


@dataclass(frozen=True, slots=True)  # up to MAX_RELOCATIONS of them
class RelocSite:
    """One relocation against code, with what it refers to.

    ``kind`` is ``map``, ``data``, ``func_addr``, ``call``, ``extern_call``,
    ``extern_var`` or ``other`` (a relocation this plugin does not apply).
    ``target_section``/``target_offset`` locate the referenced byte inside the
    object for the kinds that have one.
    """

    section_index: int
    section_name: str
    offset: int
    type: int
    type_name: str
    symbol_index: int
    symbol_name: str
    kind: str
    target_section: Optional[int] = None
    target_offset: Optional[int] = None
    target_name: str = ""
    note: str = ""

    @property
    def comment(self) -> str:
        what = {"map": "map", "data": "data", "func_addr": "function address", "call": "call",
                "extern_call": "extern call", "extern_var": "extern variable"}.get(self.kind, "relocation")
        text = f"{self.type_name}: {what} {self.target_name or self.symbol_name or '?'}"
        return text + (f" ({self.note})" if self.note else "")


@dataclass(frozen=True, slots=True)
class Patch:
    section_index: int
    offset: int
    original: bytes
    patched: bytes
    site: RelocSite


def _display(elf: ElfFile, names: Dict[Tuple[int, int], str], symbol: Symbol, section_index: int,
             target_offset: int) -> str:
    found = names.get((section_index, target_offset))
    if found:
        return found
    if symbol.type != STT_SECTION and symbol.name:
        delta = target_offset - symbol.value
        return symbol.name if delta == 0 else f"{symbol.name}{delta:+#x}"
    section = elf.section(section_index)
    name = section.name if section is not None else f"section {section_index}"
    return f"{name}+{target_offset:#x}"


def join(data, elf: ElfFile, cancelled: Optional[Callable[[], bool]] = None
         ) -> Tuple[Tuple[RelocSite, ...], Tuple[Tuple[str, int], ...], Tuple[str, ...]]:
    """``(sites, other relocation counts by "type in section", warnings)`` for the relocations of ``elf``.

    A relocation whose instruction cannot be read is still listed (kind
    ``other``, with the reason), and the reason is also a warning.  A
    relocation at an instruction that already has one is dropped when it has
    the same effect (counted in a warning); when it disagrees (another symbol
    or target), the instruction's site becomes ``other`` with
    :data:`CONFLICT_NOTE`, so neither value is shown as a fact (counted in a
    warning too).  When ``data`` may still hold an earlier pass's patches (:func:`bytes_doubt`), every site whose
    value would come from its instruction's bytes is ``other`` with :data:`UNTRUSTED_BYTES_NOTE` (counted in a
    warning), so no such value is lifted, reported or annotated as a fact.
    """
    doubt = bytes_doubt(data)
    reader = ByteReader(data, big_endian=elf.big_endian)
    where = "joining relocations to instructions (indexing the symbols)"
    names = names_at(symbols_by_section(elf, cancelled, where), cancelled, where)  # one table, not one scan each
    sites: List[RelocSite] = []
    others: Dict[str, int] = {}
    warnings = BoundedNotes()
    seen = _SeenOffsets()
    repeated = conflicting = outside = untrusted = 0
    for count, reloc in enumerate(elf.relocations):
        _poll(cancelled, count, "joining relocations to instructions")
        section = elf.section(reloc.section)
        if section is None:
            continue
        if not section.executable:
            key = f"{reloc.type_name} in {section.name}"
            others[key] = others.get(key, 0) + 1
            continue
        site = _site(elf, names, reader, section, reloc, warnings, bool(doubt))
        outside += site.note in OUTSIDE_NOTES
        untrusted += site.note == UNTRUSTED_BYTES_NOTE
        position = seen.position(section.index, reloc.offset)
        if position is None:
            seen.add(section.index, reloc.offset, len(sites))
            sites.append(site)
        elif _effect(sites[position]) == _effect(site):
            repeated += 1  # an identical repeat: libbpf would write the same value again
        else:
            conflicting += 1
            sites[position] = _conflict(sites[position])
    if untrusted:
        warnings.append(f"{untrusted} relocations take their value from instruction bytes that may still hold a "
                        f"patch an earlier pass applied ({doubt}); those instructions are left unresolved")
    if outside:
        warnings.append(f"{outside} relocations point outside their target section (the loader would reject them); "
                        "those instructions are left unresolved")
    if repeated:
        warnings.append(f"{repeated} relocations repeat an instruction that already has one; only the first "
                        "relocation of each instruction is used")
    if conflicting:
        warnings.append(f"{conflicting} relocations name another symbol or target than an earlier relocation of the "
                        f"same instruction; those instructions are left unresolved ({CONFLICT_NOTE})")
    return tuple(sites), tuple(sorted(others.items())), warnings.freeze()


#: Note of an instruction with relocations that disagree (another symbol or target): libbpf would apply each of
#: them, so which value the instruction holds at load is not known statically.
CONFLICT_NOTE = ("its relocations name different symbols or targets; the loader applies each, so its value is not "
                 "known statically")


def _site(elf: ElfFile, names: Dict[Tuple[int, int], str], reader: ByteReader, section, reloc,
          warnings: BoundedNotes, doubted: bool = False) -> RelocSite:
    """The :class:`RelocSite` of one relocation against code (kind ``other``, with the reason, when it cannot be
    used)."""
    symbol = elf.symbols[reloc.symbol] if 0 <= reloc.symbol < len(elf.symbols) else None
    base = dict(section_index=section.index, section_name=section.name, offset=reloc.offset, type=reloc.type,
                type_name=reloc.type_name, symbol_index=reloc.symbol,
                symbol_name=symbol.name if symbol is not None else "")
    if symbol is None:
        return RelocSite(kind="other", note="the symbol index is out of range", **base)
    if reloc.offset % isa.INSN_SIZE or reloc.offset + isa.INSN_SIZE > section.size or not section.has_file_data:
        return RelocSite(kind="other", note="the offset is not an instruction of the section", **base)
    try:
        raw = reader.bytes_at(section.offset + reloc.offset, min(16, section.size - reloc.offset), "relocation site")
    except ParseError as exc:
        warnings.append(f"relocation at {section.name}+{reloc.offset:#x}: {exc}")
        return RelocSite(kind="other", note=f"the instruction could not be read: {exc}", **base)
    insn = isa.decode(raw, reloc.offset, elf.big_endian)
    return _classify(elf, names, insn, reloc.type, reloc.addend, symbol, base, doubted)


def _effect(site: RelocSite) -> Tuple:
    """What applying ``site`` does to its instruction: two relocations of one instruction with the same effect are
    a harmless repeat, any other pair is a conflict (every unusable ``other`` site has the same effect: none)."""
    if site.kind == "other":
        return ("other",)
    extern = site.symbol_name if site.kind in ("extern_call", "extern_var") else ""
    return site.kind, site.type, site.target_section, site.target_offset, extern


def _conflict(site: RelocSite) -> RelocSite:
    """``site`` made unresolved (kind ``other``, no target) because another relocation of its instruction
    disagrees with it: neither one's value is shown as a fact."""
    if site.kind == "other" and site.note == CONFLICT_NOTE:
        return site
    return replace(site, kind="other", target_section=None, target_offset=None, target_name="", note=CONFLICT_NOTE)


class _SeenOffsets:
    """Where (section, offset) pairs a join has met are in its site list: one int pair per site kept, so linear
    in their count."""

    def __init__(self) -> None:
        self._positions: Dict[int, int] = {}

    @staticmethod
    def _key(section: int, offset: int) -> int:
        return (section << 64) | (offset & ((1 << 64) - 1))

    def position(self, section: int, offset: int) -> Optional[int]:
        """The index of the site recorded for the pair, or None."""
        return self._positions.get(self._key(section, offset))

    def add(self, section: int, offset: int, position: int) -> None:
        self._positions[self._key(section, offset)] = position


def _classify(elf: ElfFile, names: Dict[Tuple[int, int], str], insn: isa.Insn, rtype: int, addend: Optional[int], symbol: Symbol,
              base: dict, doubted: bool = False) -> RelocSite:
    """The site of one relocation against code.  Every target that has a place in the object (map, data, function
    address, call) goes through :func:`_target`, the one rule that keeps a target outside its section (or in no
    real section) from being lifted, patched or referenced as a fact.  With ``doubted`` (the bytes may hold an
    earlier pass's patches), a target computed from the instruction's immediate (a call, a REL addend) is
    :data:`UNTRUSTED_BYTES_NOTE` instead: a patched immediate would give a wrong target inside the section."""
    if base["symbol_index"] == 0 or (not symbol.defined and not symbol.name):
        return RelocSite(kind="other", note="the relocation names no symbol (or an undefined one without a name)",
                         **base)
    if rtype == R_BPF_64_64 and insn.kind == "ldimm64":
        if not symbol.defined:
            return RelocSite(kind="extern_var", target_name=symbol.name, **base)
        target_section = symbol_section(elf, symbol)
        if target_section is None:
            return RelocSite(kind="other", note=_no_section_note(symbol), **base)
        extra = insn.imm if addend is None else addend
        if target_section.name in MAP_SECTIONS or target_section.name.startswith("maps/"):
            kind, offset = "map", symbol.value
        elif doubted and addend is None:
            return RelocSite(kind="other", note=UNTRUSTED_BYTES_NOTE, **base)
        elif target_section.executable:
            kind, offset = "func_addr", symbol.value + extra
        else:
            kind, offset = "data", symbol.value + extra
        note = READ_ONLY_DATA_NOTE if kind == "data" and not target_section.flags & SHF_WRITE else ""
        return _target(elf, names, symbol, base, kind, target_section, offset, note)
    if rtype == R_BPF_64_32 and insn.kind == "call_local":
        if not symbol.defined:
            return RelocSite(kind="extern_call", target_name=symbol.name, **base)
        target_section = symbol_section(elf, symbol)
        if target_section is None or not target_section.executable:
            return RelocSite(kind="other", note="the call's symbol is not in an executable section", **base)
        if doubted:
            return RelocSite(kind="other", note=UNTRUSTED_BYTES_NOTE, **base)
        offset = symbol.value + (insn.imm + 1) * isa.INSN_SIZE
        return _target(elf, names, symbol, base, "call", target_section, offset, "")
    return RelocSite(kind="other", note=f"not applied to a {insn.kind} instruction", **base)


def _no_section_note(symbol: Symbol) -> str:
    if symbol.shndx >= SHN_LORESERVE and not symbol.extended:
        return (f"the symbol's section does not exist: index {symbol.shndx:#x} is reserved (absolute, common or "
                "another special index), not a section of the object")
    return "the symbol's section does not exist"


def _target(elf: ElfFile, names: Dict[Tuple[int, int], str], symbol: Symbol, base: dict, kind: str, section,
            offset: int, note: str) -> RelocSite:
    """The one in-section rule of every relocation target: ``offset`` must lie inside ``section`` (the kernel
    rejects a map value or sub-program reference past its end, and a value past the end may lie in the next
    section, whose bytes are then neither its own nor marked), else the site is ``other`` with the reason (see
    :data:`OUTSIDE_NOTES`) and no target, so nothing lifts, patches or references it as a fact."""
    if not 0 <= offset < section.size:
        return RelocSite(kind="other", note=_outside_note(kind, note), **base)
    return RelocSite(kind=kind, target_section=section.index, target_offset=offset,
                     target_name=_display(elf, names, symbol, section.index, offset), note=note, **base)


def _outside_note(kind: str, note: str) -> str:
    if kind == "call":
        return OUTSIDE_CALL_NOTE
    if note == READ_ONLY_DATA_NOTE:
        return OUTSIDE_READ_ONLY_NOTE
    return OUTSIDE_TARGET_NOTE


def extern_slots(sites, reserved=(), cancelled: Optional[Callable[[], bool]] = None) -> Dict[str, int]:
    """Stub slot of every extern function called, in name order: 1, 2, 3, ... skipping the numbers in
    ``reserved`` (the kfunc BTF IDs the code calls directly), so that an extern never shares a stub (and its name)
    with a kfunc called by ID.  The pass over the sites polls ``cancelled``."""
    names = sorted({site.symbol_name for site in polled(sites, cancelled, "choosing the extern stub slots")
                    if site.kind == "extern_call" and site.symbol_name})
    taken = set(polled(reserved, cancelled, "choosing the extern stub slots"))
    result: Dict[str, int] = {}
    slot = 1
    for name in polled(names, cancelled, "choosing the extern stub slots"):
        while slot in taken:
            slot += 1
        result[name] = slot
        slot += 1
    return result


def _put32(buffer: bytearray, at: int, value: int, big_endian: bool) -> None:
    buffer[at:at + 4] = (value & MASK32).to_bytes(4, "big" if big_endian else "little")


def _source_register(buffer: bytes, big_endian: bool) -> int:
    regs = buffer[1]
    return regs & 0x0F if big_endian else regs >> 4


def _relative_slots(site: RelocSite, target: int, section_address: Callable[[int], Optional[int]]
                    ) -> Tuple[Optional[int], str]:
    """``(instructions from the one after ``site`` to ``target``, "")``, or ``(None, why it cannot be encoded)``:
    the one PC-relative encoding of every patch (sub-program calls and BPF_PSEUDO_FUNC references)."""
    what = "call" if site.kind == "call" else "function reference"
    site_base = section_address(site.section_index)
    if site_base is None:
        return None, f"the {what}'s section is not mapped in the view"
    delta = target - (site_base + site.offset + isa.INSN_SIZE)
    if delta % isa.INSN_SIZE or not -(1 << 31) <= delta // isa.INSN_SIZE < (1 << 31):
        return None, f"the {what} target is out of reach of a 32-bit instruction offset"
    return delta // isa.INSN_SIZE, ""


def call_targets(sites, section_address: Callable[[int], Optional[int]],
                 cancelled: Optional[Callable[[], bool]] = None) -> Dict[int, int]:
    """View address of every relocation site -> the address a local call there reaches.

    Only meaningful for ``call`` instructions with source register 1 (the
    caller checks the instruction): with a relocation, the encoded immediate
    is relative to the relocation's symbol, so the target comes from the
    joined site.  A site whose target is unknown or unmapped (an extern, an
    unsupported relocation) maps to ``isa.UNRESOLVED_CALL``.  Sites in
    unmapped sections are left out.
    """
    result: Dict[int, int] = {}
    for count, site in enumerate(sites):
        _poll(cancelled, count, "finding the relocated call targets")
        base = section_address(site.section_index)
        if base is None:
            continue
        target = isa.UNRESOLVED_CALL
        if site.kind == "call" and site.target_section is not None and site.target_offset is not None:
            target_base = section_address(site.target_section)
            if target_base is not None:
                target = target_base + site.target_offset
        result[base + site.offset] = target
    return result


def load_targets(sites, section_address: Callable[[int], Optional[int]],
                 cancelled: Optional[Callable[[], bool]] = None) -> Dict[int, Optional[int]]:
    """View address of every ``LD_IMM64`` relocation site -> the 64-bit value it loads once relocated.

    The encoded immediate of such an instruction is only the offset inside
    its target (often 0), so a lifter must not present it as the value.  The
    value is None when it is not known statically (an extern variable, or a
    target section that is not mapped).  Sites in unmapped sections are left
    out.  A load at a relocation site of another kind (``other``: a symbol or
    target that cannot be used) is not listed here but is in
    :func:`call_targets` (which lists every site), and
    :func:`provenance.resolve` lifts it as unresolved.
    """
    result: Dict[int, Optional[int]] = {}
    for count, site in enumerate(sites):
        _poll(cancelled, count, "finding the relocated load values")
        if site.kind not in LOAD_KINDS:
            continue
        base = section_address(site.section_index)
        if base is None:
            continue
        value: Optional[int] = None
        if site.target_section is not None and site.target_offset is not None:
            target_base = section_address(site.target_section)
            if target_base is not None and 0 <= target_base + site.target_offset < (1 << 64):
                value = target_base + site.target_offset
        result[base + site.offset] = value
    return result


def read_only_ranges(sites, elf: ElfFile, cancelled: Optional[Callable[[], bool]] = None,
                     problems: Optional[BoundedNotes] = None) -> Tuple[Tuple[int, int, int], ...]:
    """Distinct ``(section index, offset, size)`` ranges of the read-only data that ``LD_IMM64`` sites point at.

    These are the ``const volatile`` globals libbpf lets user space set before
    load (:data:`READ_ONLY_DATA_NOTE`): a view must not treat their compiled
    bytes as constants.  A range is the whole symbol that holds the target
    (``STT_OBJECT``/``STT_NOTYPE`` with a size).  A target that no symbol
    covers (a stripped or ``ld -r`` object) may be the base of a struct or an
    array that code reads at any offset, so its range runs from the target up
    to the next sized symbol or the section's end, never just a fixed load
    width.  Such ranges may nest (a later uncovered
    target lies inside an earlier one's range); the marking pass skips a range
    inside one it has just marked, so its work stays linear.  Linear in the
    sites (one binary search each), sorted by section and offset.  A site whose
    target lies outside its section is never silently dropped: it is counted
    in ``problems`` (:func:`join` already leaves such a site unresolved, see
    :data:`OUTSIDE_READ_ONLY_NOTE`).
    """
    outside = 0
    grouped = symbols_by_section(elf, cancelled, "finding the read-only data references (indexing the symbols)")
    starts: Dict[int, Tuple[List[int], List[Symbol]]] = {}
    found = set()
    for count, site in enumerate(sites):
        _poll(cancelled, count, "finding the read-only data references")
        if site.note != READ_ONLY_DATA_NOTE or site.target_section is None or site.target_offset is None:
            continue
        section = elf.section(site.target_section)
        if section is None or not 0 <= site.target_offset < section.size:
            outside += 1
            continue
        values, members = _members(starts, grouped, site.target_section, cancelled)
        position = bisect_right(values, site.target_offset) - 1
        holder = members[position] if position >= 0 else None
        if holder is not None and holder.value <= site.target_offset < holder.value + holder.size:
            found.add((site.target_section, holder.value, min(holder.size, section.size - holder.value)))
            continue
        end = values[position + 1] if position + 1 < len(values) else section.size
        found.add((site.target_section, site.target_offset, min(end, section.size) - site.target_offset))
    if outside and problems is not None:
        problems.append(f"{outside} read-only data references point outside their section; they are not marked "
                        "volatile and their loads lift as unresolved")
    return tuple(sorted(found))


def _members(starts: Dict[int, Tuple[List[int], List[Symbol]]], grouped, section_index: int,
             cancelled: Optional[Callable[[], bool]]) -> Tuple[List[int], List[Symbol]]:
    """The sized data symbols of a section and their sorted start values, built once per section (memoized in
    ``starts``)."""
    if section_index not in starts:
        members = [m for m in polled(grouped.get(section_index, ()), cancelled,
                                     "finding the read-only data references") if m.size > 0 and m.type in (0, 1)]
        starts[section_index] = ([m.value for m in members], members)
    return starts[section_index]


#: Printable characters before the terminating NUL that make read-only data a string rather than a scalar.
MIN_STRING_CHARS = 2
#: Sizes of the ranges typed as an unsigned integer unless they hold an exact string (see :func:`read_only_shape`).
SCALAR_SIZES = (1, 2, 4, 8)
_STRING_BYTES = frozenset(range(0x20, 0x7F)) | {0x09, 0x0A, 0x0D}


def read_only_shape(raw: bytes, size: int) -> str:
    """How to type the read-only range of ``size`` bytes holding ``raw``: ``"string"``, ``"int"`` or ``"bytes"``.

    A range of 1, 2, 4 or 8 bytes is a scalar (``"int"``) unless its
    printable characters fill it up to a single final NUL (``"abc\\0"``,
    ``"pid %d\\n\\0"``): small integers such as 12345 (``"90\\0\\0"``) or
    20000 (``" N\\0\\0"``) look like short strings padded with NULs, so
    NUL padding never makes a scalar-sized range a string.  Any other size
    is a ``"string"`` when it holds printable characters, a NUL and only NUL
    padding (a ``bpf_trace_printk`` format, say), else ``"bytes"``.  Bytes
    that could not be read (``raw`` shorter than ``size``) are never a string.
    """
    raw = bytes(raw)
    if len(raw) == size:
        end = raw.find(0)
        printable = end >= MIN_STRING_CHARS and all(byte in _STRING_BYTES for byte in raw[:end])
        if printable and (end == size - 1 if size in SCALAR_SIZES else not any(raw[end:])):
            return "string"
    return "int" if size in SCALAR_SIZES else "bytes"


def plan_patches(data, elf: ElfFile, sites, section_address: Callable[[int], Optional[int]],
                 slots: Dict[str, int], cancelled: Optional[Callable[[], bool]] = None
                 ) -> Tuple[Tuple[Patch, ...], Tuple[Tuple[RelocSite, str], ...]]:
    """``(patches, skipped sites with the reason)`` for applying ``sites`` to a view.

    ``section_address(index)`` gives the address a section is mapped at in the
    view (None when it is not mapped); ``slots`` comes from :func:`extern_slots`.
    """
    patches: List[Patch] = []
    skipped: List[Tuple[RelocSite, str]] = []
    for patch, site, why in iter_patches(data, elf, sites, section_address, slots, cancelled):
        if patch is not None:
            patches.append(patch)
        else:
            skipped.append((site, why))
    return tuple(patches), tuple(skipped)


def iter_patches(data, elf: ElfFile, sites, section_address: Callable[[int], Optional[int]],
                 slots: Dict[str, int], cancelled: Optional[Callable[[], bool]] = None
                 ) -> Iterator[Tuple[Optional[Patch], RelocSite, str]]:
    """:func:`plan_patches` one site at a time: ``(patch, site, "")`` or ``(None, site, why it is skipped)``.

    Nothing is kept between sites, so applying the patches as they come holds
    one patch in memory, not one per relocation.
    """
    reader = ByteReader(data, big_endian=elf.big_endian)
    for count, site in enumerate(sites):
        _poll(cancelled, count, "planning the relocation patches")
        if site.note == UNTRUSTED_BYTES_NOTE:  # a patch this pass would have applied, were the bytes certain
            yield None, site, UNTRUSTED_BYTES_NOTE
            continue
        if site.kind not in ("map", "data", "func_addr", "call", "extern_call"):
            continue
        section = elf.section(site.section_index)
        width = 16 if site.kind in ("map", "data", "func_addr") else 8
        if section is None or site.offset + width > section.size:
            yield None, site, "the instruction does not fit its section"
            continue
        try:
            original = reader.bytes_at(section.offset + site.offset, width, "relocation site")
        except ParseError as exc:
            yield None, site, str(exc)
            continue
        buffer = bytearray(original)
        if site.kind == "extern_call":
            slot = slots.get(site.symbol_name)
            if slot is None:
                yield None, site, "no stub slot for the extern"
                continue
            regs = buffer[1]
            buffer[1] = (regs & 0xF0) | isa.PSEUDO_KFUNC_CALL if elf.big_endian else \
                (regs & 0x0F) | (isa.PSEUDO_KFUNC_CALL << 4)
            _put32(buffer, 4, slot, elf.big_endian)
        else:
            target_base = section_address(site.target_section) if site.target_section is not None else None
            if target_base is None or site.target_offset is None:
                yield None, site, "the target section is not mapped in the view"
                continue
            target = target_base + site.target_offset
            # A call, and a function reference already in the BPF_PSEUDO_FUNC form (source register 4), are
            # PC-relative once loaded (as libbpf writes them): the patch keeps that form, so that the patched
            # instruction decodes to its target.  Any other LD_IMM64 gets the target's absolute address.
            relative = site.kind == "call" or (site.kind == "func_addr" and _source_register(
                buffer, elf.big_endian) == isa.PSEUDO_FUNC)
            if relative:
                slots_away, why = _relative_slots(site, target, section_address)
                if slots_away is None:
                    yield None, site, why
                    continue
                _put32(buffer, 4, slots_away, elf.big_endian)
                if site.kind == "func_addr":
                    _put32(buffer, 12, 0, elf.big_endian)
            else:
                if not 0 <= target < (1 << 64):
                    yield None, site, "the target address does not fit 64 bits"
                    continue
                _put32(buffer, 4, target, elf.big_endian)
                _put32(buffer, 12, target >> 32, elf.big_endian)
        if bytes(buffer) != original:
            yield Patch(site.section_index, site.offset, original, bytes(buffer), site), site, ""


# the record of applied patches

#: Version of the record :func:`merge_patch_record` writes (a record of another version is not trusted).
PATCH_RECORD_VERSION = 1
#: Patches one record holds: an object has at most ``MAX_RELOCATIONS`` relocations, so at most that many patches.
MAX_RECORDED_PATCHES = MAX_RELOCATIONS
#: Longest patch a record entry may hold (an ``LD_IMM64`` is 16 bytes).
MAX_PATCH_WIDTH = 16


def patch_file_offset(elf: ElfFile, patch: Patch) -> Optional[int]:
    """File offset of the bytes ``patch`` changes, or None when its section holds no file data."""
    section = elf.section(patch.section_index)
    if section is None or not section.has_file_data:
        return None
    return section.offset + patch.offset


#: Stands for a record of applied patches that exists but could not be fetched (the metadata query raised): like
#: any unreadable record, it is never replaced (see :func:`read_patch_record`).
UNREADABLE_RECORD = object()

#: Note of a pass that left an unreadable record in place instead of storing a new one over it.
RECORD_KEPT_NOTE = ("the stored record of applied relocation patches is not readable by this version, so it is kept "
                    "as it is (not replaced) and no relocation patches were applied in this pass: applying them "
                    "would leave patched bytes that no readable record describes")


@dataclass(frozen=True)
class PatchRecord:
    """A stored record of applied patches as this version reads it.

    ``entries`` are its well-formed ``(offset, original, patched)`` entries;
    ``kept`` its malformed items, unchanged (a merge stores them again rather
    than drop them); ``writable`` is False when the record exists but cannot be
    read (another version, a corrupt shape, a failed query, more entries than a
    record ever holds): then nothing may be stored over it.  ``notes`` say what
    was wrong.  ``incomplete`` counts patches an earlier pass left in the view
    that the record does not hold (beyond its cap, or a failed write-back).
    """

    entries: Tuple[Tuple[int, bytes, bytes], ...] = ()
    kept: Tuple[object, ...] = ()
    writable: bool = True
    notes: Tuple[str, ...] = ()
    incomplete: int = 0

    def doubt(self) -> str:
        """Why bytes restored through this record may still hold patches (``""`` when they cannot)."""
        if not self.writable:
            return "the record of applied relocation patches is not readable"
        if self.kept:
            return "the record of applied relocation patches has malformed entries"
        if self.incomplete:
            return (f"at least {self.incomplete} applied relocation patches are not in the record of applied "
                    "patches")
        return ""


def read_patch_record(record, cancelled: Optional[Callable[[], bool]] = None) -> PatchRecord:
    """The one reader of a stored record of applied patches (``None``: there is none, ``UNREADABLE_RECORD``: it
    could not be fetched, the caller noted why).

    At most ``MAX_RECORDED_PATCHES + 1`` entries are ever taken from the stored list (one more than the cap, to
    see that it was exceeded), so an oversized or corrupt record is never copied in full, and the conversion
    polls ``cancelled``.
    """
    if record is None:
        return PatchRecord()
    if record is UNREADABLE_RECORD:
        return PatchRecord(writable=False)
    notes = BoundedNotes()
    try:
        if record.get("version") != PATCH_RECORD_VERSION:
            raise ValueError(f"version {record.get('version')!r}, not {PATCH_RECORD_VERSION}")
        incomplete = record.get("incomplete", 0)
        if isinstance(incomplete, bool) or not isinstance(incomplete, int) or incomplete < 0:
            raise ValueError(f"incomplete {incomplete!r}, not a count")
        items = list(islice(polled(record.get("patches") or (), cancelled, "reading the record of applied "
                                   "relocation patches"), MAX_RECORDED_PATCHES + 1))
    except AnalysisCancelled:
        raise
    except Exception as exc:  # not a mapping, or a list Binary Ninja could not convert
        notes.append(f"the record of applied relocation patches is not readable ({_short(exc)}); the bytes are read "
                     "as they are, so relocations an earlier pass applied may be read again from patched bytes; the "
                     "record is kept as it is, never replaced")
        return PatchRecord(writable=False, notes=notes.freeze())
    entries: List[Tuple[int, bytes, bytes]] = []
    kept: List[object] = []
    for item in polled(islice(items, MAX_RECORDED_PATCHES), cancelled, "checking the record of applied relocation "
                       "patches"):
        try:
            offset, original, patched = int(item[0]), bytes.fromhex(item[1]), bytes.fromhex(item[2])
            if offset < 0 or not 0 < len(original) == len(patched) <= MAX_PATCH_WIDTH:
                raise ValueError("bad geometry")
        except Exception as exc:  # one malformed entry is skipped, the others are still used
            notes.append(f"a record entry of an applied relocation patch is malformed ({_short(exc)}); it is skipped "
                         "when the bytes are read and kept unchanged in the record")
            kept.append(item)
            continue
        entries.append((offset, original, patched))
    if len(items) > MAX_RECORDED_PATCHES:
        notes.append(f"the record of applied relocation patches holds more than {MAX_RECORDED_PATCHES} entries "
                     f"(at least {MAX_RECORDED_PATCHES + 1}); only the first {MAX_RECORDED_PATCHES} are used, and "
                     "the record is kept as it is, never replaced")
        return PatchRecord(tuple(entries), tuple(kept), False, notes.freeze(), incomplete)
    if incomplete:
        notes.append(f"at least {incomplete} relocation patches an earlier pass applied are not in the record of "
                     "applied patches; relocated values read from instruction bytes are left unresolved")
    return PatchRecord(tuple(entries), tuple(kept), True, notes.freeze(), incomplete)


def merge_patch_record(previous, entries, cancelled: Optional[Callable[[], bool]] = None, unrecorded: int = 0
                       ) -> Tuple[Dict[str, object], int]:
    """``(record, dropped)``: the record of applied patches ``previous`` (as :func:`read_patch_record` reads it, or
    None) with ``entries`` (``(file offset, original bytes, patched bytes)``) added, as plain metadata values.

    The annotation pass writes relocated values into the view, and Binary
    Ninja may keep those writes in the file bytes the next pass (and the
    lifter) reads; this record lets them be read as the file was.  A later
    entry at an offset replaces an earlier one; malformed items of
    ``previous`` are kept unchanged; entries beyond
    :data:`MAX_RECORDED_PATCHES` are counted in ``dropped``.  ``dropped``, ``unrecorded`` (patches the caller
    left in the view without an entry) and the ``previous`` count are stored as ``incomplete``, so that every later
    read knows the bytes may still hold patches (:meth:`PatchRecord.doubt`).  A ``previous``
    record that is not writable (see :class:`PatchRecord`) is never replaced:
    :class:`ParseError` (:data:`RECORD_KEPT_NOTE`).
    """
    parsed = previous if isinstance(previous, PatchRecord) else read_patch_record(previous, cancelled)
    if not parsed.writable:
        raise ParseError(RECORD_KEPT_NOTE)
    merged: Dict[int, Tuple[str, str]] = {}
    for count, (offset, original, patched) in enumerate(parsed.entries):
        _poll(cancelled, count, "merging the record of applied relocation patches")
        merged[offset] = (original.hex(), patched.hex())
    room = MAX_RECORDED_PATCHES - len(parsed.kept)
    dropped = 0
    for count, (offset, original, patched) in enumerate(entries):
        _poll(cancelled, count, "merging the record of applied relocation patches")
        if offset in merged or len(merged) < room:
            merged[int(offset)] = (bytes(original).hex(), bytes(patched).hex())
        else:
            dropped += 1
    ordered = sorted(polled(merged.items(), cancelled, "merging the record of applied relocation patches"))
    patches: List[object] = [[offset, original, patched] for offset, (original, patched) in
                             polled(ordered, cancelled, "merging the record of applied relocation patches")]
    patches.extend(parsed.kept)
    merged_record: Dict[str, object] = {"version": PATCH_RECORD_VERSION, "patches": patches}
    incomplete = parsed.incomplete + dropped + max(0, int(unrecorded))
    if incomplete:
        merged_record["incomplete"] = incomplete
    return merged_record, dropped


def _short(exc: BaseException) -> str:
    return str(exc)[:120] or type(exc).__name__


def restore_original(data: bytes, record, cancelled: Optional[Callable[[], bool]] = None
                     ) -> Tuple[ObjectData, Tuple[str, ...]]:
    """``(bytes, problems)``: ``data`` with every recorded patch (see :func:`merge_patch_record`) that it still
    holds put back to the file's original bytes, as :class:`ObjectData`.

    The one place that decides whether the bytes are the file's own: their
    ``doubt`` says why they may still hold patches (a record that is not
    readable, malformed entries kept in it, patches it does not hold, or a
    recorded site whose bytes are neither the patch nor the original: the user
    changed them since, read as they are and noted).  Linear in the record
    (at most :data:`MAX_RECORDED_PATCHES` entries).
    """
    notes = BoundedNotes()
    parsed = read_patch_record(record, cancelled)
    notes.extend(parsed.notes)
    doubt = parsed.doubt()
    if not parsed.entries:
        return ObjectData(data, doubt), notes.freeze()
    buffer = bytearray(data)
    changed = 0
    for count, (offset, original, patched) in enumerate(parsed.entries):
        _poll(cancelled, count, "reading the record of applied relocation patches")
        current = bytes(buffer[offset:offset + len(patched)])
        if current == patched:
            buffer[offset:offset + len(patched)] = original
        elif current != original:
            changed += 1
            notes.append(f"the bytes at file offset {offset:#x} changed after a relocation patch was applied there; "
                         "they are read as they are")
    if changed and not doubt:
        doubt = f"the bytes of at least {changed} recorded relocation patch sites changed since they were patched"
    return ObjectData(bytes(buffer), doubt), notes.freeze()
