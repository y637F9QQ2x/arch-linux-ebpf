"""The one provenance rule of relocation-sensitive instructions: which encoded values are facts.

In a relocatable object two kinds of instruction carry a value that the
loader (libbpf) computes from a relocation, not from the encoded bytes:

* a local call (``call`` with source register 1), whose immediate is
  relative to its relocation's symbol, not to the instruction;
* an ``LD_IMM64`` loading a plain value or a function reference (source
  register 0 or 4), whose encoded immediate is only the offset inside the
  relocation's target.

Every reader of those values (the lifter through :func:`resolve`, the
disassembly text through :func:`display_tokens`) goes through this
module, so the rule is stated once: the encoded value is shown as a fact only
where the object has no relocation and none may have been lost (a relocation
table that was not read, a section whose mapping could not be found).  A site
whose relocation exists but gives no usable value lifts as unresolved
(``isa.UNRESOLVED_CALL`` for a call, unimplemented for a load), never as the
encoded bytes.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from . import text
from .elf_records import ElfFile
from .errors import polled
from .isa import INSN_SIZE, MASK64, UNRESOLVED_CALL, Insn

__all__ = ["ADDRESS_TOKEN_KINDS", "AddressRanges", "ENCODED", "RELOCATABLE_LOAD_OPS", "RelocationFacts",
           "Resolution", "code_address_is_fact", "display_tokens", "relocation_role", "resolve", "uncertain_ranges"]

#: ``LD_IMM64`` forms whose value a relocation sets (a plain value and a function reference).
RELOCATABLE_LOAD_OPS = ("imm64", "func")


def relocation_role(insn: Insn) -> Optional[str]:
    """``"call"`` (a local call), ``"load"`` (an ``LD_IMM64`` a relocation may set) or None (any other)."""
    if insn.kind == "call_local":
        return "call"
    if insn.kind == "ldimm64" and insn.op in RELOCATABLE_LOAD_OPS:
        return "load"
    return None


def code_address_is_fact(insn: Insn) -> bool:
    """Whether the code address the text shows for ``insn`` (its PC-relative target) may be presented as an
    address: not for an instruction a relocation may redirect, since the text callback cannot see relocations."""
    return relocation_role(insn) is None


#: Token kinds whose value a disassembler presents as an address (a possible address, a code-relative target).
ADDRESS_TOKEN_KINDS = ("addr", "code")


def display_tokens(insn: Insn) -> List[text.Token]:
    """The text tokens of ``insn`` as the disassembly shows them, through the one provenance rule: on an
    instruction a relocation may set (:func:`relocation_role`), no token carries an address.  Its encoded value
    (a ``pc+N`` offset, or the offset inside an ``LD_IMM64``'s target) becomes a plain integer, so that a
    disassembler never resolves it to whatever happens to be mapped there; the lifter shows the relocated value
    (or unresolved).  The text callback cannot see relocations, so it applies this rule to every such
    instruction."""
    items = text.tokens(insn)
    if code_address_is_fact(insn):
        return items
    shown = []
    for token in items:
        if token.kind in ADDRESS_TOKEN_KINDS:
            value = insn.imm & MASK64 if token.kind == "code" else token.value & MASK64
            token = text.Token("int", token.text, value)
        shown.append(token)
    return shown


class AddressRanges:
    """Sorted, non-overlapping ``[start, end)`` address ranges with an O(log n) membership test."""

    __slots__ = ("_starts", "_ends")

    def __init__(self, ranges: Iterable[Tuple[int, int]] = ()) -> None:
        merged: list = []
        for start, end in sorted((int(s), int(e)) for s, e in ranges if e > s):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self._starts = tuple(item[0] for item in merged)
        self._ends = tuple(item[1] for item in merged)

    def __contains__(self, address: int) -> bool:
        position = bisect_right(self._starts, address) - 1
        return position >= 0 and address < self._ends[position]

    def __len__(self) -> int:
        return len(self._starts)

    def __bool__(self) -> bool:
        return bool(self._starts)


@dataclass(frozen=True)
class Resolution:
    """What the relocations say about one instruction (see :func:`lift_plan.plan`).

    ``call_target``: the target a local call reaches (``isa.UNRESOLVED_CALL`` when a relocation exists but gives
    no target); ``load_value``: the value an ``LD_IMM64`` loads; ``load_unknown``: a relocation exists but gives
    no static value.  All None/False: no relocation, the encoded value is the fact.
    """

    call_target: Optional[int] = None
    load_value: Optional[int] = None
    load_unknown: bool = False

    @property
    def provenance(self) -> str:
        """``"encoded"`` (from the instruction bytes), ``"relocated"`` (from a relocation) or ``"unresolved"``."""
        if self.load_unknown or self.call_target == UNRESOLVED_CALL:
            return "unresolved"
        if self.call_target is not None or self.load_value is not None:
            return "relocated"
        return "encoded"


ENCODED = Resolution()
UNRESOLVED_LOAD = Resolution(load_unknown=True)
UNRESOLVED_CALL_RESOLUTION = Resolution(call_target=UNRESOLVED_CALL)


def resolve(insn: Insn, calls: Mapping[int, int], loads: Mapping[int, Optional[int]], unknown: bool = False,
            uncertain: Optional[AddressRanges] = None) -> Resolution:
    """The one decision of the lifter for ``insn``.

    ``calls``: every relocation site (any kind) -> the target a local call there reaches (``UNRESOLVED_CALL``
    when unknown); ``loads``: every ``LD_IMM64`` relocation site with a load kind -> the value (None when it has
    no static value); ``unknown``: the relocations could not be read at all; ``uncertain``: address ranges where a
    relocation may have been lost (a table not read, a cap reached).  A load at a relocation site of another kind
    (an ``other`` site: its symbol or target could not be used) is unresolved, never its encoded offset.
    """
    role = relocation_role(insn)
    if role is None:
        return ENCODED
    if unknown:
        return UNRESOLVED_LOAD if role == "load" else UNRESOLVED_CALL_RESOLUTION
    address = insn.addr
    if role == "call":
        if address in calls:
            return Resolution(call_target=calls[address])
        if uncertain is not None and address in uncertain:
            return UNRESOLVED_CALL_RESOLUTION
        return ENCODED
    if address in loads:
        value = loads[address]
        return UNRESOLVED_LOAD if value is None else Resolution(load_value=value)
    if address in calls or (uncertain is not None and address in uncertain):
        return UNRESOLVED_LOAD
    return ENCODED


class RelocationFacts(dict):
    """What the relocations of one view say, for :func:`resolve`: relocation site -> the address a local call
    there reaches (the dict itself; every site of any kind is a key), in ``loads`` every ``LD_IMM64`` relocation
    site of a load kind -> the value it loads (None when it has no static value), in ``read_only`` the
    ``(address, size)`` ranges of the read-only data those loads point at (``const volatile`` globals).
    ``unknown``: the relocations could not be read, so every local call and load lifts as unresolved;
    ``uncertain``: the :class:`AddressRanges` of the sections whose relocations were not all read."""

    __slots__ = ("loads", "read_only", "owner", "unknown", "uncertain")

    def __init__(self, calls=(), loads=None, read_only=(), unknown: bool = False, uncertain=()) -> None:
        super().__init__(calls)
        self.loads: Dict[int, Optional[int]] = dict(loads or {})
        self.read_only: Tuple[Tuple[int, int], ...] = tuple(read_only)
        self.owner = None  # a weak reference to the view, for views cached under their object id
        self.unknown = bool(unknown)
        self.uncertain = AddressRanges(uncertain)

    @property
    def size(self) -> int:
        return len(self) + len(self.loads)


def uncertain_ranges(elf: ElfFile, section_address: Callable[[int], Optional[int]],
                     cancelled: Optional[Callable[[], bool]] = None) -> List[Tuple[int, int]]:
    """``[start, end)`` view ranges of the executable sections whose relocations were not all read
    (``elf.incomplete``): a local call or ``LD_IMM64`` there may have a relocation the file read does not list."""
    ranges: List[Tuple[int, int]] = []
    for index in polled(elf.incomplete, cancelled, "finding the sections with unread relocations"):
        section = elf.section(index)
        if section is None or not section.executable:
            continue
        base = section_address(index)
        if base is not None:
            ranges.append((base, base + max(section.size, INSN_SIZE)))
    return ranges
