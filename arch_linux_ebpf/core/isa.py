"""Decoding of Linux kernel eBPF instructions into frozen :class:`Insn` records.

The encoding follows the kernel's ``Documentation/bpf/standardization/
instruction-set.rst``: an 8-byte instruction holds the opcode, the destination
and source register nibbles, a signed 16-bit offset and a signed 32-bit
immediate; ``LD_IMM64`` (opcode ``0x18``) spans two 8-byte slots.  Byte order
follows the object: in a big-endian object the register byte holds the
destination register in its high nibble.

:func:`decode` never raises on bad input bytes: an opcode or field combination
that the kernel rejects becomes an :class:`Insn` with ``valid`` False and a
reason; fewer bytes than an instruction needs give ``length`` 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional

__all__ = [
    "ALU_OPS", "ATOMIC_OPS", "BPF_ALU", "BPF_ALU64", "BPF_JMP", "BPF_JMP32", "BPF_LD", "BPF_LDX", "BPF_ST",
    "BPF_STX", "HELPER_BASE", "HELPER_SLOTS", "INSN_SIZE", "Insn", "JMP_OPS", "KFUNC_BASE", "KFUNC_SLOTS",
    "LD_IMM64_PSEUDO", "MEM_SIZES", "MODULE_KFUNC_NOTE", "PSEUDO_CALL", "PSEUDO_FUNC", "PSEUDO_KFUNC_CALL", "REG_COUNT",
    "UNRESOLVED_CALL", "decode", "helper_address", "helper_id_at", "kfunc_address", "kfunc_id_at", "kfunc_identity_known",
]

INSN_SIZE = 8
REG_COUNT = 11  # r0 .. r10

BPF_LD, BPF_LDX, BPF_ST, BPF_STX, BPF_ALU, BPF_JMP, BPF_JMP32, BPF_ALU64 = range(8)

#: Memory access size code (opcode bits 3-4) to bytes.
MEM_SIZES = (4, 2, 1, 8)

#: ALU operation codes (opcode high nibble) to operation names; DIV and MOD become sdiv/smod with offset 1.
ALU_OPS = MappingProxyType({0x00: "add", 0x10: "sub", 0x20: "mul", 0x30: "div", 0x40: "or", 0x50: "and", 0x60: "lsh",
           0x70: "rsh", 0x80: "neg", 0x90: "mod", 0xa0: "xor", 0xb0: "mov", 0xc0: "arsh", 0xd0: "end"})
#: Conditional jump codes to names (JA, CALL and EXIT are decoded separately).
JMP_OPS = MappingProxyType({0x10: "jeq", 0x20: "jgt", 0x30: "jge", 0x40: "jset", 0x50: "jne", 0x60: "jsgt", 0x70: "jsge",
           0xa0: "jlt", 0xb0: "jle", 0xc0: "jslt", 0xd0: "jsle"})
#: Atomic operation immediates to ``(name, fetch)``.
ATOMIC_OPS = MappingProxyType({0x00: ("add", False), 0x01: ("add", True), 0x40: ("or", False), 0x41: ("or", True),
              0x50: ("and", False), 0x51: ("and", True), 0xa0: ("xor", False), 0xa1: ("xor", True),
              0xe1: ("xchg", True), 0xf1: ("cmpxchg", True), 0x100: ("load_acq", False),
              0x110: ("store_rel", False)})
#: ``LD_IMM64`` source-register pseudo forms.
LD_IMM64_PSEUDO = MappingProxyType({0: "imm64", 1: "map_fd", 2: "map_value", 3: "btf_id", 4: "func", 5: "map_idx",
                   6: "map_idx_value"})
PSEUDO_CALL = 1
PSEUDO_KFUNC_CALL = 2
PSEUDO_FUNC = 4

#: Where calls to helpers and kernel functions point in the lifted code: one 8-byte slot per helper ID or
#: per kfunc BTF ID (or per extern slot in a relocated object).  The adapter maps named stubs there.
HELPER_BASE = 0x10_0000_0000
HELPER_SLOTS = 0x10000
KFUNC_BASE = 0x20_0000_0000
KFUNC_SLOTS = 1 << 32
#: Target of a call whose destination cannot be known without its relocation (``call -1`` placeholders).
UNRESOLVED_CALL = HELPER_BASE - INSN_SIZE

MASK32 = 0xFFFF_FFFF
MASK64 = 0xFFFF_FFFF_FFFF_FFFF


def helper_address(helper_id: int) -> Optional[int]:
    """The stub address of helper ``helper_id``, or None outside the helper ID range."""
    if 0 <= helper_id < HELPER_SLOTS:
        return HELPER_BASE + helper_id * INSN_SIZE
    return None


def kfunc_address(imm: int) -> int:
    """The stub address of the kernel function (BTF ID or extern slot) ``imm``."""
    return KFUNC_BASE + (imm & MASK32) * INSN_SIZE


def kfunc_identity_known(insn: "Insn") -> bool:
    """The one rule of a kfunc call's identity: its immediate names a kernel function only in vmlinux's BTF
    (``off`` 0).  With another ``off`` (a module's BTF, an ``fd_array`` index the loader chooses) the same immediate
    names a function of another BTF object, so it is never shown, lifted, counted or given a stub as the vmlinux
    kfunc of that ID."""
    return insn.kind == "call_kfunc" and insn.off == 0


#: How a kfunc call whose BTF object is not vmlinux is described (see :func:`kfunc_identity_known`).
MODULE_KFUNC_NOTE = ("a kfunc call into a module's BTF (a nonzero offset field, an fd_array index): which kernel "
                     "function it calls is not known statically")


def helper_id_at(address: int) -> Optional[int]:
    if HELPER_BASE <= address < HELPER_BASE + HELPER_SLOTS * INSN_SIZE and address % INSN_SIZE == 0:
        return (address - HELPER_BASE) // INSN_SIZE
    return None


def kfunc_id_at(address: int) -> Optional[int]:
    if KFUNC_BASE <= address < KFUNC_BASE + KFUNC_SLOTS * INSN_SIZE and address % INSN_SIZE == 0:
        return (address - KFUNC_BASE) // INSN_SIZE
    return None


@dataclass(frozen=True)
class Insn:
    """One decoded instruction.

    ``kind`` is one of ``alu``, ``mov``, ``movsx``, ``neg``, ``end``, ``addr_space_cast``, ``ldimm64``,
    ``ld_legacy``, ``ldx``, ``ldxsx``, ``st``, ``stx``, ``atomic``, ``ja``, ``jcond``, ``call_helper``,
    ``call_local``, ``call_kfunc``, ``exit`` or ``invalid``.  ``gotox`` (an indirect ``ja``) has no target.  ``op`` names the operation inside the kind
    (``add``, ``sdiv``, ``jsgt``, ``to_be``, ``cmpxchg``, ...).  ``width`` is 32 or 64 for ALU and jump
    instructions, ``size`` the memory access size in bytes.  ``target`` is the absolute address of a jump,
    local call or ``LD_IMM64`` function reference.
    """

    addr: int
    length: int
    opcode: int
    cls: int
    dst: int
    src: int
    off: int
    imm: int
    kind: str
    op: str = ""
    width: int = 0
    size: int = 0
    source: str = ""
    imm64: int = 0
    next_imm: int = 0
    target: Optional[int] = None
    fetch: bool = False
    valid: bool = True
    reason: str = ""

    @property
    def is_branch(self) -> bool:
        return self.kind in ("ja", "jcond", "exit")

    @property
    def is_call(self) -> bool:
        return self.kind in ("call_helper", "call_local", "call_kfunc")


def _invalid(addr: int, length: int, opcode: int, cls: int, dst: int, src: int, off: int, imm: int,
             reason: str) -> Insn:
    return Insn(addr, length, opcode, cls, dst, src, off, imm, "invalid", valid=False, reason=reason)


def _fields(data, big_endian: bool) -> tuple:
    order = "big" if big_endian else "little"
    regs = data[1]
    dst, src = (regs >> 4, regs & 0xF) if big_endian else (regs & 0xF, regs >> 4)
    off = int.from_bytes(bytes(data[2:4]), order, signed=True)
    imm = int.from_bytes(bytes(data[4:8]), order, signed=True)
    return data[0], dst, src, off, imm


def decode(data, addr: int = 0, big_endian: bool = False) -> Insn:
    """Decode the instruction at the start of ``data`` (bytes-like), located at ``addr``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("decode needs bytes, bytearray or memoryview")
    if not isinstance(addr, int) or isinstance(addr, bool):
        raise TypeError("addr must be an int")
    data = bytes(data[:16]) if isinstance(data, memoryview) else data
    if len(data) < INSN_SIZE:
        return _invalid(addr, 0, data[0] if data else 0, (data[0] & 7) if data else 0, 0, 0, 0, 0,
                        "truncated instruction")
    opcode, dst, src, off, imm = _fields(data, big_endian)
    cls = opcode & 7
    if dst >= REG_COUNT or src >= REG_COUNT:
        return _invalid(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "register number above r10")
    if cls in (BPF_ALU, BPF_ALU64):
        return _decode_alu(addr, opcode, cls, dst, src, off, imm)
    if cls in (BPF_JMP, BPF_JMP32):
        return _decode_jmp(addr, opcode, cls, dst, src, off, imm)
    if cls == BPF_LD:
        return _decode_ld(data, addr, opcode, dst, src, off, imm, big_endian)
    return _decode_mem(addr, opcode, cls, dst, src, off, imm)


def _decode_alu(addr: int, opcode: int, cls: int, dst: int, src: int, off: int, imm: int) -> Insn:
    width = 64 if cls == BPF_ALU64 else 32
    code = opcode & 0xF0
    source = "X" if opcode & 0x08 else "K"
    name = ALU_OPS.get(code)

    def bad(reason: str) -> Insn:
        return _invalid(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, reason)

    def ok(kind: str, op: str, **extra) -> Insn:
        return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, kind, op, width, source=source, **extra)

    if name is None:
        return bad("undefined ALU operation")
    if name == "end":
        if src or off:
            return bad("byte swap uses reserved fields")
        if imm not in (16, 32, 64):
            return bad("byte swap width is not 16, 32 or 64")
        if cls == BPF_ALU64:
            if source == "X":
                return bad("undefined 64-bit byte swap form")
            return ok("end", "bswap", size=imm // 8)
        return ok("end", "to_be" if source == "X" else "to_le", size=imm // 8)
    if name == "neg":
        if source == "X" or src or off or imm:
            return bad("negation uses reserved fields")
        return ok("neg", "neg")
    if name == "mov":
        if source == "K":
            if src or off:
                return bad("move immediate uses reserved fields")
            return ok("mov", "mov")
        if off == 1 and cls == BPF_ALU64:
            return ok("addr_space_cast", "addr_space_cast")
        if imm:
            return bad("register move uses reserved fields")
        if off == 0:
            return ok("mov", "mov")
        if off in (8, 16) or (off == 32 and cls == BPF_ALU64):
            return ok("movsx", "movsx", size=off // 8)
        return bad("undefined sign-extending move width")
    if name in ("div", "mod"):
        if off not in (0, 1):
            return bad("division offset is neither 0 (unsigned) nor 1 (signed)")
        name = ("s" + name) if off == 1 else name
    elif off:
        return bad("ALU operation uses the reserved offset field")
    if source == "K" and src:
        return bad("ALU immediate form uses the source register field")
    if source == "X" and imm:
        return bad("ALU register form uses the immediate field")
    return ok("alu", name)


def _decode_jmp(addr: int, opcode: int, cls: int, dst: int, src: int, off: int, imm: int) -> Insn:
    width = 32 if cls == BPF_JMP32 else 64
    code = opcode & 0xF0
    source = "X" if opcode & 0x08 else "K"

    def bad(reason: str) -> Insn:
        return _invalid(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, reason)

    if code == 0x00:
        if source == "X":
            if cls == BPF_JMP32 or src or off or imm:
                return bad("indirect jump uses reserved fields or the JMP32 class")
            return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "ja", "gotox", width, source="X")
        if cls == BPF_JMP32:
            if dst or src or off:
                return bad("gotol uses reserved fields")
            return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "ja", "gotol", width, source="K",
                        target=addr + (imm + 1) * INSN_SIZE)
        if dst or src or imm:
            return bad("goto uses reserved fields")
        return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "ja", "goto", width, source="K",
                    target=addr + (off + 1) * INSN_SIZE)
    if code == 0x80:
        if cls == BPF_JMP32 or source == "X":
            return bad("call form is not supported (callx or JMP32 call)")
        if dst:
            return bad("call uses the destination register field")
        if src == 0:
            if off:
                return bad("helper call uses the offset field")
            return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "call_helper", "call", width, source="K")
        if src == PSEUDO_CALL:
            if off:
                return bad("local call uses the offset field")
            return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "call_local", "call", width, source="K",
                        target=addr + (imm + 1) * INSN_SIZE)
        if src == PSEUDO_KFUNC_CALL:
            return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "call_kfunc", "call", width, source="K")
        return bad("undefined call source")
    if code == 0x90:
        if cls == BPF_JMP32 or source == "X" or dst or src or off or imm:
            return bad("exit uses reserved fields or a JMP32/register form")
        return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "exit", "exit", width, source="K")
    if code == 0xE0:
        # BPF_JCOND: the only form the UAPI defines is may_goto (source register BPF_MAY_GOTO = 0), a jump the
        # kernel takes once a loop's iteration budget is used up.
        if cls == BPF_JMP32 or source == "X" or dst or src or imm:
            return bad("conditional pseudo jump other than may_goto")
        return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "jcond", "may_goto", width, source="K",
                    target=addr + (off + 1) * INSN_SIZE)
    name = JMP_OPS.get(code)
    if name is None:
        return bad("undefined jump operation")
    if source == "K" and src:
        return bad("conditional jump immediate form uses the source register field")
    if source == "X" and imm:
        return bad("conditional jump register form uses the immediate field")
    return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "jcond", name, width, source=source,
                target=addr + (off + 1) * INSN_SIZE)


def _decode_ld(data, addr: int, opcode: int, dst: int, src: int, off: int, imm: int, big_endian: bool) -> Insn:
    mode = opcode & 0xE0
    size = MEM_SIZES[(opcode >> 3) & 3]

    def bad(reason: str, length: int = INSN_SIZE) -> Insn:
        return _invalid(addr, length, opcode, BPF_LD, dst, src, off, imm, reason)

    if opcode == 0x18:
        if len(data) < 2 * INSN_SIZE:
            return bad("LD_IMM64 is truncated (it needs 16 bytes)", 0)
        if off:
            return bad("LD_IMM64 uses the offset field", 2 * INSN_SIZE)
        op2, dst2, src2, off2, imm2 = _fields(data[INSN_SIZE:], big_endian)
        if op2 or dst2 or src2 or off2:
            return bad("LD_IMM64 second slot is not empty", 2 * INSN_SIZE)
        pseudo = LD_IMM64_PSEUDO.get(src)
        if pseudo is None:
            return bad("undefined LD_IMM64 pseudo source", 2 * INSN_SIZE)
        imm64 = ((imm2 & MASK32) << 32) | (imm & MASK32)
        target = addr + (imm + 1) * INSN_SIZE if src == PSEUDO_FUNC else None
        return Insn(addr, 2 * INSN_SIZE, opcode, BPF_LD, dst, src, off, imm, "ldimm64", pseudo, 64, 8,
                    imm64=imm64, next_imm=imm2, target=target)
    if mode in (0x20, 0x40) and size != 8:
        legacy = "abs" if mode == 0x20 else "ind"
        if dst or off or (legacy == "abs" and src):
            return bad("legacy packet load uses reserved fields")
        return Insn(addr, INSN_SIZE, opcode, BPF_LD, dst, src, off, imm, "ld_legacy", legacy, 0, size)
    return bad("undefined LD form")


def _decode_mem(addr: int, opcode: int, cls: int, dst: int, src: int, off: int, imm: int) -> Insn:
    mode = opcode & 0xE0
    size = MEM_SIZES[(opcode >> 3) & 3]

    def bad(reason: str) -> Insn:
        return _invalid(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, reason)

    if cls == BPF_LDX:
        if imm:
            return bad("load uses the immediate field")
        if mode == 0x60:
            return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "ldx", "load", 0, size)
        if mode == 0x80 and size != 8:
            return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "ldxsx", "load_sx", 0, size)
        return bad("undefined LDX mode")
    if cls == BPF_ST:
        if mode != 0x60:
            return bad("undefined ST mode")
        if src:
            return bad("store immediate uses the source register field")
        return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "st", "store", 0, size)
    if mode == 0x60:
        if imm:
            return bad("store register uses the immediate field")
        return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "stx", "store", 0, size)
    if mode == 0xC0:
        found = ATOMIC_OPS.get(imm)
        if found is None:
            return bad("undefined atomic operation")
        name, fetch = found
        if name not in ("load_acq", "store_rel") and size not in (4, 8):
            return bad("atomic read-modify-write needs a 32- or 64-bit access")
        return Insn(addr, INSN_SIZE, opcode, cls, dst, src, off, imm, "atomic", name, 0, size, fetch=fetch)
    return bad("undefined STX mode")
