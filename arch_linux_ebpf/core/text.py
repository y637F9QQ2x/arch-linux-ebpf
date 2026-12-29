"""Disassembly text in the style of the kernel verifier's log (``kernel/bpf/disasm.c``).

:func:`tokens` turns an :class:`~.isa.Insn` into :class:`Token` records that
the adapter maps one to one onto Binary Ninja's instruction text tokens;
:func:`render` joins them into the plain text.  64-bit operations use ``r0`` to
``r10``, 32-bit ALU and JMP32 operations ``w0`` to ``w10``; jump and call
targets are ``pc+N`` instruction offsets that carry the absolute target
address as their value.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import List, Optional, Tuple

from . import helpers
from .isa import Insn, MASK32, MASK64, helper_address, kfunc_address, kfunc_identity_known

__all__ = ["KINDS", "Token", "branch_targets", "render", "text_of", "tokens"]

#: Token kinds: text, mnemonic (keywords such as ``if``/``goto``/``call``), reg, int, addr (a possible address),
#: code (a code-relative target), begin_mem, end_mem.
KINDS = ("text", "mnemonic", "reg", "int", "addr", "code", "begin_mem", "end_mem")

ALU_SYMBOLS = MappingProxyType({
    "add": "+=", "sub": "-=", "mul": "*=", "div": "/=", "sdiv": "s/=", "or": "|=", "and": "&=", "lsh": "<<=",
    "rsh": ">>=", "mod": "%=", "smod": "s%=", "xor": "^=", "arsh": "s>>=",
})
JMP_SYMBOLS = MappingProxyType({
    "jeq": "==", "jgt": ">", "jge": ">=", "jset": "&", "jne": "!=", "jsgt": "s>", "jsge": "s>=", "jlt": "<",
    "jle": "<=", "jslt": "s<", "jsle": "s<=",
})
ATOMIC_SYMBOLS = MappingProxyType({"add": "+=", "or": "|=", "and": "&=", "xor": "^="})
SIZE_NAMES = MappingProxyType({1: "u8", 2: "u16", 4: "u32", 8: "u64"})


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    value: int = 0


def _signed_offset(value: int) -> str:
    return f"+{value}" if value >= 0 else str(value)


class _Builder:
    def __init__(self) -> None:
        self.items: List[Token] = []

    def add(self, kind: str, text: str, value: int = 0) -> "_Builder":
        self.items.append(Token(kind, text, value))
        return self

    def text(self, text: str) -> "_Builder":
        return self.add("text", text)

    def reg(self, number: int, wide: bool = True) -> "_Builder":
        return self.add("reg", f"{'r' if wide else 'w'}{number}")

    def mem(self, size: int, base: int, off: int, signed: bool = False) -> "_Builder":
        type_name = SIZE_NAMES[size].replace("u", "s") if signed else SIZE_NAMES[size]
        self.add("begin_mem", "*(").text(f"{type_name} *)(").reg(base).text(" ")
        self.add("int", _signed_offset(off), off & MASK64)
        return self.add("end_mem", ")")

    def target(self, insn: Insn, delta: int) -> "_Builder":
        return self.add("code", f"pc{_signed_offset(delta)}", (insn.target or 0) & MASK64)


def tokens(insn: Insn) -> List[Token]:
    """The verifier-style tokens of ``insn`` (an invalid instruction renders as ``invalid``)."""
    out = _Builder()
    kind = insn.kind
    wide = insn.width != 32
    if kind == "invalid":
        out.add("mnemonic", "invalid").text(f" (opcode 0x{insn.opcode:02x})")
    elif kind == "alu":
        out.reg(insn.dst, wide).text(f" {ALU_SYMBOLS[insn.op]} ")
        if insn.source == "X":
            out.reg(insn.src, wide)
        else:
            out.add("int", str(insn.imm), insn.imm & (MASK64 if wide else MASK32))
    elif kind == "mov":
        out.reg(insn.dst, wide).text(" = ")
        if insn.source == "X":
            out.reg(insn.src, wide)
        else:
            out.add("int", str(insn.imm), insn.imm & (MASK64 if wide else MASK32))
    elif kind == "movsx":
        out.reg(insn.dst, wide).text(f" = (s{insn.size * 8})").reg(insn.src, wide)
    elif kind == "neg":
        out.reg(insn.dst, wide).text(" = -").reg(insn.dst, wide)
    elif kind == "end":
        prefix = {"to_be": "be", "to_le": "le", "bswap": "bswap"}[insn.op]
        out.reg(insn.dst).text(" = ").add("mnemonic", f"{prefix}{insn.imm}").text(" ").reg(insn.dst)
    elif kind == "addr_space_cast":
        out.reg(insn.dst).text(" = ").add("mnemonic", "addr_space_cast").text("(").reg(insn.src)
        out.text(", ").add("int", str((insn.imm >> 16) & 0xFFFF), (insn.imm >> 16) & 0xFFFF).text(", ")
        out.add("int", str(insn.imm & 0xFFFF), insn.imm & 0xFFFF).text(")")
    elif kind == "ldimm64":
        _ld_imm64(out, insn)
    elif kind == "ld_legacy":
        out.reg(0).text(" = ").add("begin_mem", "*(").text(f"{SIZE_NAMES[insn.size]} *)skb[")
        if insn.op == "ind":
            out.reg(insn.src).text(" + ")
        out.add("int", str(insn.imm), insn.imm & MASK32).add("end_mem", "]")
    elif kind == "ldx":
        out.reg(insn.dst).text(" = ").mem(insn.size, insn.src, insn.off)
    elif kind == "ldxsx":
        out.reg(insn.dst).text(" = ").mem(insn.size, insn.src, insn.off, signed=True)
    elif kind == "st":
        out.mem(insn.size, insn.dst, insn.off).text(" = ").add("int", str(insn.imm), insn.imm & MASK64)
    elif kind == "stx":
        out.mem(insn.size, insn.dst, insn.off).text(" = ").reg(insn.src)
    elif kind == "atomic":
        _atomic(out, insn)
    elif kind == "ja" and insn.op == "gotox":
        out.add("mnemonic", "gotox").text(" ").reg(insn.dst)
    elif kind == "ja":
        delta = insn.imm if insn.op == "gotol" else insn.off
        out.add("mnemonic", insn.op).text(" ").target(insn, delta)
    elif kind == "jcond" and insn.op == "may_goto":
        out.add("mnemonic", "may_goto").text(" ").target(insn, insn.off)
    elif kind == "jcond":
        out.add("mnemonic", "if").text(" ").reg(insn.dst, wide).text(f" {JMP_SYMBOLS[insn.op]} ")
        if insn.source == "X":
            out.reg(insn.src, wide)
        else:
            value = insn.imm & MASK32
            out.add("int", f"0x{value:x}", insn.imm & (MASK64 if wide else MASK32))
        out.text(" ").add("mnemonic", "goto").text(" ").target(insn, insn.off)
    elif kind == "call_helper":
        address = helper_address(insn.imm)
        out.add("mnemonic", "call").text(" ")
        out.add("addr" if address is not None else "text", f"{helpers.helper_name(insn.imm)}#{insn.imm}",
                address or 0)
    elif kind == "call_local":
        out.add("mnemonic", "call").text(" ").target(insn, insn.imm)
    elif kind == "call_kfunc" and kfunc_identity_known(insn):
        out.add("mnemonic", "call").text(" ").add("addr", f"kfunc#{insn.imm}", kfunc_address(insn.imm))
    elif kind == "call_kfunc":  # another BTF object than vmlinux: the ID is shown as a plain number, no address
        out.add("mnemonic", "call").text(" kfunc#").add("int", str(insn.imm), insn.imm & MASK32)
        out.text(" (module BTF ").add("int", str(insn.off), insn.off & MASK64).text(")")
    else:  # exit
        out.add("mnemonic", "exit")
    return out.items


def _ld_imm64(out: _Builder, insn: Insn) -> None:
    out.reg(insn.dst).text(" = ")
    pseudo = insn.op
    if pseudo == "imm64":
        out.add("addr", f"0x{insn.imm64:x}", insn.imm64)
    elif pseudo == "func":
        out.add("mnemonic", "func").text("(").target(insn, insn.imm).text(")")
    elif pseudo == "btf_id":
        out.add("mnemonic", "btf_id").text("(").add("int", str(insn.imm & MASK32), insn.imm & MASK32).text(")")
    else:
        label = "fd" if pseudo in ("map_fd", "map_value") else "idx"
        out.add("mnemonic", "map").text(f"[{label}:").add("int", str(insn.imm & MASK32), insn.imm & MASK32)
        out.text("]")
        if pseudo in ("map_value", "map_idx_value"):
            out.text("[0]+").add("int", str(insn.next_imm & MASK32), insn.next_imm & MASK32)


def _atomic(out: _Builder, insn: Insn) -> None:
    size_name = SIZE_NAMES[insn.size]
    suffix = "64" if insn.size == 8 else ""

    def pointer(base: int) -> None:
        out.text(f"(({size_name} *)(").reg(base).text(" ")
        out.add("int", _signed_offset(insn.off), insn.off & MASK64).text(")")

    if insn.op == "load_acq":  # dst = load_acquire(src + off), as the kernel prints it
        out.reg(insn.dst).text(" = ").add("mnemonic", "load_acquire")
        pointer(insn.src)
        out.text(")")
    elif insn.op == "store_rel":
        out.add("mnemonic", "store_release")
        pointer(insn.dst)
        out.text(", ").reg(insn.src).text(")")
    elif not insn.fetch:
        out.add("mnemonic", "lock").text(" ").mem(insn.size, insn.dst, insn.off)
        out.text(f" {ATOMIC_SYMBOLS[insn.op]} ").reg(insn.src)
    elif insn.op == "cmpxchg":
        out.reg(0).text(" = ").add("mnemonic", f"atomic{suffix}_cmpxchg")
        pointer(insn.dst)
        out.text(", ").reg(0).text(", ").reg(insn.src).text(")")
    else:
        name = "xchg" if insn.op == "xchg" else f"fetch_{insn.op}"
        out.reg(insn.src).text(" = ").add("mnemonic", f"atomic{suffix}_{name}")
        pointer(insn.dst)
        out.text(", ").reg(insn.src).text(")")


def render(items: List[Token]) -> str:
    return "".join(token.text for token in items)


def text_of(insn: Insn) -> str:
    return render(tokens(insn))


def branch_targets(insn: Insn) -> Tuple[Optional[int], ...]:
    """Absolute addresses ``insn`` refers to as code (jump target, local call, function reference)."""
    return (insn.target,) if insn.target is not None else ()
