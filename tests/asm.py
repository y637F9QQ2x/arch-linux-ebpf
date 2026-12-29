"""A tiny eBPF assembler for the tests: raw instruction bytes from fields, in either byte order."""

from __future__ import annotations


def insn(opcode: int, dst: int = 0, src: int = 0, off: int = 0, imm: int = 0, big_endian: bool = False) -> bytes:
    order = "big" if big_endian else "little"
    regs = ((dst & 0xF) << 4 | (src & 0xF)) if big_endian else ((src & 0xF) << 4 | (dst & 0xF))
    return (bytes([opcode & 0xFF, regs]) + (off & 0xFFFF).to_bytes(2, order) +
            (imm & 0xFFFF_FFFF).to_bytes(4, order))


def ld_imm64(dst: int, value: int, src: int = 0, big_endian: bool = False, next_imm=None) -> bytes:
    low = value & 0xFFFF_FFFF
    high = (value >> 32) & 0xFFFF_FFFF if next_imm is None else next_imm
    return insn(0x18, dst, src, 0, low, big_endian) + insn(0, 0, 0, 0, high, big_endian)


def program(*parts: bytes) -> bytes:
    return b"".join(parts)


# Common encodings (little endian unless big_endian=True is passed).
def mov64_imm(dst: int, imm: int, big_endian: bool = False) -> bytes:
    return insn(0xB7, dst, 0, 0, imm, big_endian)


def mov64_reg(dst: int, src: int, big_endian: bool = False) -> bytes:
    return insn(0xBF, dst, src, 0, 0, big_endian)


def call_helper(helper_id: int, big_endian: bool = False) -> bytes:
    return insn(0x85, 0, 0, 0, helper_id, big_endian)


def call_local(imm: int, big_endian: bool = False) -> bytes:
    return insn(0x85, 0, 1, 0, imm, big_endian)


def call_kfunc(imm: int, big_endian: bool = False) -> bytes:
    return insn(0x85, 0, 2, 0, imm, big_endian)


def exit_insn(big_endian: bool = False) -> bytes:
    return insn(0x95, big_endian=big_endian)
