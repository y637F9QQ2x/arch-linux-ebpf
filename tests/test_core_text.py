"""Disassembly text: llvm-objdump's listing of the golden objects as the oracle, plus the verifier-style forms."""

from __future__ import annotations

import re

import pytest

from arch_linux_ebpf.core import elf_records, isa, text
from asm import insn, ld_imm64
from golden_objects import NAMES, big_endian, object_bytes, objdump_text

_LINE = re.compile(r"\s+(\d+):\t([0-9a-f]{2}(?: [0-9a-f]{2})*)\t(.*)$")
_NUMBER = re.compile(r"[-+]?(?:0x[0-9a-f]+|\d+)")


def normalize(line: str, wide: bool) -> str:
    """One spelling for both syntaxes: LLVM's and the kernel verifier's.

    Differences that are only spelling: LLVM writes ``w`` registers for 32-bit
    loads and stores and the kernel ``r``; LLVM prints jump offsets as ``+0x3``
    with a label, the kernel as ``pc+3``; LLVM names atomics ``xchg_64`` /
    ``cmpxchg_64`` and the kernel ``atomic64_xchg`` / ``atomic64_cmpxchg``;
    LLVM calls helpers by number and appends ``ll`` to 64-bit immediates.
    Numbers are compared as their value (32 bits, or 64 for LD_IMM64).
    """
    line = re.sub(r" <[^<>]*>$", "", line)
    line = line.replace(" ll", "")
    line = re.sub(r"\b(goto|gotol|call) pc", r"\1 ", line)
    line = re.sub(r"call bpf_\w+#(\d+)", r"call \1", line)
    line = re.sub(r"\bw(\d+)\b", r"r\1", line)
    line = re.sub(r"\bcmpxchg_64\((r\d+) \+ ([^,]+), ", r"atomic64_cmpxchg((u64 *)(\1 + \2), ", line)
    line = re.sub(r"(?<!cmp)\bxchg_64\((r\d+) \+ ([^,]+), ", r"atomic64_xchg((u64 *)(\1 + \2), ", line)
    line = line.replace("atomic64_", "atomic_")
    line = line.replace(" ", "")
    bits = 64 if wide else 32
    return _NUMBER.sub(lambda m: str(int(m.group(0), 0) & ((1 << bits) - 1)), line)


def _golden_pairs(name: str):
    data = object_bytes(name)
    elf = elf_records.parse_elf(data)
    body = b""
    for line in objdump_text(name).splitlines():
        header = re.match(r"Disassembly of section (.*):", line)
        if header:
            body = elf.section_data(data, elf.section_named(header.group(1)))
            continue
        match = _LINE.match(line)
        if match:
            index, raw, want = int(match.group(1)), bytes.fromhex(match.group(2)), match.group(3)
            yield index * 8, raw, want, isa.decode(body[index * 8:index * 8 + 16], index * 8, elf.big_endian)


@pytest.mark.parametrize("name", NAMES)
def test_text_matches_llvm_objdump(name):
    count = 0
    for offset, raw, want, decoded in _golden_pairs(name):
        count += 1
        assert decoded.valid, (name, offset, want, decoded.reason)
        assert decoded.length == len(raw), (name, offset, want)
        got = text.text_of(decoded)
        wide = decoded.kind == "ldimm64"
        assert normalize(got, wide) == normalize(want, wide), (name, offset, want, got)
    assert count > 150


@pytest.mark.parametrize("name", NAMES)
def test_golden_objects_cover_the_isa_levels(name):
    kinds = {(d.kind, d.op) for _o, _r, _w, d in _golden_pairs(name)}
    assert {("call_helper", "call"), ("call_local", "call"), ("ldimm64", "imm64"), ("exit", "exit")} <= kinds
    if name.endswith(("v3", "v4")):
        assert {("atomic", "cmpxchg"), ("atomic", "xchg"), ("atomic", "add")} <= kinds
    if name.endswith("v4"):
        assert {("alu", "sdiv"), ("alu", "smod"), ("movsx", "movsx"), ("ldxsx", "load_sx"),
                ("end", "bswap")} <= kinds
    else:
        assert any(kind == "end" for kind, _op in kinds)
    assert big_endian(name) == name.startswith("eb")


def _text(data: bytes, addr: int = 0, big: bool = False) -> str:
    return text.text_of(isa.decode(data, addr, big))


@pytest.mark.parametrize("data, expected", [
    (insn(0x07, 1, imm=-4), "r1 += -4"),
    (insn(0x04, 1, imm=5), "w1 += 5"),
    (insn(0x0F, 1, 2), "r1 += r2"),
    (insn(0x3F, 1, 2, off=1), "r1 s/= r2"),
    (insn(0x9C, 1, 2, off=1), "w1 s%= w2"),
    (insn(0xC7, 1, imm=3), "r1 s>>= 3"),
    (insn(0x87, 4), "r4 = -r4"),
    (insn(0x84, 4), "w4 = -w4"),
    (insn(0xB7, 0, imm=-1), "r0 = -1"),
    (insn(0xBC, 1, 2), "w1 = w2"),
    (insn(0xBF, 1, 2, off=8), "r1 = (s8)r2"),
    (insn(0xBC, 1, 2, off=16), "w1 = (s16)w2"),
    (insn(0xBF, 1, 2, off=1, imm=0x10000), "r1 = addr_space_cast(r2, 1, 0)"),
    (insn(0xDC, 3, imm=16), "r3 = be16 r3"),
    (insn(0xD4, 3, imm=64), "r3 = le64 r3"),
    (insn(0xD7, 3, imm=32), "r3 = bswap32 r3"),
    (insn(0x61, 0, 1, 8), "r0 = *(u32 *)(r1 +8)"),
    (insn(0x91, 0, 1, -2), "r0 = *(s8 *)(r1 -2)"),
    (insn(0x7A, 10, 0, -8, -3), "*(u64 *)(r10 -8) = -3"),
    (insn(0x6B, 10, 3, -2), "*(u16 *)(r10 -2) = r3"),
    (insn(0xDB, 1, 2, 0, 0x00), "lock *(u64 *)(r1 +0) += r2"),
    (insn(0xC3, 1, 2, 4, 0x50), "lock *(u32 *)(r1 +4) &= r2"),
    (insn(0xDB, 1, 2, 0, 0x01), "r2 = atomic64_fetch_add((u64 *)(r1 +0), r2)"),
    (insn(0xC3, 1, 2, 0, 0xA1), "r2 = atomic_fetch_xor((u32 *)(r1 +0), r2)"),
    (insn(0xDB, 1, 2, 0, 0xE1), "r2 = atomic64_xchg((u64 *)(r1 +0), r2)"),
    (insn(0xDB, 1, 2, 0, 0xF1), "r0 = atomic64_cmpxchg((u64 *)(r1 +0), r0, r2)"),
    (insn(0xD3, 1, 2, 0, 0x100), "r1 = load_acquire((u8 *)(r2 +0))"),
    (insn(0xCB, 1, 2, -6, 0x110), "store_release((u16 *)(r1 -6), r2)"),
    (insn(0x20, imm=12), "r0 = *(u32 *)skb[12]"),
    (insn(0x48, 0, 3, imm=2), "r0 = *(u16 *)skb[r3 + 2]"),
    (insn(0x05, off=-3), "goto pc-3"),
    (insn(0x06, imm=70000), "gotol pc+70000"),
    (insn(0x0D, 4), "gotox r4"),
    (insn(0xE5, off=9), "may_goto pc+9"),
    (insn(0x15, 1, imm=0, off=4), "if r1 == 0x0 goto pc+4"),
    (insn(0xC6, 1, imm=-5, off=7), "if w1 s< 0xfffffffb goto pc+7"),
    (insn(0x4D, 1, 2, off=1), "if r1 & r2 goto pc+1"),
    (insn(0x85, imm=1), "call bpf_map_lookup_elem#1"),
    (insn(0x85, imm=5000), "call unknown#5000"),
    (insn(0x85, 0, 1, imm=-1), "call pc-1"),
    (insn(0x85, 0, 2, imm=1234), "call kfunc#1234"),
    (insn(0x95), "exit"),
    (insn(0xFF), "invalid (opcode 0xff)"),
    (ld_imm64(1, 0xDEADBEEF), "r1 = 0xdeadbeef"),
    (ld_imm64(1, 5, src=1), "r1 = map[fd:5]"),
    (ld_imm64(1, 5, src=2, next_imm=16), "r1 = map[fd:5][0]+16"),
    (ld_imm64(1, 77, src=3), "r1 = btf_id(77)"),
    (ld_imm64(1, 3, src=4), "r1 = func(pc+3)"),
    (ld_imm64(1, 0, src=5), "r1 = map[idx:0]"),
    (ld_imm64(1, 2, src=6, next_imm=8), "r1 = map[idx:2][0]+8"),
])
def test_verifier_style_text(data, expected):
    assert _text(data) == expected
    big = bytes(data)  # the same instruction encoded big endian decodes to the same text
    fields = isa.decode(big)
    if fields.valid and fields.kind != "ldimm64":
        assert _text(insn(fields.opcode, fields.dst, fields.src, fields.off, fields.imm, True), 0, True) == expected


def test_token_kinds_and_values():
    tokens = text.tokens(isa.decode(insn(0x15, 1, imm=0, off=4), 0x100))
    assert [t.kind for t in tokens] == ["mnemonic", "text", "reg", "text", "int", "text", "mnemonic", "text", "code"]
    assert tokens[-1].value == 0x100 + 5 * 8
    call = text.tokens(isa.decode(insn(0x85, imm=1)))
    assert call[-1].kind == "addr" and call[-1].value == isa.helper_address(1)
    unknown = text.tokens(isa.decode(insn(0x85, imm=-3)))
    assert unknown[-1].kind == "text"
    kfunc = text.tokens(isa.decode(insn(0x85, 0, 2, imm=9)))
    assert kfunc[-1].value == isa.kfunc_address(9)
    memory = text.tokens(isa.decode(insn(0x61, 0, 1, -8)))
    assert [t.kind for t in memory][-5:] == ["text", "reg", "text", "int", "end_mem"]
    assert memory[-2].value == (-8) & ((1 << 64) - 1)
    assert set(t.kind for t in tokens + call + memory) <= set(text.KINDS)
    for opcode in range(256):
        for token in text.tokens(isa.decode(insn(opcode, 1, 2, 3, -4) + insn(0))):
            assert token.kind in text.KINDS and 0 <= token.value < 1 << 64


def test_branch_targets():
    assert text.branch_targets(isa.decode(insn(0x05, off=1), 8)) == (24,)
    assert text.branch_targets(isa.decode(insn(0x95))) == ()
