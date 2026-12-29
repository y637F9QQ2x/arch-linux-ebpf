"""Instruction decoding: every opcode byte in both byte orders, field extraction and the reserved-field rules."""

from __future__ import annotations

import pytest

from arch_linux_ebpf.core import isa
from asm import insn, ld_imm64

ALU_CODES = (0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x90, 0xA0, 0xB0, 0xC0)
COND_CODES = (0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0xA0, 0xB0, 0xC0, 0xD0)


def _expected_valid() -> set:
    """The opcodes of the kernel instruction set, listed from the specification's tables."""
    valid = set()
    for cls in (0x04, 0x07):
        for code in ALU_CODES:
            valid |= {code | cls, code | 0x08 | cls}
        valid.add(0x80 | cls)  # neg, immediate form only
    valid |= {0xD4, 0xDC, 0xD7}  # le, be, bswap
    for cls in (0x05, 0x06):
        for code in COND_CODES:
            valid |= {code | cls, code | 0x08 | cls}
    valid |= {0x05, 0x85, 0x95, 0x06, 0x0D, 0xE5}  # ja, call, exit, gotol, gotox, may_goto
    valid |= {0x18, 0x20, 0x28, 0x30, 0x40, 0x48, 0x50}  # lddw, legacy abs/ind w/h/b
    valid |= {0x61, 0x69, 0x71, 0x79, 0x81, 0x89, 0x91}  # ldx, ldxs
    valid |= {0x62, 0x6A, 0x72, 0x7A, 0x63, 0x6B, 0x73, 0x7B}  # st, stx
    valid |= {0xC3, 0xDB}  # atomic w/dw (add with imm 0)
    return valid


def _canonical(opcode: int) -> dict:
    """Field values that make ``opcode`` valid if it is valid at all."""
    cls, code, x = opcode & 7, opcode & 0xF0, opcode & 0x08
    if cls in (4, 7):
        imm = 16 if code == 0xD0 else (0 if x or code == 0x80 else 5)
        return dict(dst=1, src=2 if x and code != 0xD0 else 0, off=0, imm=imm)
    if cls in (5, 6):
        if code == 0x00:
            return dict(dst=0, src=0, off=0 if cls == 6 or x else 2, imm=3 if cls == 6 else 0)
        if code == 0xE0:
            return dict(dst=0, src=0, off=3, imm=0)
        if code in (0x80, 0x90):
            return dict(dst=0, src=0, off=0, imm=1 if code == 0x80 else 0)
        return dict(dst=1, src=2 if x else 0, off=3, imm=0 if x else 7)
    if cls == 0:
        if opcode == 0x18:
            return dict(dst=1, src=0, off=0, imm=4)
        return dict(dst=0, src=2 if opcode & 0xE0 == 0x40 else 0, off=0, imm=4)
    if cls == 1:
        return dict(dst=1, src=2, off=8, imm=0)
    if cls == 2:
        return dict(dst=10, src=0, off=-8, imm=1)
    return dict(dst=10, src=1, off=-8, imm=0)


@pytest.mark.parametrize("big_endian", [False, True], ids=["le", "be"])
def test_every_opcode_byte(big_endian):
    expected = _expected_valid()
    seen = set()
    for opcode in range(256):
        fields = _canonical(opcode)
        data = insn(opcode, big_endian=big_endian, **fields) + insn(0, big_endian=big_endian)
        decoded = isa.decode(data, 0x100, big_endian)
        assert decoded.valid == (opcode in expected), (hex(opcode), decoded.reason)
        assert decoded.opcode == opcode and decoded.cls == opcode & 7
        if decoded.valid:
            seen.add(opcode)
            assert (decoded.dst, decoded.src, decoded.off, decoded.imm) == (
                fields["dst"], fields["src"], fields["off"], fields["imm"]), hex(opcode)
            assert decoded.length == (16 if opcode == 0x18 else 8)
        else:
            assert decoded.kind == "invalid" and decoded.reason
            assert decoded.length == 8
    assert seen == expected


def test_both_byte_orders_decode_the_same_fields():
    for opcode in range(256):
        fields = _canonical(opcode)
        little = isa.decode(insn(opcode, **fields) + insn(0), 0, False)
        big = isa.decode(insn(opcode, big_endian=True, **fields) + insn(0, big_endian=True), 0, True)
        assert little == big, hex(opcode)


def test_register_nibbles_follow_the_byte_order():
    assert isa.decode(bytes([0xBF, 0x21, 0, 0, 0, 0, 0, 0])).dst == 1  # little endian: dst in the low nibble
    big = isa.decode(bytes([0xBF, 0x21, 0, 0, 0, 0, 0, 0]), big_endian=True)
    assert (big.dst, big.src) == (2, 1)
    off_imm = isa.decode(bytes([0x7A, 0x0A, 0xF8, 0xFF, 0x2A, 0, 0, 0]))
    assert (off_imm.off, off_imm.imm, off_imm.dst) == (-8, 42, 10)
    off_imm_be = isa.decode(bytes([0x7A, 0xA0, 0xFF, 0xF8, 0, 0, 0, 0x2A]), big_endian=True)
    assert (off_imm_be.off, off_imm_be.imm, off_imm_be.dst) == (-8, 42, 10)


@pytest.mark.parametrize("opcode, op, width", [
    (0x07, "add", 64), (0x17, "sub", 64), (0x27, "mul", 64), (0x37, "div", 64), (0x47, "or", 64),
    (0x57, "and", 64), (0x67, "lsh", 64), (0x77, "rsh", 64), (0x97, "mod", 64), (0xA7, "xor", 64),
    (0xC7, "arsh", 64), (0x04, "add", 32), (0x3C, "div", 32), (0x9C, "mod", 32), (0xCC, "arsh", 32),
])
def test_alu_operations(opcode, op, width):
    fields = _canonical(opcode)
    decoded = isa.decode(insn(opcode, **fields))
    assert (decoded.kind, decoded.op, decoded.width) == ("alu", op, width)
    assert decoded.source == ("X" if opcode & 8 else "K")


def test_signed_division_and_modulo_use_offset_one():
    assert isa.decode(insn(0x3F, 1, 2, off=1)).op == "sdiv"
    assert isa.decode(insn(0x97, 1, 0, off=1, imm=7)).op == "smod"
    assert isa.decode(insn(0x3C, 1, 2, off=1)).width == 32
    assert not isa.decode(insn(0x3F, 1, 2, off=2)).valid


def test_moves_sign_extending_moves_and_address_space_casts():
    assert isa.decode(insn(0xBF, 1, 2)).kind == "mov"
    for off, size in ((8, 1), (16, 2), (32, 4)):
        decoded = isa.decode(insn(0xBF, 1, 2, off=off))
        assert (decoded.kind, decoded.size, decoded.width) == ("movsx", size, 64)
    assert isa.decode(insn(0xBC, 1, 2, off=16)).kind == "movsx"
    assert not isa.decode(insn(0xBC, 1, 2, off=32)).valid  # no 32-bit source for a 32-bit movsx
    assert not isa.decode(insn(0xBF, 1, 2, off=24)).valid
    cast = isa.decode(insn(0xBF, 1, 2, off=1, imm=0x10000))
    assert cast.kind == "addr_space_cast"
    assert not isa.decode(insn(0xBC, 1, 2, off=1)).valid
    assert not isa.decode(insn(0xBF, 1, 2, imm=3)).valid  # register move with an immediate
    assert not isa.decode(insn(0xB7, 1, 2, imm=3)).valid  # immediate move with a source register


def test_byte_swaps():
    for opcode, op in ((0xD4, "to_le"), (0xDC, "to_be"), (0xD7, "bswap")):
        for bits in (16, 32, 64):
            decoded = isa.decode(insn(opcode, 3, imm=bits))
            assert (decoded.kind, decoded.op, decoded.size) == ("end", op, bits // 8)
    assert not isa.decode(insn(0xD4, 3, imm=8)).valid
    assert not isa.decode(insn(0xDF, 3, imm=16)).valid
    assert not isa.decode(insn(0xD4, 3, 1, imm=16)).valid


def test_negation_rejects_reserved_fields():
    assert isa.decode(insn(0x87, 4)).kind == "neg"
    assert not isa.decode(insn(0x87, 4, imm=1)).valid
    assert not isa.decode(insn(0x8F, 4, 2)).valid


def test_alu_reserved_fields():
    assert not isa.decode(insn(0x07, 1, 2, imm=1)).valid  # K form with a source register
    assert not isa.decode(insn(0x0F, 1, 2, imm=1)).valid  # X form with an immediate
    assert not isa.decode(insn(0x07, 1, 0, off=4, imm=1)).valid
    assert not isa.decode(insn(0xE7, 1, 0, imm=1)).valid
    assert not isa.decode(insn(0xF4, 1, 0, imm=1)).valid


def test_jumps_and_targets():
    goto = isa.decode(insn(0x05, off=3), 0x40)
    assert (goto.kind, goto.op, goto.target) == ("ja", "goto", 0x40 + 4 * 8)
    back = isa.decode(insn(0x05, off=-1), 0x40)
    assert back.target == 0x40
    gotol = isa.decode(insn(0x06, imm=-5), 0x100)
    assert (gotol.op, gotol.target) == ("gotol", 0x100 - 4 * 8)
    cond = isa.decode(insn(0x2D, 1, 2, off=7), 0x10)
    assert (cond.kind, cond.op, cond.source, cond.target, cond.width) == ("jcond", "jgt", "X", 0x10 + 64, 64)
    cond32 = isa.decode(insn(0xC6, 1, 0, off=-2, imm=-5), 0x10)
    assert (cond32.op, cond32.width, cond32.imm, cond32.target) == ("jslt", 32, -5, 0x10 - 8)
    for code in (0xE5, 0xF5, 0x0D, 0x9D, 0x86, 0x96, 0x8D, 0xE6, 0x0E):
        assert not isa.decode(insn(code, 1, 0, off=1, imm=1)).valid, hex(code)
    gotox = isa.decode(insn(0x0D, 3))
    assert (gotox.kind, gotox.op, gotox.dst, gotox.target) == ("ja", "gotox", 3, None)
    may_goto = isa.decode(insn(0xE5, off=4), 0x10)
    assert (may_goto.kind, may_goto.op, may_goto.target) == ("jcond", "may_goto", 0x10 + 40)
    assert not isa.decode(insn(0xE5, 0, 1, off=4)).valid  # only BPF_MAY_GOTO (0) is defined
    assert not isa.decode(insn(0x05, 1, off=1)).valid  # goto with a register
    assert not isa.decode(insn(0x06, 0, off=1, imm=1)).valid  # gotol with an offset
    assert not isa.decode(insn(0x15, 1, 2, off=1, imm=0)).valid  # K form with a source register
    assert not isa.decode(insn(0x1D, 1, 2, off=1, imm=1)).valid  # X form with an immediate
    assert not isa.decode(insn(0x95, 0, 0, 0, 1)).valid
    assert isa.decode(insn(0x95)).is_branch and not isa.decode(insn(0x95)).is_call


def test_calls():
    helper = isa.decode(insn(0x85, imm=1))
    assert (helper.kind, helper.imm, helper.is_call) == ("call_helper", 1, True)
    local = isa.decode(insn(0x85, 0, 1, imm=4), 0x80)
    assert (local.kind, local.target) == ("call_local", 0x80 + 5 * 8)
    kfunc = isa.decode(insn(0x85, 0, 2, off=3, imm=12345))
    assert (kfunc.kind, kfunc.off, kfunc.imm) == ("call_kfunc", 3, 12345)  # off: module BTF index
    assert not isa.decode(insn(0x85, 0, 3, imm=1)).valid
    assert not isa.decode(insn(0x85, 1, 0, imm=1)).valid
    assert not isa.decode(insn(0x85, 0, 0, off=1, imm=1)).valid
    assert not isa.decode(insn(0x85, 0, 1, off=1, imm=1)).valid


@pytest.mark.parametrize("big_endian", [False, True], ids=["le", "be"])
def test_ld_imm64_forms(big_endian):
    plain = isa.decode(ld_imm64(3, 0x1122334455667788, big_endian=big_endian), 0, big_endian)
    assert (plain.kind, plain.op, plain.imm64, plain.length) == ("ldimm64", "imm64", 0x1122334455667788, 16)
    for src, form in ((1, "map_fd"), (2, "map_value"), (3, "btf_id"), (5, "map_idx"), (6, "map_idx_value")):
        decoded = isa.decode(ld_imm64(1, 7, src, big_endian, next_imm=24), 0, big_endian)
        assert (decoded.op, decoded.imm, decoded.next_imm) == (form, 7, 24)
    func = isa.decode(ld_imm64(2, 9, 4, big_endian), 0x20, big_endian)
    assert (func.op, func.target) == ("func", 0x20 + 10 * 8)
    assert not isa.decode(ld_imm64(1, 1, 7, big_endian), 0, big_endian).valid
    bad_second = insn(0x18, 1, 0, 0, 1, big_endian) + insn(0x18, 0, 0, 0, 0, big_endian)
    assert isa.decode(bad_second, 0, big_endian).reason == "LD_IMM64 second slot is not empty"
    assert not isa.decode(insn(0x18, 1, 0, 2, 1, big_endian) + insn(0, big_endian=big_endian), 0, big_endian).valid
    truncated = isa.decode(insn(0x18, 1, 0, 0, 1, big_endian), 0, big_endian)
    assert (truncated.valid, truncated.length) == (False, 0)


def test_legacy_packet_loads():
    abs_load = isa.decode(insn(0x30, imm=12))
    assert (abs_load.kind, abs_load.op, abs_load.size) == ("ld_legacy", "abs", 1)
    ind_load = isa.decode(insn(0x40, 0, 3, imm=2))
    assert (ind_load.op, ind_load.src, ind_load.size) == ("ind", 3, 4)
    assert not isa.decode(insn(0x30, 0, 3, imm=12)).valid
    assert not isa.decode(insn(0x38, imm=12)).valid  # no 64-bit legacy load
    assert not isa.decode(insn(0x60, imm=12)).valid


def test_memory_forms():
    for opcode, size in ((0x61, 4), (0x69, 2), (0x71, 1), (0x79, 8)):
        assert (isa.decode(insn(opcode, 1, 2, -4)).kind, isa.decode(insn(opcode, 1, 2, -4)).size) == ("ldx", size)
    for opcode, size in ((0x81, 4), (0x89, 2), (0x91, 1)):
        assert (isa.decode(insn(opcode, 1, 2)).kind, isa.decode(insn(opcode, 1, 2)).size) == ("ldxsx", size)
    assert not isa.decode(insn(0x99, 1, 2)).valid  # no 64-bit sign-extending load
    assert not isa.decode(insn(0x61, 1, 2, imm=1)).valid
    assert isa.decode(insn(0x7A, 10, 0, -8, 5)).kind == "st"
    assert not isa.decode(insn(0x7A, 10, 1, -8, 5)).valid
    assert not isa.decode(insn(0x5A, 10, 0, -8, 5)).valid
    assert isa.decode(insn(0x7B, 10, 1, -8)).kind == "stx"
    assert not isa.decode(insn(0x7B, 10, 1, -8, 1)).valid
    assert not isa.decode(insn(0x5B, 10, 1, -8)).valid


def test_atomics():
    table = {0x00: ("add", False), 0x01: ("add", True), 0x40: ("or", False), 0x41: ("or", True),
             0x50: ("and", False), 0x51: ("and", True), 0xA0: ("xor", False), 0xA1: ("xor", True),
             0xE1: ("xchg", True), 0xF1: ("cmpxchg", True)}
    for opcode, size in ((0xDB, 8), (0xC3, 4)):
        for imm, (name, fetch) in table.items():
            decoded = isa.decode(insn(opcode, 1, 2, 0, imm))
            assert (decoded.kind, decoded.op, decoded.fetch, decoded.size) == ("atomic", name, fetch, size)
        assert not isa.decode(insn(opcode, 1, 2, 0, 0x02)).valid
    for opcode, size in ((0xD3, 1), (0xCB, 2), (0xC3, 4), (0xDB, 8)):
        assert isa.decode(insn(opcode, 1, 2, 0, 0x100)).op == "load_acq"
        assert isa.decode(insn(opcode, 1, 2, 0, 0x110)).size == size
        assert isa.decode(insn(opcode, 1, 2, 0, 0x01)).valid == (size in (4, 8))
    assert not isa.decode(insn(0xE3, 1, 2)).valid


def test_bad_input_never_raises():
    assert isa.decode(b"").length == 0
    assert isa.decode(b"\x07\x01").reason == "truncated instruction"
    assert not isa.decode(bytes([0x07, 0x0B, 0, 0, 1, 0, 0, 0])).valid  # r11
    assert not isa.decode(bytes([0xBF, 0xC1, 0, 0, 0, 0, 0, 0])).valid  # r12 source
    assert isa.decode(memoryview(insn(0x95))).kind == "exit"
    assert isa.decode(bytearray(insn(0x95))).kind == "exit"
    with pytest.raises(TypeError):
        isa.decode("not bytes")
    with pytest.raises(TypeError):
        isa.decode(insn(0x95), addr=True)


def test_stub_addresses():
    assert isa.helper_address(1) == isa.HELPER_BASE + 8
    assert isa.helper_address(-1) is None and isa.helper_address(isa.HELPER_SLOTS) is None
    assert isa.helper_id_at(isa.HELPER_BASE + 16) == 2 and isa.helper_id_at(isa.HELPER_BASE + 3) is None
    assert isa.helper_id_at(0) is None
    assert isa.kfunc_address(-1) == isa.KFUNC_BASE + 0xFFFF_FFFF * 8
    assert isa.kfunc_id_at(isa.kfunc_address(77)) == 77 and isa.kfunc_id_at(isa.KFUNC_BASE + 1) is None
    assert isa.kfunc_id_at(0) is None
    assert isa.UNRESOLVED_CALL < isa.HELPER_BASE
