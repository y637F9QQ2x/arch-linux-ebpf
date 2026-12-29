"""Lifting rules: the plans executed by a small interpreter agree with an independent model of the kernel ISA."""

from __future__ import annotations

import random

import pytest

from arch_linux_ebpf.core import isa, lift_plan
from asm import insn, ld_imm64
from plan_eval import Machine, Unimplemented, run_plan

M32 = 0xFFFF_FFFF
M64 = 0xFFFF_FFFF_FFFF_FFFF
INTERESTING = (0, 1, 2, 3, 7, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFF_FFFF, 0x8000_0000, M32,
               0x1_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 0x8000_0000_0000_0000, M64, M64 - 1, 0x1234_5678_9ABC_DEF0)


def s64(value: int) -> int:
    value &= M64
    return value - (1 << 64) if value >> 63 else value


def s32(value: int) -> int:
    value &= M32
    return value - (1 << 32) if value >> 31 else value


def trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def trunc_mod(a: int, b: int) -> int:
    r = abs(a) % abs(b)
    return r if a >= 0 else -r


def reference_alu(op: str, wide: bool, dst: int, src: int) -> int:
    """The kernel's ALU semantics (Documentation/bpf/standardization/instruction-set.rst)."""
    mask = M64 if wide else M32
    bits = 64 if wide else 32
    signed = s64 if wide else s32
    a, b = dst & mask, src & mask
    if op == "add":
        r = a + b
    elif op == "sub":
        r = a - b
    elif op == "mul":
        r = a * b
    elif op == "div":
        r = 0 if b == 0 else a // b
    elif op == "sdiv":
        r = 0 if b == 0 else trunc_div(signed(a), signed(b))
    elif op == "mod":
        r = a if b == 0 else a % b
    elif op == "smod":
        r = a if b == 0 else trunc_mod(signed(a), signed(b))
    elif op == "or":
        r = a | b
    elif op == "and":
        r = a & b
    elif op == "xor":
        r = a ^ b
    elif op == "lsh":
        r = a << (b & (bits - 1))
    elif op == "rsh":
        r = a >> (b & (bits - 1))
    elif op == "arsh":
        r = signed(a) >> (b & (bits - 1))
    else:
        raise AssertionError(op)
    return r & mask  # a 32-bit result is zero-extended into the 64-bit register


ALU_OPCODES = {"add": 0x00, "sub": 0x10, "mul": 0x20, "div": 0x30, "sdiv": 0x30, "or": 0x40, "and": 0x50,
               "lsh": 0x60, "rsh": 0x70, "mod": 0x90, "smod": 0x90, "xor": 0xA0, "arsh": 0xC0}


def _run(data: bytes, regs=None, big_endian: bool = False, addr: int = 0x1000, memory=None) -> Machine:
    machine = Machine(big_endian=big_endian)
    for name, value in (regs or {}).items():
        machine.regs[name] = value & M64
    if memory:
        machine.memory.update(memory)
    decoded = isa.decode(data, addr, big_endian)
    machine.exit = run_plan(machine, lift_plan.plan(decoded, big_endian))
    return machine


@pytest.mark.parametrize("op", sorted(ALU_OPCODES))
@pytest.mark.parametrize("wide", [True, False], ids=["alu64", "alu32"])
def test_alu_register_forms_match_the_reference(op, wide):
    rng = random.Random(f"{op}{wide}")
    opcode = ALU_OPCODES[op] | 0x08 | (0x07 if wide else 0x04)
    off = 1 if op in ("sdiv", "smod") else 0
    values = list(INTERESTING) + [rng.getrandbits(64) for _ in range(30)]
    for dst in values:
        for src in values[::3]:
            machine = _run(insn(opcode, 1, 2, off), {"r1": dst, "r2": src})
            assert machine.regs["r1"] == reference_alu(op, wide, dst, src), (op, wide, hex(dst), hex(src))
            assert machine.regs["r2"] == src & M64


@pytest.mark.parametrize("op", sorted(ALU_OPCODES))
@pytest.mark.parametrize("wide", [True, False], ids=["alu64", "alu32"])
def test_alu_immediate_forms_match_the_reference(op, wide):
    opcode = ALU_OPCODES[op] | (0x07 if wide else 0x04)
    off = 1 if op in ("sdiv", "smod") else 0
    for imm in (0, 1, -1, 3, -7, 31, 63, 64, 0x7FFF_FFFF, -0x8000_0000):
        for dst in INTERESTING:
            machine = _run(insn(opcode, 1, 0, off, imm), {"r1": dst})
            src = imm & M64  # the immediate is sign-extended to 64 bits
            assert machine.regs["r1"] == reference_alu(op, wide, dst, src), (op, wide, hex(dst), imm)


def test_division_edge_cases_follow_the_kernel():
    most_negative = 0x8000_0000_0000_0000
    assert _run(insn(0x3F, 1, 2, 1), {"r1": most_negative, "r2": M64}).regs["r1"] == most_negative
    assert _run(insn(0x9F, 1, 2, 1), {"r1": most_negative, "r2": M64}).regs["r1"] == 0
    assert _run(insn(0x3C, 1, 2, 1), {"r1": 0x8000_0000, "r2": M32}).regs["r1"] == 0x8000_0000
    assert _run(insn(0x9C, 1, 2, 1), {"r1": 0xFFFF_FFFF_8000_0000, "r2": 0}).regs["r1"] == 0x8000_0000
    assert _run(insn(0x9F, 1, 2, 0), {"r1": 0xDEAD_BEEF_0000_0001, "r2": 0}).regs["r1"] == 0xDEAD_BEEF_0000_0001
    assert _run(insn(0x3F, 1, 2, 0), {"r1": 5, "r2": 0}).regs["r1"] == 0
    assert lift_plan.plan(isa.decode(insn(0x97, 1, 0, 0, 0))) == (("nop",),)  # 64-bit modulo by constant 0
    assert _run(insn(0x37, 1, 0, 1, -1), {"r1": most_negative}).regs["r1"] == most_negative


def test_shift_amounts_are_masked():
    assert _run(insn(0x6F, 1, 2), {"r1": 1, "r2": 65}).regs["r1"] == 2
    assert _run(insn(0x6C, 1, 2), {"r1": 1, "r2": 33}).regs["r1"] == 2
    assert _run(insn(0x67, 1, 0, 0, 64), {"r1": 1}).regs["r1"] == 1


def test_moves_negation_and_sign_extension():
    assert _run(insn(0xB7, 1, imm=-1)).regs["r1"] == M64
    assert _run(insn(0xB4, 1, imm=-1)).regs["r1"] == M32
    assert _run(insn(0xBC, 1, 2), {"r2": 0x1_2345_6789}).regs["r1"] == 0x2345_6789
    assert _run(insn(0x87, 1), {"r1": 5}).regs["r1"] == M64 - 4
    assert _run(insn(0x84, 1), {"r1": 0xFFFF_FFFF_0000_0005}).regs["r1"] == 0xFFFF_FFFB
    assert _run(insn(0xBF, 1, 2, 8), {"r2": 0x80}).regs["r1"] == 0xFFFF_FFFF_FFFF_FF80
    assert _run(insn(0xBF, 1, 2, 16), {"r2": 0x1_7FFF}).regs["r1"] == 0x7FFF
    assert _run(insn(0xBF, 1, 2, 32), {"r2": 0x8000_0000}).regs["r1"] == 0xFFFF_FFFF_8000_0000
    assert _run(insn(0xBC, 1, 2, 8), {"r2": 0xFF}).regs["r1"] == M32
    assert _run(insn(0xBC, 1, 2, 16), {"r2": 0x8001}).regs["r1"] == 0xFFFF_8001


@pytest.mark.parametrize("big_endian", [False, True], ids=["le", "be"])
def test_byte_order_conversions(big_endian):
    value = 0x1122_3344_5566_7788
    swap = {16: 0x8877, 32: 0x8877_6655, 64: 0x8877_6655_4433_2211}
    keep = {16: 0x7788, 32: 0x5566_7788, 64: value}
    for bits in (16, 32, 64):
        to_le = _run(insn(0xD4, 1, imm=bits, big_endian=big_endian), {"r1": value}, big_endian).regs["r1"]
        to_be = _run(insn(0xDC, 1, imm=bits, big_endian=big_endian), {"r1": value}, big_endian).regs["r1"]
        swapped = _run(insn(0xD7, 1, imm=bits, big_endian=big_endian), {"r1": value}, big_endian).regs["r1"]
        assert swapped == swap[bits]
        assert to_le == (swap[bits] if big_endian else keep[bits])
        assert to_be == (keep[bits] if big_endian else swap[bits])


@pytest.mark.parametrize("big_endian", [False, True], ids=["le", "be"])
def test_loads_and_stores(big_endian):
    order = "big" if big_endian else "little"
    memory = {0x2000 + i: b for i, b in enumerate((0x8899_AABB_CCDD_EEFF).to_bytes(8, order))}
    for opcode, size in ((0x79, 8), (0x61, 4), (0x69, 2), (0x71, 1)):
        machine = _run(insn(opcode, 0, 1, 8, big_endian=big_endian), {"r1": 0x1FF8}, big_endian, memory=memory)
        assert machine.regs["r0"] == machine.read(0x2000, size)
    sx = _run(insn(0x91, 0, 1, -8, big_endian=big_endian), {"r1": 0x2008}, big_endian,
              memory={0x2000: 0x80}).regs["r0"]
    assert sx == 0xFFFF_FFFF_FFFF_FF80
    sx32 = _run(insn(0x81, 0, 1, 0, big_endian=big_endian), {"r1": 0x2000}, big_endian,
                memory={0x2000 + (0 if big_endian else 3): 0x80}).regs["r0"]
    assert sx32 == 0xFFFF_FFFF_8000_0000
    stored = _run(insn(0x7A, 10, 0, -8, -2, big_endian=big_endian), {"r10": 0x3008}, big_endian)
    assert stored.read(0x3000, 8) == M64 - 1
    half = _run(insn(0x6B, 10, 3, -2, big_endian=big_endian), {"r10": 0x3008, "r3": 0x12345}, big_endian)
    assert half.read(0x3006, 2) == 0x2345 and half.read(0x3008, 1) == 0
    word = _run(insn(0x63, 10, 3, -4, big_endian=big_endian), {"r10": 0x3008, "r3": 0x1_2345_6789}, big_endian)
    assert word.read(0x3004, 4) == 0x2345_6789


@pytest.mark.parametrize("size_opcode, mask", [(0xDB, M64), (0xC3, M32)])
def test_atomics(size_opcode, mask):
    size = 8 if mask == M64 else 4
    start = 0x0F0F_0F0F_F0F0_F0F0 & mask

    def run(imm, regs):
        machine = Machine()
        machine.write(0x4000, size, start)
        for name, value in regs.items():
            machine.regs[name] = value
        run_plan(machine, lift_plan.plan(isa.decode(insn(size_opcode, 1, 2, 8, imm))))
        return machine

    for imm, combine in ((0x00, lambda a, b: a + b), (0x40, lambda a, b: a | b), (0x50, lambda a, b: a & b),
                         (0xA0, lambda a, b: a ^ b)):
        plain = run(imm, {"r1": 0x3FF8, "r2": 0x1111_2222_3333_4444})
        assert plain.read(0x4000, size) == combine(start, 0x1111_2222_3333_4444 & mask) & mask
        assert plain.regs["r2"] == 0x1111_2222_3333_4444  # no fetch: the source is unchanged
        fetched = run(imm | 1, {"r1": 0x3FF8, "r2": 0x1111_2222_3333_4444})
        assert fetched.read(0x4000, size) == plain.read(0x4000, size)
        assert fetched.regs["r2"] == start  # the old value, zero-extended
    swapped = run(0xE1, {"r1": 0x3FF8, "r2": 0xAB})
    assert (swapped.read(0x4000, size), swapped.regs["r2"]) == (0xAB, start)
    hit = run(0xF1, {"r1": 0x3FF8, "r2": 0x55, "r0": start})
    assert (hit.read(0x4000, size), hit.regs["r0"]) == (0x55, start)
    miss = run(0xF1, {"r1": 0x3FF8, "r2": 0x55, "r0": 1 | (0xFFFF_FFFF_0000_0000 if size == 4 else 0)})
    assert (miss.read(0x4000, size), miss.regs["r0"]) == (start, start)


def test_load_acquire_and_store_release():
    machine = Machine()
    machine.write(0x10, 2, 0xBEEF)
    machine.regs["r2"] = 0x10
    run_plan(machine, lift_plan.plan(isa.decode(insn(0xCB, 1, 2, 0, 0x100))))  # r1 = load_acquire(r2 + 0)
    assert machine.regs["r1"] == 0xBEEF
    machine.regs["r1"] = 0x10
    machine.regs["r2"] = 0x1_0000_00AA
    run_plan(machine, lift_plan.plan(isa.decode(insn(0xD3, 1, 2, 4, 0x110))))  # store_release(r1 + 4, r2)
    assert machine.read(0x14, 1) == 0xAA
    machine.regs["r3"] = 0x10
    run_plan(machine, lift_plan.plan(isa.decode(insn(0xDB, 4, 3, 0, 0x100))))
    assert machine.regs["r4"] == machine.read(0x10, 8)


REFERENCE_JUMPS = {
    "jeq": lambda a, b, s: a == b, "jne": lambda a, b, s: a != b, "jgt": lambda a, b, s: a > b,
    "jge": lambda a, b, s: a >= b, "jlt": lambda a, b, s: a < b, "jle": lambda a, b, s: a <= b,
    "jset": lambda a, b, s: (a & b) != 0, "jsgt": lambda a, b, s: s(a) > s(b), "jsge": lambda a, b, s: s(a) >= s(b),
    "jslt": lambda a, b, s: s(a) < s(b), "jsle": lambda a, b, s: s(a) <= s(b),
}
JUMP_CODES = {"jeq": 0x10, "jgt": 0x20, "jge": 0x30, "jset": 0x40, "jne": 0x50, "jsgt": 0x60, "jsge": 0x70,
              "jlt": 0xA0, "jle": 0xB0, "jslt": 0xC0, "jsle": 0xD0}


@pytest.mark.parametrize("op", sorted(JUMP_CODES))
def test_conditional_jumps_match_the_reference(op):
    for wide in (True, False):
        mask = M64 if wide else M32
        signed = s64 if wide else s32
        for a in INTERESTING:
            for b in INTERESTING[::2]:
                opcode = JUMP_CODES[op] | 0x08 | (0x05 if wide else 0x06)
                machine = _run(insn(opcode, 1, 2, 5), {"r1": a, "r2": b}, addr=0x100)
                taken = REFERENCE_JUMPS[op](a & mask, b & mask, signed)
                assert machine.exit == ("jump", 0x100 + 6 * 8 if taken else 0x108), (op, wide, hex(a), hex(b))
        for imm in (-1, 0, 5, -0x8000_0000):
            opcode = JUMP_CODES[op] | (0x05 if wide else 0x06)
            machine = _run(insn(opcode, 1, 0, 2, imm), {"r1": 5}, addr=0)
            taken = REFERENCE_JUMPS[op](5, imm & mask, signed)
            assert machine.exit == ("jump", 24 if taken else 8)


def test_control_flow_and_calls():
    assert _run(insn(0x05, off=2), addr=0x10).exit == ("jump", 0x10 + 24)
    assert _run(insn(0x06, imm=-2), addr=0x10).exit == ("jump", 0x08)
    assert _run(insn(0x95)).exit == ("ret",)
    assert _run(insn(0x0D, 3), {"r3": 0x4321}).exit == ("jump", 0x4321)
    with pytest.raises(Unimplemented):
        _run(insn(0xE5, off=2))
    assert lift_plan.plan(isa.decode(insn(0xE5, off=2), 0x40)) == (("branch", ("unimpl", 1), 0x58, 0x48),)
    helper = _run(insn(0x85, imm=1))
    assert helper.calls == [isa.helper_address(1)] and helper.exit == ("next",)
    assert _run(insn(0x85, imm=-1)).calls == [isa.UNRESOLVED_CALL]
    assert _run(insn(0x85, 0, 1, imm=3), addr=0x40).calls == [0x40 + 32]
    assert _run(insn(0x85, 0, 1, imm=-1), addr=0x40).calls == [isa.UNRESOLVED_CALL]
    assert _run(insn(0x85, 0, 2, imm=99)).calls == [isa.kfunc_address(99)]


def test_ld_imm64_and_unliftable_forms():
    assert _run(ld_imm64(4, 0xFEED_FACE_CAFE_BEEF)).regs["r4"] == 0xFEED_FACE_CAFE_BEEF
    assert _run(ld_imm64(4, 2, src=4), addr=0x100).regs["r4"] == 0x100 + 24
    for src in (1, 2, 3, 5, 6):
        with pytest.raises(Unimplemented):
            _run(ld_imm64(4, 2, src=src))
    for data in (insn(0x20, imm=4), insn(0xBF, 1, 2, 1, 0x10000)):
        with pytest.raises(Unimplemented):
            _run(data)
    with pytest.raises(Unimplemented):
        _run(insn(0xFF))
    assert lift_plan.plan(isa.decode(insn(0xD4, 1, imm=64))) == (("nop",),)
    assert lift_plan.plan(isa.decode(insn(0xDC, 1, imm=64)), big_endian=True) == (("nop",),)


def test_plan_vocabulary_is_closed():
    """Every node of every plan uses the documented vocabulary (the adapter maps exactly these)."""
    statements = {"set_reg", "set_temp", "store", "jump_to", "jump", "branch", "call", "ret", "nop", "undefined",
                  "if_local", "label", "goto_local"}
    expressions = set(lift_plan.BINARY_OPS) | set(lift_plan.COMPARE_OPS) | set(lift_plan.UNARY_OPS) | {
        "reg", "temp", "const", "constptr", "load", "unimpl"}

    def walk(node):
        assert node[0] in expressions, node
        for part in node[2:]:
            if isinstance(part, tuple):
                walk(part)

    for big in (False, True):
        for opcode in range(256):
            for fields in ((1, 2, 0, 16), (1, 0, 1, -1), (1, 2, 8, 0), (10, 1, -8, 0xF1), (0, 1, 3, 0x100)):
                data = insn(opcode, *fields, big_endian=big) + insn(0, big_endian=big)
                for statement in lift_plan.plan(isa.decode(data, 0x80, big), big):
                    assert statement[0] in statements
                    for part in statement[1:]:
                        if isinstance(part, tuple):
                            walk(part)


def test_plan_rejects_non_instructions():
    with pytest.raises(TypeError):
        lift_plan.plan("insn")
    assert lift_plan.reg_name(3, 4) == "w3" and lift_plan.reg_name(3, 8) == "r3"


def test_a_relocated_local_call_lifts_to_the_given_target():
    local = isa.decode(insn(0x85, 0, 1, imm=3), 0x40)
    assert lift_plan.plan(local, call_target=0x9000) == (("call", ("constptr", 8, 0x9000)),)
    global_call = isa.decode(insn(0x85, 0, 1, imm=-1), 0x40)  # "call -1" against a global function symbol
    assert lift_plan.plan(global_call, call_target=0x9010) == (("call", ("constptr", 8, 0x9010)),)
    assert lift_plan.plan(local) == (("call", ("constptr", 8, 0x40 + 32)),)
    helper = isa.decode(insn(0x85, imm=1), 0)  # only local calls take the override
    assert lift_plan.plan(helper, call_target=0x9000) == (("call", ("constptr", 8, isa.helper_address(1))),)
    for bad in (-1, 1 << 64, True, "0x10"):
        with pytest.raises(ValueError):
            lift_plan.plan(local, call_target=bad)


def test_a_pc_relative_call_to_address_zero_keeps_its_target():
    """A raw dump opened at base 0 that calls the code at offset 0: the target 0 is a real address."""
    call = isa.decode(insn(0x85, 0, 1, imm=-2), 8, False)
    assert call.kind == "call_local" and call.target == 0
    assert lift_plan.plan(call) == (("call", ("constptr", 8, 0)),)


def test_relocated_ld_imm64_lifts_to_its_relocated_value():
    load = isa.decode(ld_imm64(1, 8), 0x40)
    assert lift_plan.plan(load) == (("set_reg", 8, "r1", ("const", 8, 8)),)
    assert lift_plan.plan(load, load_value=0x2000) == (("set_reg", 8, "r1", ("constptr", 8, 0x2000)),)
    assert lift_plan.plan(load, load_unknown=True) == (("set_reg", 8, "r1", ("unimpl", 8)),)
    pseudo = isa.decode(ld_imm64(1, 8, src=1), 0x40)  # a map fd: no static value, whatever the relocation says
    assert lift_plan.plan(pseudo, load_value=0x2000) == (("set_reg", 8, "r1", ("unimpl", 8)),)
    for bad in (-1, 1 << 64, True, "x"):
        with pytest.raises(ValueError, match="load_value"):
            lift_plan.plan(load, load_value=bad)
