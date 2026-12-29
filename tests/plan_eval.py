"""Interpreters for the tests: run a lift plan (core vocabulary) or the fake LLIL the adapter built.

Both work on a :class:`Machine` (registers ``r0``..``r10``, LLIL temporaries
and a sparse byte memory in the object's byte order) and return how the
instruction left: ``("next",)``, ``("jump", target)`` or ``("ret",)``; calls
are recorded in ``machine.calls``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


class Unimplemented(Exception):
    pass


def mask(size: int) -> int:
    return (1 << (8 * size)) - 1


def signed(value: int, size: int) -> int:
    value &= mask(size)
    return value - (1 << (8 * size)) if value >> (8 * size - 1) else value


@dataclass
class Machine:
    big_endian: bool = False
    regs: Dict[str, int] = field(default_factory=lambda: {f"r{n}": 0 for n in range(11)})
    temps: Dict[int, int] = field(default_factory=dict)
    memory: Dict[int, int] = field(default_factory=dict)
    calls: List[int] = field(default_factory=list)

    def read(self, address: int, size: int) -> int:
        raw = bytes(self.memory.get(address + i, 0) for i in range(size))
        return int.from_bytes(raw, "big" if self.big_endian else "little")

    def write(self, address: int, size: int, value: int) -> None:
        raw = (value & mask(size)).to_bytes(size, "big" if self.big_endian else "little")
        for index, byte in enumerate(raw):
            self.memory[address + index] = byte

    def get(self, name, size: int) -> int:
        if isinstance(name, int):
            return self.temps.get(name & 0x7FFF_FFFF, 0) & mask(size)
        return self.regs["r" + name[1:]] & mask(size)

    def set(self, name, size: int, value: int) -> None:
        if isinstance(name, int):
            self.temps[name & 0x7FFF_FFFF] = value & mask(size)
            return
        # wN zero-extends into rN; rN is written whole
        self.regs["r" + name[1:]] = value & mask(size)


def _binary(op: str, size: int, a: int, b: int) -> int:
    m = mask(size)
    bits = 8 * size
    if op in ("add",):
        return (a + b) & m
    if op == "sub":
        return (a - b) & m
    if op in ("mul", "mult"):
        return (a * b) & m
    if op in ("divu", "div_unsigned"):
        return (a // b) & m
    if op in ("modu", "mod_unsigned"):
        return (a % b) & m
    if op in ("divs", "div_signed"):
        x, y = signed(a, size), signed(b, size)
        q = abs(x) // abs(y)
        return (q if (x < 0) == (y < 0) else -q) & m
    if op in ("mods", "mod_signed"):
        x, y = signed(a, size), signed(b, size)
        r = abs(x) % abs(y)
        return (r if x >= 0 else -r) & m
    if op in ("and", "and_expr"):
        return a & b
    if op in ("or", "or_expr"):
        return a | b
    if op in ("xor", "xor_expr"):
        return a ^ b
    if op in ("lsl", "shift_left"):
        assert b < bits, "unmasked shift"
        return (a << b) & m
    if op in ("lsr", "logical_shift_right"):
        assert b < bits, "unmasked shift"
        return a >> b
    if op in ("asr", "arith_shift_right"):
        assert b < bits, "unmasked shift"
        return (signed(a, size) >> b) & m
    raise AssertionError(op)


_COMPARE = {
    "eq": lambda a, b, s: a == b, "ne": lambda a, b, s: a != b, "ugt": lambda a, b, s: a > b,
    "uge": lambda a, b, s: a >= b, "ult": lambda a, b, s: a < b, "ule": lambda a, b, s: a <= b,
    "sgt": lambda a, b, s: signed(a, s) > signed(b, s), "sge": lambda a, b, s: signed(a, s) >= signed(b, s),
    "slt": lambda a, b, s: signed(a, s) < signed(b, s), "sle": lambda a, b, s: signed(a, s) <= signed(b, s),
}
_LLIL_COMPARE = {
    "compare_equal": "eq", "compare_not_equal": "ne", "compare_unsigned_greater_than": "ugt",
    "compare_unsigned_greater_equal": "uge", "compare_unsigned_less_than": "ult",
    "compare_unsigned_less_equal": "ule", "compare_signed_greater_than": "sgt",
    "compare_signed_greater_equal": "sge", "compare_signed_less_than": "slt", "compare_signed_less_equal": "sle",
}
_UNARY = {"neg_expr": "neg", "zero_extend": "zx", "sign_extend": "sx", "low_part": "low"}


def evaluate(machine: Machine, node: tuple) -> int:
    """Evaluate a plan expression or a fake LLIL expression (both vocabularies are accepted)."""
    op = node[0]
    if op in ("reg", "temp"):
        name = node[2] if op == "reg" else (0x8000_0000 | node[2])
        return machine.get(name, node[1])
    if op in ("const", "constptr", "const_pointer"):
        return node[2] & mask(node[1])
    if op == "load":
        return machine.read(evaluate(machine, node[2]), node[1])
    if op in ("unimpl", "unimplemented"):
        raise Unimplemented()
    op = _UNARY.get(op, op)
    if op in ("neg", "zx", "sx", "low"):
        inner = node[2]
        value = evaluate(machine, inner)
        size = node[1]
        if op == "neg":
            return (-value) & mask(size)
        if op == "zx":
            return value & mask(size)
        if op == "sx":
            return signed(value, inner[1]) & mask(size)
        return value & mask(size)
    op = _LLIL_COMPARE.get(op, op)
    if op in _COMPARE:
        size = node[1]
        return int(_COMPARE[op](evaluate(machine, node[2]) & mask(size), evaluate(machine, node[3]) & mask(size),
                                size))
    return _binary(op, node[1], evaluate(machine, node[2]), evaluate(machine, node[3]))


def run_plan(machine: Machine, statements, limit: int = 1000) -> tuple:
    labels = {s[1]: i for i, s in enumerate(statements) if s[0] == "label"}
    pc = 0
    steps = 0
    while pc < len(statements):
        steps += 1
        assert steps < limit, "the plan loops"
        s = statements[pc]
        op = s[0]
        pc += 1
        if op == "set_reg":
            machine.set(s[2], s[1], evaluate(machine, s[3]))
        elif op == "set_temp":
            machine.set(0x8000_0000 | s[2], s[1], evaluate(machine, s[3]))
        elif op == "store":
            machine.write(evaluate(machine, s[2]), s[1], evaluate(machine, s[3]))
        elif op == "jump_to":
            return ("jump", s[1])
        elif op == "jump":
            return ("jump", evaluate(machine, s[1]))
        elif op == "branch":
            return ("jump", s[2] if evaluate(machine, s[1]) else s[3])
        elif op == "call":
            machine.calls.append(evaluate(machine, s[1]))
        elif op == "ret":
            return ("ret",)
        elif op == "if_local":
            pc = labels[s[2] if evaluate(machine, s[1]) else s[3]]
        elif op == "goto_local":
            pc = labels[s[1]]
        elif op in ("label", "nop"):
            pass
        elif op == "undefined":
            raise Unimplemented("undefined")
        else:
            raise AssertionError(op)
    return ("next",)


def run_llil(machine: Machine, instructions, limit: int = 1000) -> tuple:
    """Run the fake LLIL of one instruction; a jump to a constant ends the run."""
    labels = {s[1].id: i for i, s in enumerate(instructions) if s[0] == "label"}
    pc = 0
    steps = 0
    while pc < len(instructions):
        steps += 1
        assert steps < limit, "the IL loops"
        s = instructions[pc]
        op = s[0]
        pc += 1
        if op == "set_reg":
            machine.set(s[2], s[1], evaluate(machine, s[3]))
        elif op == "store":
            machine.write(evaluate(machine, s[2]), s[1], evaluate(machine, s[3]))
        elif op == "jump":
            return ("jump", evaluate(machine, s[1]))
        elif op == "call":
            machine.calls.append(evaluate(machine, s[1]))
        elif op == "ret":
            return ("ret",)
        elif op == "if":
            label = s[2] if evaluate(machine, s[1]) else s[3]
            if label.id not in labels:
                return ("label", label)  # a label of another instruction (an address label)
            pc = labels[label.id]
        elif op == "goto":
            if s[1].id not in labels:
                return ("label", s[1])
            pc = labels[s[1].id]
        elif op in ("label", "nop"):
            pass
        elif op in ("undefined", "unimplemented"):
            raise Unimplemented(op)
        else:
            raise AssertionError(op)
    return ("next",)
