"""A pure description of the Low Level IL that each instruction lifts to.

:func:`plan` returns a tuple of statements built from plain tuples, so the
lifting rules can be tested (and executed by a small interpreter in the tests)
without Binary Ninja; the adapter maps every node one to one onto a
``LowLevelILFunction`` builder call.

Expressions (``size`` in bytes)::

    ("reg", size, name)          ("temp", size, n)        ("const", size, value)   ("constptr", size, value)
    (binop, size, a, b)          binop: add sub mul divu divs modu mods and or xor lsl lsr asr
    (cmp, size, a, b)            cmp: eq ne ugt uge ult ule sgt sge slt sle (size = operand size)
    ("neg" | "zx" | "sx" | "low", size, a)                ("load", size, address)  ("unimpl", size)

Statements::

    ("set_reg", size, name, expr)      ("set_temp", size, n, expr)    ("store", size, address, value)
    ("jump_to", target)                ("jump", expr)                 ("branch", cond, true_target, false_target)
    ("call", expr)                     ("ret",)                       ("nop",)      ("undefined",)
    ("if_local", cond, true_label, false_label)    ("label", name)    ("goto_local", name)

Semantics follow the kernel's instruction-set document: 32-bit ALU results
are written to ``wN`` (which zero-extends into ``rN``); unsigned division by
zero yields 0 and modulo by zero keeps the destination (its low 32 bits for
the 32-bit form); signed division by zero yields 0, signed modulo by zero
keeps the destination, and division of the most negative value by -1 wraps
(``x / -1`` is ``-x`` and ``x % -1`` is 0); shift amounts are taken modulo
the operand width; ``LD_IMM64`` pseudo forms other than plain values and
function references have no static value and lift as ``unimpl``, as does the
condition of ``may_goto`` (it depends on the kernel's run-time loop budget).
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Optional, Tuple

from .isa import MASK64, UNRESOLVED_CALL, Insn, helper_address, kfunc_address, kfunc_identity_known
from .provenance import RELOCATABLE_LOAD_OPS

__all__ = ["BINARY_OPS", "COMPARE_OPS", "LLIL_METHODS", "UNARY_OPS", "plan", "reg_name"]

BINARY_OPS = ("add", "sub", "mul", "divu", "divs", "modu", "mods", "and", "or", "xor", "lsl", "lsr", "asr")
COMPARE_OPS = ("eq", "ne", "ugt", "uge", "ult", "ule", "sgt", "sge", "slt", "sle")
UNARY_OPS = ("neg", "zx", "sx", "low")

#: The ``LowLevelILFunction`` builder method of every unary, binary and comparison node (the adapter calls it
#: with the node's size and its emitted operands).
LLIL_METHODS = MappingProxyType({
    "add": "add", "sub": "sub", "mul": "mult", "divu": "div_unsigned", "divs": "div_signed", "modu": "mod_unsigned",
    "mods": "mod_signed", "and": "and_expr", "or": "or_expr", "xor": "xor_expr", "lsl": "shift_left",
    "lsr": "logical_shift_right", "asr": "arith_shift_right", "eq": "compare_equal", "ne": "compare_not_equal",
    "ugt": "compare_unsigned_greater_than", "uge": "compare_unsigned_greater_equal",
    "ult": "compare_unsigned_less_than", "ule": "compare_unsigned_less_equal", "sgt": "compare_signed_greater_than",
    "sge": "compare_signed_greater_equal", "slt": "compare_signed_less_than", "sle": "compare_signed_less_equal",
    "neg": "neg_expr", "zx": "zero_extend", "sx": "sign_extend", "low": "low_part"})

_ALU = MappingProxyType({"add": "add", "sub": "sub", "mul": "mul", "or": "or", "and": "and", "xor": "xor",
                        "lsh": "lsl", "rsh": "lsr", "arsh": "asr"})
_JCOND = MappingProxyType({"jeq": "eq", "jne": "ne", "jgt": "ugt", "jge": "uge", "jlt": "ult", "jle": "ule",
                           "jsgt": "sgt", "jsge": "sge", "jslt": "slt", "jsle": "sle"})


def reg_name(number: int, size: int) -> str:
    return f"{'w' if size == 4 else 'r'}{number}"


def _reg(number: int, size: int) -> tuple:
    return ("reg", size, reg_name(number, size))


def _const(size: int, value: int) -> tuple:
    return ("const", size, value & ((1 << (8 * size)) - 1))


def _address(base: int, off: int) -> tuple:
    if off == 0:
        return _reg(base, 8)
    if off < 0:
        return ("sub", 8, _reg(base, 8), _const(8, -off))
    return ("add", 8, _reg(base, 8), _const(8, off))


def _sized_reg(number: int, size: int) -> tuple:
    """Register ``number`` read at ``size`` bytes (``rN``, ``wN`` or the low part of ``rN``)."""
    if size in (4, 8):
        return _reg(number, size)
    return ("low", size, _reg(number, 8))


def _source(insn: Insn, size: int) -> tuple:
    if insn.source == "X":
        return _reg(insn.src, size)
    return _const(size, insn.imm)  # the immediate is sign-extended to 64 bits, then cut to the operand size


def _write(insn: Insn, size: int, value: tuple) -> tuple:
    return ("set_reg", size, reg_name(insn.dst, size), value)


def _bswap(value: tuple, size: int) -> tuple:
    result = None
    for index in range(size):
        part = value if index == 0 else ("lsr", size, value, _const(size, 8 * index))
        part = ("and", size, part, _const(size, 0xFF))
        shift = 8 * (size - 1 - index)
        if shift:
            part = ("lsl", size, part, _const(size, shift))
        result = part if result is None else ("or", size, result, part)
    return result


def _division(insn: Insn, size: int) -> Tuple[tuple, ...]:
    """Kernel division semantics, with explicit zero (and for signed forms, minus one) divisor cases."""
    dst = _reg(insn.dst, size)
    signed = insn.op in ("sdiv", "smod")
    modulo = insn.op in ("mod", "smod")
    op = ("mods" if signed else "modu") if modulo else ("divs" if signed else "divu")
    by_zero = (_write(insn, size, dst),) if modulo else (_write(insn, size, _const(size, 0)),)
    if modulo and size == 8:
        by_zero = ()  # a 64-bit modulo by zero leaves the destination as it is
    by_minus_one = (_write(insn, size, _const(size, 0)),) if modulo else (_write(insn, size, ("neg", size, dst)),)
    if insn.source == "K":
        divisor = insn.imm & ((1 << (8 * size)) - 1)
        if divisor == 0:
            return by_zero or (("nop",),)
        if signed and divisor == (1 << (8 * size)) - 1:
            return by_minus_one
        return (_write(insn, size, (op, size, dst, _const(size, insn.imm))),)
    divisor_reg = _reg(insn.src, size)
    body = [("if_local", ("eq", size, divisor_reg, _const(size, 0)), "zero", "nonzero"), ("label", "nonzero")]
    if signed:
        body += [("if_local", ("eq", size, divisor_reg, _const(size, -1)), "minus_one", "general"),
                 ("label", "general")]
    body += [_write(insn, size, (op, size, dst, divisor_reg)), ("goto_local", "done"), ("label", "zero")]
    body += list(by_zero)
    if signed:
        body += [("goto_local", "done"), ("label", "minus_one")] + list(by_minus_one)
    body.append(("label", "done"))
    return tuple(body)


def _alu(insn: Insn) -> Tuple[tuple, ...]:
    size = 8 if insn.width == 64 else 4
    dst = _reg(insn.dst, size)
    if insn.op in ("div", "sdiv", "mod", "smod"):
        return _division(insn, size)
    op = _ALU[insn.op]
    if op in ("lsl", "lsr", "asr"):
        if insn.source == "X":
            amount = ("and", size, _reg(insn.src, size), _const(size, 8 * size - 1))
        else:
            amount = _const(size, insn.imm & (8 * size - 1))
        return (_write(insn, size, (op, size, dst, amount)),)
    return (_write(insn, size, (op, size, dst, _source(insn, size))),)


def _end(insn: Insn, big_endian: bool) -> Tuple[tuple, ...]:
    """``be``/``le`` swap only when the requested order differs from the object's; ``bswap`` always swaps."""
    size = insn.size
    value = _sized_reg(insn.dst, size)
    swap = insn.op == "bswap" or (insn.op == "to_be") != big_endian
    result = _bswap(value, size) if swap else value
    if size == 8:
        return (("set_reg", 8, reg_name(insn.dst, 8), result),) if swap else (("nop",),)
    return (("set_reg", 8, reg_name(insn.dst, 8), ("zx", 8, result)),)


def _memory(insn: Insn) -> Tuple[tuple, ...]:
    size = insn.size
    if insn.kind in ("ldx", "ldxsx"):
        load = ("load", size, _address(insn.src, insn.off))
        if size == 8:
            value = load
        else:
            value = ("sx" if insn.kind == "ldxsx" else "zx", 8, load)
        return (("set_reg", 8, reg_name(insn.dst, 8), value),)
    address = _address(insn.dst, insn.off)
    if insn.kind == "st":
        return (("store", size, address, _const(size, insn.imm)),)
    return (("store", size, address, _sized_reg(insn.src, size)),)


def _atomic(insn: Insn) -> Tuple[tuple, ...]:
    size = insn.size
    op = insn.op
    if op == "load_acq":
        address = _address(insn.src, insn.off)
        load = ("load", size, address)
        return (("set_reg", 8, reg_name(insn.dst, 8), load if size == 8 else ("zx", 8, load)),)
    address = _address(insn.dst, insn.off)
    if op == "store_rel":
        return (("store", size, address, _sized_reg(insn.src, size)),)
    src = _reg(insn.src, size)
    old = ("temp", size, 0)
    if not insn.fetch:
        return (("store", size, address, (op, size, ("load", size, address), src)),)
    if op == "xchg":
        return (("set_temp", size, 0, ("load", size, address)), ("store", size, address, src),
                ("set_reg", size, reg_name(insn.src, size), old))
    if op == "cmpxchg":
        return (("set_temp", size, 0, ("load", size, address)),
                ("if_local", ("eq", size, old, _reg(0, size)), "swap", "done"), ("label", "swap"),
                ("store", size, address, src), ("label", "done"), ("set_reg", size, reg_name(0, size), old))
    return (("set_temp", size, 0, ("load", size, address)), ("store", size, address, (op, size, old, src)),
            ("set_reg", size, reg_name(insn.src, size), old))


def _jcond(insn: Insn) -> Tuple[tuple, ...]:
    if insn.op == "may_goto":  # taken or not depending on the kernel's run-time loop budget
        return (("branch", ("unimpl", 1), insn.target, insn.addr + 8),)
    size = 8 if insn.width == 64 else 4
    left = _reg(insn.dst, size)
    right = _source(insn, size)
    if insn.op == "jset":
        cond = ("ne", size, ("and", size, left, right), _const(size, 0))
    else:
        cond = (_JCOND[insn.op], size, left, right)
    return (("branch", cond, insn.target, insn.addr + 8),)


def _ld_imm64(insn: Insn, load_value: Optional[int] = None, load_unknown: bool = False) -> Tuple[tuple, ...]:
    relocatable = insn.op in RELOCATABLE_LOAD_OPS  # a plain value or a function reference (BPF_PSEUDO_FUNC)
    if relocatable and load_unknown:
        value = ("unimpl", 8)  # relocated, but without a static value (an extern variable, an unusable relocation)
    elif relocatable and load_value is not None:
        value = ("constptr", 8, load_value)  # the relocated address: the immediate is only an offset in the target
    elif insn.op == "imm64":
        value = ("const", 8, insn.imm64 & MASK64)
    elif insn.op == "func":
        value = ("constptr", 8, (insn.target or 0) & MASK64)
    else:
        value = ("unimpl", 8)
    return (("set_reg", 8, reg_name(insn.dst, 8), value),)


def _call(insn: Insn, call_target: Optional[int] = None) -> Tuple[tuple, ...]:
    if insn.kind == "call_local" and call_target is not None:
        target = call_target  # from the call's relocation: the immediate is not PC-relative then
    elif insn.kind == "call_helper":
        address = helper_address(insn.imm)
        target = UNRESOLVED_CALL if address is None else address
    elif insn.kind == "call_kfunc":  # a module's kfunc (nonzero offset field) has no known identity
        target = kfunc_address(insn.imm) if kfunc_identity_known(insn) else UNRESOLVED_CALL
    elif insn.imm == -1:
        target = UNRESOLVED_CALL  # "call -1": the target is only known from the relocation
    else:
        target = UNRESOLVED_CALL if insn.target is None else insn.target  # address 0 is a valid target
    return (("call", ("constptr", 8, target & MASK64)),)


def _check_address(value: Optional[int], name: str) -> None:
    if value is not None and (not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= MASK64):
        raise ValueError(f"{name} must be an unsigned 64-bit address")


def plan(insn: Insn, big_endian: bool = False, call_target: Optional[int] = None,
         load_value: Optional[int] = None, load_unknown: bool = False) -> Tuple[tuple, ...]:
    """The LLIL statements of ``insn`` (an invalid instruction lifts to ``("undefined",)``).

    ``call_target`` overrides the PC-relative target of a local call (``call``
    with source register 1) whose real target comes from a relocation.
    ``load_value`` overrides the value of a plain ``LD_IMM64`` or function
    reference (source register 4) whose relocation gives the address it loads
    (the encoded immediate is then only an offset in the target, not the
    kernel's post-load PC-relative form); ``load_unknown`` lifts such a load as
    unimplemented when the relocation names nothing with a static address (an
    extern variable, or a relocation that could not be used).  The adapter gets
    all three from :func:`provenance.resolve`.
    """
    if not isinstance(insn, Insn):
        raise TypeError("plan needs an Insn")
    _check_address(call_target, "call_target")
    _check_address(load_value, "load_value")
    kind = insn.kind
    if kind == "invalid":
        return (("undefined",),)
    if kind == "alu":
        return _alu(insn)
    if kind in ("mov", "movsx", "neg"):
        size = 8 if insn.width == 64 else 4
        if kind == "neg":
            return (_write(insn, size, ("neg", size, _reg(insn.dst, size))),)
        if kind == "mov":
            return (_write(insn, size, _source(insn, size)),)
        return (_write(insn, size, ("sx", size, _sized_reg(insn.src, insn.size))),)
    if kind == "end":
        return _end(insn, bool(big_endian))
    if kind == "addr_space_cast":
        return (("set_reg", 8, reg_name(insn.dst, 8), ("unimpl", 8)),)
    if kind == "ldimm64":
        return _ld_imm64(insn, load_value, bool(load_unknown))
    if kind == "ld_legacy":
        return (("set_reg", 8, "r0", ("unimpl", 8)),)
    if kind in ("ldx", "ldxsx", "st", "stx"):
        return _memory(insn)
    if kind == "atomic":
        return _atomic(insn)
    if kind == "ja":
        if insn.op == "gotox":
            return (("jump", ("reg", 8, reg_name(insn.dst, 8))),)
        return (("jump_to", insn.target),)
    if kind == "jcond":
        return _jcond(insn)
    if kind in ("call_helper", "call_local", "call_kfunc"):
        return _call(insn, call_target)
    return (("ret",),)  # exit: r0 holds the return value (the calling convention's return register)

