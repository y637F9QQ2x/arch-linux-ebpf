"""Builders of Binary Ninja objects from the core's records: LLIL from :func:`lift_plan.plan` results, function
types from helper prototypes, and the ``volatile`` types of read-only data (with the one rule that chooses them and
:func:`mark_read_only_ranges`, the one pass that applies it to a view, each change through the caller's guard).
:func:`view_attr` is the one guard of every property read of a Binary Ninja object.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Tuple

import binaryninja as bn

from .core import helpers, lift_plan, relocs
from .core.errors import polled

__all__ = ["TEMP_REGISTER", "emit_expression", "emit_plan", "helper_type", "mark_read_only_ranges",
           "read_only_type_decision", "view_attr"]

#: Index flag of LLIL temporary registers (``LLIL_TEMP``).
TEMP_REGISTER = 0x8000_0000
#: Bytes of a read-only range read to choose its type (a longer range is typed as bytes, never as a string).
MAX_SHAPE_BYTES = 4096
#: Data variables (and the gaps between them) one read-only range that no symbol covers is walked over before the
#: rest of it is left unmarked with an "at least N" note (see :func:`mark_read_only_ranges`).
MAX_VARS_PER_RANGE = 4096


# guarded property reads


def view_attr(obj, *path: str, default=None):
    """``obj.<path[0]>.<path[1]>...``, read through the one guard every property read of a Binary Ninja object
    (view, file, architecture) goes through: a missing attribute, a None link or a property that raises (a closing
    view, an API difference) gives ``default`` instead of failing the caller."""
    try:
        for name in path:
            obj = getattr(obj, name)
            if obj is None:
                return default
        return obj
    except Exception:
        return default


# LLIL emission

def emit_expression(il, node: tuple):
    op = node[0]
    if op == "reg":
        return il.reg(node[1], node[2])
    if op == "temp":
        return il.reg(node[1], TEMP_REGISTER | node[2])
    if op == "const":
        return il.const(node[1], node[2])
    if op == "constptr":
        return il.const_pointer(node[1], node[2])
    if op == "load":
        return il.load(node[1], emit_expression(il, node[2]))
    if op == "unimpl":
        return il.unimplemented()
    method = lift_plan.LLIL_METHODS.get(op)
    if method is not None:  # a unary, binary or comparison node: one builder call over its operands
        return getattr(il, method)(node[1], *(emit_expression(il, operand) for operand in node[2:]))
    raise ValueError(f"unknown lifting expression {op!r}")


def _jump_or_goto(arch, il, target: int) -> None:
    label = il.get_label_for_address(arch, target)
    if label is not None:
        il.append(il.goto(label))
    else:
        il.append(il.jump(il.const_pointer(8, target)))


def emit_plan(arch, il, statements) -> None:
    """Append the LLIL of a :func:`lift_plan.plan` result to ``il``."""
    labels: Dict[str, object] = {}

    def local(name: str):
        if name not in labels:
            labels[name] = bn.LowLevelILLabel()
        return labels[name]

    for statement in statements:
        op = statement[0]
        if op == "set_reg":
            il.append(il.set_reg(statement[1], statement[2], emit_expression(il, statement[3])))
        elif op == "set_temp":
            il.append(il.set_reg(statement[1], TEMP_REGISTER | statement[2], emit_expression(il, statement[3])))
        elif op == "store":
            il.append(il.store(statement[1], emit_expression(il, statement[2]), emit_expression(il, statement[3])))
        elif op == "jump_to":
            _jump_or_goto(arch, il, statement[1])
        elif op == "jump":
            il.append(il.jump(emit_expression(il, statement[1])))
        elif op == "branch":
            cond, true_target, false_target = statement[1], statement[2], statement[3]
            true_label = il.get_label_for_address(arch, true_target)
            false_label = il.get_label_for_address(arch, false_target)
            new_true, new_false = true_label is None, false_label is None
            true_label = bn.LowLevelILLabel() if new_true else true_label
            false_label = bn.LowLevelILLabel() if new_false else false_label
            il.append(il.if_expr(emit_expression(il, cond), true_label, false_label))
            if new_true:
                il.mark_label(true_label)
                il.append(il.jump(il.const_pointer(8, true_target)))
            if new_false:
                il.mark_label(false_label)  # falls through to the next instruction
        elif op == "call":
            il.append(il.call(emit_expression(il, statement[1])))
        elif op == "ret":
            il.append(il.ret(il.const_pointer(8, 0)))
        elif op == "nop":
            il.append(il.nop())
        elif op == "undefined":
            il.append(il.undefined())
        elif op == "if_local":
            il.append(il.if_expr(emit_expression(il, statement[1]), local(statement[2]), local(statement[3])))
        elif op == "label":
            il.mark_label(local(statement[1]))
        elif op == "goto_local":
            il.append(il.goto(local(statement[1])))
        else:
            raise ValueError(f"unknown lifting statement {op!r}")


# types


def _bn_type(ctype: helpers.CType):
    if ctype.pointer:
        if ctype.struct:
            target = bn.Type.named_type_reference(bn.NamedTypeReferenceClass.StructNamedTypeClass, ctype.struct)
        elif ctype.base == "void":
            target = bn.Type.void()
        else:
            target = bn.Type.int(ctype.base_width, ctype.base_signed)
        for _level in range(ctype.pointer):
            target = bn.Type.pointer_of_width(8, target)
        return target
    if ctype.base == "void":
        return bn.Type.void()
    return bn.Type.int(ctype.width, ctype.signed)


def helper_type(proto: helpers.HelperProto, convention=None):
    params = [bn.FunctionParameter(_bn_type(ctype), name) for name, ctype in proto.params]
    return bn.Type.function(_bn_type(proto.ret), params, convention, proto.varargs)


def _volatile_type(size: int, shape: str = ""):
    """The ``volatile`` type of a read-only range (``shape`` from :func:`relocs.read_only_shape`): a ``char`` array
    for a string, an unsigned integer for a 1, 2, 4 or 8 byte scalar, else an array of that many bytes."""
    shape = shape or ("int" if size in (1, 2, 4, 8) else "bytes")
    if shape == "string":
        base = bn.Type.array(bn.Type.int(1, True, "char"), size)
    elif shape == "int":
        base = bn.Type.int(size, False)
    else:
        base = bn.Type.array(bn.Type.int(1, False), size)
    builder = base.mutable_copy()
    builder.volatile = True
    return builder.immutable_copy()


def _is_volatile(var_type) -> bool:
    try:
        return bool(getattr(var_type, "volatile", False))
    except Exception:  # an API difference: treat the type as not volatile (it is then retyped where allowed)
        return False


def _with_volatile(var_type):
    """``var_type`` with the ``volatile`` qualifier added and nothing else changed (its struct, sign, width, name)."""
    builder = var_type.mutable_copy()
    builder.volatile = True
    return builder.immutable_copy()


def _is_sized_integer(var_type, size: int) -> bool:
    """Whether ``var_type`` is a plain integer exactly ``size`` bytes wide: the type the ELF loader gives a 1, 2,
    4 or 8 byte data symbol from its size alone (``uint64_t`` for an 8-byte ``char fmt[]``)."""
    return (view_attr(var_type, "type_class") == bn.TypeClass.IntegerTypeClass
            and view_attr(var_type, "width") == size)


def read_only_type_decision(existing, size: int, read: Callable[[], bytes], user: bool = False,
                            covering=None) -> Tuple[str, object]:
    """The one rule of the read-only (``const volatile``) pass at a global with the data variable ``existing``
    (or None), inside the variable ``covering`` that starts before it (or None): ``(action, type)``.  ``keep``:
    already volatile (or inside a volatile variable); ``promote`` (``user`` pass): an automatic volatile one becomes
    a user variable of the same type; ``keep_user``: a user type, kept (noted); ``keep_covered``: inside a
    variable that starts earlier and is not volatile (a user struct over several globals, say), kept whole rather
    than split (noted); ``qualify``: an automatic one (loader, debug info, analysis) gets ``volatile`` added to its
    own type; ``define``: none yet, a guessed volatile type of ``size`` bytes.  An existing type is never replaced
    by a guessed one, and an existing variable is never split, with one exception: an automatic plain integer
    exactly as wide as the range (volatile or not) over bytes that :func:`relocs.read_only_shape` calls an exact
    string (``"cls=%d\\n\\0"`` in 8 bytes, ``"abc\\0"`` in 4) is the loader's guess from the symbol size alone, so
    it is redefined (``define``) as a volatile ``char`` array of that size."""
    if existing is None and covering is not None:
        outer = view_attr(covering, "type")
        if outer is not None and _is_volatile(outer):
            return "keep", outer
        return "keep_covered", outer
    if existing is None:
        return "define", _volatile_type(size, relocs.read_only_shape(read(), size))
    current = view_attr(existing, "type")
    automatic = bool(view_attr(existing, "auto_discovered", default=False))
    if (automatic and current is not None and _is_sized_integer(current, size)
            and relocs.read_only_shape(read(), size) == "string"):
        return "define", _volatile_type(size, "string")
    if current is not None and _is_volatile(current):
        return ("promote" if user and automatic else "keep"), current
    if not automatic:
        return "keep_user", current
    if current is None:
        raise ValueError("the type of the existing variable could not be read; it is kept")
    return "qualify", _with_volatile(current)


def _may_name(symbol, name: str, aliases: Iterable[str] = (), placeholder: bool = False) -> bool:
    """Whether a pass may (re)name the address holding ``symbol``: only where there is no symbol yet or only the
    loader's (auto) one with another name that is not one of ``aliases`` (the other symtab names of the same
    function, one of which the loader may have chosen: an export name is never replaced by its alias).  A user
    symbol (the user's own, or this plugin's from an earlier pass) is never replaced; a name that cannot be read
    is kept.  A ``placeholder`` (a name made up because the object's own name could not be read, see
    :attr:`objfile.Program.placeholder`) only fills an address with no symbol at all: it replaces nothing."""
    if symbol is None:
        return True
    if placeholder:
        return False
    if not bool(view_attr(symbol, "auto", default=False)):
        return False
    current = view_attr(symbol, "name")
    return current is not None and current != name and current not in set(aliases)


def _mapped_ranges(ranges, sections, cancelled: Optional[Callable[[], bool]] = None
                   ) -> Tuple[Tuple[Tuple[int, int], ...], int]:
    """``((address, size), ...)`` of the :func:`relocs.read_only_ranges` mapped in the view, and how many are not."""
    mapped: List[Tuple[int, int]] = []
    unmapped = 0
    for section_index, offset, size in polled(ranges, cancelled, "finding where the read-only data is mapped"):
        base = sections(section_index)
        if base is None:
            unmapped += 1
        else:
            mapped.append((base + offset, size))
    return tuple(mapped), unmapped


# marking read-only data volatile


def _read_quietly(bv, address: int, size: int) -> bytes:
    """The bytes at ``address`` for choosing a type: a failed read gives none (the range is then not a string)."""
    try:
        return bytes(bv.read(address, size))
    except Exception:
        return b""


def _covering_var(bv, address: int):
    """The data variable that starts before ``address`` and covers it, or None.  A variable whose extent cannot be
    read is taken as covering (it is then kept whole, never split by a guess)."""
    previous = bv.get_previous_data_var_before(address)
    if previous is None:
        return None
    start, width = view_attr(previous, "address"), view_attr(previous, "type", "width")
    if isinstance(start, int) and isinstance(width, int) and not start < address < start + width:
        return None
    return previous


def _room_before_next_var(bv, address: int, size: int) -> int:
    """``size`` cut at the next data variable that starts inside ``[address, address + size)`` (the user's, the
    loader's or debug info's): a guessed range never covers or displaces it."""
    start = view_attr(bv.get_next_data_var_after(address), "address")
    return start - address if isinstance(start, int) and address < start < address + size else size


def mark_read_only_ranges(bv, ranges, summary, poll_at: Callable[[str], None], changes, user: bool) -> List[str]:
    """Make each read-only ``(address, size)`` range volatile through :func:`read_only_type_decision`; the notes
    of what was left foldable or could not be finished (the caller adds and logs them).

    libbpf lets user space set ``.rodata`` globals before load (``const
    volatile``), so their bytes are only compiled defaults; Binary Ninja folds
    loads from read-only memory unless the variable is volatile.  ``user``:
    user variables (one undo step), else auto ones.  Only new changes count
    (``summary.read_only_marked``).  Every change goes through
    ``changes.run`` (one failure skips only that range or step).

    A range with no variable at its start (none covering it either) is laid
    over no variable: it is cut at the first variable that starts inside it,
    and the rest of it is walked (:func:`_walk_inside`), each variable inside
    going through the same rule (an automatic one gets ``volatile``, a user's
    is kept and noted) and each gap between them getting a guessed volatile
    type, so no part of the range is left foldable silently.
    """
    counts = {"kept": 0, "narrow": 0, "covered": 0, "inside": 0, "capped": 0, "stopped": 0}
    marked_until = [-1]  # end of the last range this pass made volatile in full (the ranges are sorted)

    def one(address: int, size: int, existing, outer) -> str:
        """The rule at one variable (or gap): returns the action taken."""
        action, var_type = read_only_type_decision(
            existing, size, lambda: _read_quietly(bv, address, min(size, MAX_SHAPE_BYTES)), user, outer)
        if action in ("keep", "keep_user", "keep_covered"):
            counts["kept"] += action == "keep_user"  # the user's own type is kept
            counts["covered"] += action == "keep_covered"  # the variable it lies in is kept whole
            return action
        if user:
            bv.define_user_data_var(address, var_type)
        else:
            bv.define_data_var(address, var_type)
        summary.read_only_marked += 1
        if action == "define":
            marked_until[0] = max(marked_until[0], address + size)
        width = view_attr(var_type, "width")
        if action == "qualify" and isinstance(width, int) and 0 < width < size:
            counts["narrow"] += 1
        return action

    def mark(address: int, size: int) -> None:
        if address + size <= marked_until[0]:
            return  # inside a range just made volatile: nothing to read or change (keeps the pass linear)
        existing = bv.get_data_var_at(address)
        outer = _covering_var(bv, address) if existing is None else None
        if existing is None and outer is None:
            room = _room_before_next_var(bv, address, size)  # never laid over a variable that starts inside it
            if room < size:
                one(address, room, None, None)
                _walk_inside(bv, address + room, address + size, one, counts, poll_at, changes)
                marked_until[0] = max(marked_until[0], address + size)  # a nested range is not walked again
                return
        one(address, size, existing, outer)

    for index, (address, size) in enumerate(ranges):
        if index % 256 == 0:
            poll_at("marking read-only data volatile")
        changes.run(f"{address:#x}", f"marking the read-only data at {address:#x} volatile",
                    lambda address=address, size=size: mark(address, size))
    return _read_only_notes(counts)


def _walk_inside(bv, cursor: int, end: int, one, counts: Dict[str, int], poll_at: Callable[[str], None],
                 changes) -> None:
    """The rest ``[cursor, end)`` of a read-only range that no symbol covers, after the first variable inside it
    cut it: each variable there and each gap between them goes through ``one`` (the type rule), each step through
    ``changes.run`` (a step that fails is listed and ends the walk of this range, counted).  At most
    :data:`MAX_VARS_PER_RANGE` steps (counted as "at least N" when the range holds more)."""
    steps = 0
    while cursor < end:
        if steps >= MAX_VARS_PER_RANGE:
            counts["capped"] += 1
            return
        if steps % 256 == 0:
            poll_at("marking read-only data volatile")
        steps += 1
        moved: List[int] = []

        def step(at: int = cursor) -> None:
            existing = bv.get_data_var_at(at)
            if existing is None:
                gap = _room_before_next_var(bv, at, end - at)
                one(at, gap, None, None)
                moved.append(at + gap)
                return
            width = view_attr(existing, "type", "width")
            if not isinstance(width, int) or width <= 0:
                raise ValueError("the extent of a data variable inside the range could not be read; the rest of the "
                                 "range is not marked")
            if one(at, width, existing, None) in ("qualify", "promote", "keep"):
                counts["inside"] += 1
            moved.append(at + width)

        if not changes.run(f"{cursor:#x}", f"marking the read-only data at {cursor:#x} volatile", step):
            counts["stopped"] += 1
            return
        cursor = moved[-1]


def _read_only_notes(counts: Dict[str, int]) -> List[str]:
    """The notes of what the read-only pass left foldable or could not finish."""
    texts = []
    if counts["kept"]:
        texts.append(f"{counts['kept']} read-only globals keep a type the user set that is not volatile; Binary Ninja "
                     "may read their compiled defaults as constants")
    if counts["narrow"]:
        texts.append(f"{counts['narrow']} read-only globals keep an automatic type narrower than the global (now "
                     "volatile); loads past that type may still be read as constants")
    if counts["covered"]:
        texts.append(f"{counts['covered']} read-only globals lie inside a data variable that starts before them and "
                     "is not volatile (the user's, the loader's or debug info's); it is kept whole, not split, so "
                     "Binary Ninja may read their compiled defaults as constants")
    if counts["inside"]:
        texts.append(f"{counts['inside']} data variables lie inside read-only ranges that no symbol covers (a "
                     "stripped or ld -r object); each is volatile now (automatic ones got the qualifier on their own "
                     "type), and the bytes between them were marked volatile too")
    if counts["capped"]:
        texts.append(f"at least {counts['capped']} read-only ranges that no symbol covers hold more than "
                     f"{MAX_VARS_PER_RANGE} data variables and gaps; the rest of each is not marked volatile, so "
                     "Binary Ninja may read its compiled defaults as constants")
    if counts["stopped"]:
        texts.append(f"{counts['stopped']} read-only ranges that no symbol covers could not be walked to their end "
                     "(see Failed changes); the rest of each is not marked volatile, so Binary Ninja may read its "
                     "compiled defaults as constants")
    return texts
