"""Everything that talks to Binary Ninja: the architectures, calling convention and platforms, and the
annotation pass that applies an eBPF object's programs, relocations and helper stubs to a view.

The decoding, text, lifting rules, ELF walk and reports live in the pure
``core`` package; this module only maps their records onto the Binary Ninja
API.
"""

from __future__ import annotations

import sys
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import binaryninja as bn

from .bn_build import (MAX_SHAPE_BYTES, MAX_VARS_PER_RANGE, TEMP_REGISTER, _covering_var, _is_volatile,  # noqa: F401
                       _mapped_ranges, _may_name, _read_quietly, _room_before_next_var, _volatile_type, _with_volatile,
                       emit_expression, emit_plan, helper_type, mark_read_only_ranges, read_only_type_decision,
                       view_attr)
from .core import elf_records, helpers, isa, lift_plan, objfile, provenance, relocs
from .core.errors import AnalysisCancelled, BoundedNotes, ParseError, poll, polled
from .core.report import ApplySummary, describe, json_report, plain, program_tag_text

__all__ = [
    "ARCH_BE", "ARCH_LE", "AnnotateOptions", "Annotation", "EM_BPF", "METADATA_KEY", "PATCH_RECORD_KEY", "PLATFORM_BE",
    "PLATFORM_LE",
    "RelocatedTargets", "TAG_TYPE", "annotate", "btf_hint", "is_ebpf_view", "log", "log_capped",
    "mark_read_only_data_of_view", "read_object_bytes", "register_architectures", "relocated_call_targets",
    "view_attr", "view_source",
    "show_message", "show_report", "ui_enabled",
]

LOGGER = "Linux eBPF Architecture"
ARCH_LE = "ebpf"
ARCH_BE = "ebpf_be"
PLATFORM_LE = "linux-ebpf"
PLATFORM_BE = "linux-ebpf_be"
CALLING_CONVENTION = "ebpf"
EM_BPF = elf_records.EM_BPF
METADATA_KEY = "arch_linux_ebpf.state"
#: Metadata key of the record of relocation patches written into the view (see :func:`read_object_bytes`).
PATCH_RECORD_KEY = "arch_linux_ebpf.patches"
TAG_TYPE = "eBPF program"
TAG_ICON = "\u2699"
HELPER_SECTION = ".ebpf_helpers"
KFUNC_SECTION = ".ebpf_kfuncs"
#: Largest kfunc stub region created, in slots (kfunc BTF IDs further apart are not given stubs).
MAX_KFUNC_SPAN = 0x10000
#: Views whose relocated call targets are kept (the least recently used one is dropped beyond this).
MAX_CACHED_VIEWS = 32
#: Relocated sites (calls and LD_IMM64 loads, over all cached views) kept; older views are dropped beyond this.
MAX_CACHED_SITES = 4_000_000
#: Changes Binary Ninja failed to make that the adapter logs one by one (all are in the report).
MAX_LOGGED_FAILURES = 20
#: Programs named in the note about functions Binary Ninja did not create (all are counted).
MAX_NAMED_FAILURES = 5
#: Problems met while the relocations are read for lifting that are logged one by one (all are counted).
MAX_LOGGED_PROBLEMS = 20


def log(level: str, text: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(str(text), LOGGER)


def log_capped(source: str, lines: Iterable[str], total: int, what: str, limit: Optional[int] = None) -> None:
    """Log the first ``limit`` of ``lines`` at warning level, then one line counting the ``total - limit`` others.

    Every list of problems that drops or changes data (caps reached, tables
    ignored, sections not mapped) is logged through this helper, so that none
    is silent and none floods the log.
    """
    limit = MAX_LOGGED_PROBLEMS if limit is None else limit
    shown = 0
    for line in lines:
        if shown >= limit:
            break
        log("warn", f"{source}: {line}")
        shown += 1
    if total > shown:
        log("warn", f"{source}: {total - shown} more {what} are not logged (see the report)")


def ui_enabled() -> bool:
    try:
        return bool(bn.core_ui_enabled())
    except Exception:
        return False


def show_message(title: str, text: str, error: bool = False, warning: bool = False) -> None:
    icon = bn.MessageBoxIcon.ErrorIcon if error else (bn.MessageBoxIcon.WarningIcon if warning
                                                      else bn.MessageBoxIcon.InformationIcon)
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    if ui_enabled():
        bv.show_markdown_report(title, markdown, plaintext)
    else:
        log("info", plaintext)


# architecture


def _registers() -> Dict[str, "bn.RegisterInfo"]:
    regs = {}
    for number in range(isa.REG_COUNT):
        regs[f"r{number}"] = bn.RegisterInfo(f"r{number}", 8)
    for number in range(isa.REG_COUNT):
        regs[f"w{number}"] = bn.RegisterInfo(f"r{number}", 4, 0, bn.ImplicitRegisterExtend.ZeroExtendToFullWidth)
    return regs


TOKEN_TYPES = {
    "text": bn.InstructionTextTokenType.TextToken,
    "mnemonic": bn.InstructionTextTokenType.InstructionToken,
    "reg": bn.InstructionTextTokenType.RegisterToken,
    "int": bn.InstructionTextTokenType.IntegerToken,
    "addr": bn.InstructionTextTokenType.PossibleAddressToken,
    "code": bn.InstructionTextTokenType.CodeRelativeAddressToken,
    "begin_mem": bn.InstructionTextTokenType.BeginMemoryOperandToken,
    "end_mem": bn.InstructionTextTokenType.EndMemoryOperandToken,
}


class _EbpfArchitecture(bn.Architecture):
    """Shared implementation of both byte orders (subclasses set ``name`` and ``endianness``)."""

    address_size = 8
    default_int_size = 8
    instr_alignment = isa.INSN_SIZE
    max_instr_length = 2 * isa.INSN_SIZE
    opcode_display_length = isa.INSN_SIZE
    regs = _registers()
    stack_pointer = "r10"
    link_reg = None
    flags = []
    flag_write_types = []
    big_endian = False

    def _decode(self, data, addr: int) -> isa.Insn:
        return isa.decode(bytes(data[:2 * isa.INSN_SIZE]), addr, self.big_endian)

    def get_instruction_info(self, data, addr):
        insn = self._decode(data, addr)
        if not insn.valid or not insn.length:
            return None
        info = bn.InstructionInfo()
        info.length = insn.length
        if insn.kind == "ja" and insn.target is None:
            info.add_branch(bn.BranchType.IndirectBranch)
        elif insn.kind == "ja":
            info.add_branch(bn.BranchType.UnconditionalBranch, insn.target)
        elif insn.kind == "jcond":
            info.add_branch(bn.BranchType.TrueBranch, insn.target)
            info.add_branch(bn.BranchType.FalseBranch, addr + isa.INSN_SIZE)
        elif insn.kind == "exit":
            info.add_branch(bn.BranchType.FunctionReturn)
        # A local call ("call" with source register 1) reports no CallDestination: in a relocatable object its
        # immediate is relative to the relocation's symbol, not to the instruction, and this callback cannot see
        # the relocations.  The lifted call carries the real target (see get_instruction_low_level_il).
        return info

    def get_instruction_text(self, data, addr):
        insn = self._decode(data, addr)
        length = insn.length or (isa.INSN_SIZE if len(data) >= isa.INSN_SIZE else 0)
        if not length:
            return None
        # The one provenance rule of the text: a value a relocation may set is never shown as an address.
        result = [bn.InstructionTextToken(TOKEN_TYPES[token.kind], token.text, token.value)
                  for token in provenance.display_tokens(insn)]
        return result, length

    def get_instruction_low_level_il(self, data, addr, il):
        insn = self._decode(data, addr)
        if not insn.length:
            return None
        found = _relocated(il, insn)
        emit_plan(self, il, lift_plan.plan(insn, self.big_endian, found.call_target, found.load_value,
                                           found.load_unknown))
        return insn.length


class EbpfArchitecture(_EbpfArchitecture):
    name = ARCH_LE
    endianness = bn.Endianness.LittleEndian
    big_endian = False


class EbpfBigEndianArchitecture(_EbpfArchitecture):
    name = ARCH_BE
    endianness = bn.Endianness.BigEndian
    big_endian = True


class EbpfCallingConvention(bn.CallingConvention):
    name = CALLING_CONVENTION
    int_arg_regs = ["r1", "r2", "r3", "r4", "r5"]
    int_return_reg = "r0"
    caller_saved_regs = ["r0", "r1", "r2", "r3", "r4", "r5"]
    callee_saved_regs = ["r6", "r7", "r8", "r9", "r10"]
    eligible_for_heuristics = True


class EbpfPlatform(bn.Platform):
    name = PLATFORM_LE


class EbpfBigEndianPlatform(bn.Platform):
    name = PLATFORM_BE


# relocated local calls


#: Relocated call site -> target, with ``loads``, ``read_only``, ``unknown`` and ``uncertain`` (pure; see there).
RelocatedTargets = provenance.RelocationFacts


_CALL_TARGETS: "OrderedDict[object, Dict[int, int]]" = OrderedDict()
_CALL_TARGETS_LOCK = threading.Lock()
#: Views whose call targets one thread is computing now; the other lifting threads wait for its result.
_CALL_TARGETS_PENDING: Dict[object, threading.Event] = {}
#: Views whose relocation read was stopped by an aborted analysis (bounded like the cache): while the analysis
#: stays aborted, lifting them returns no targets at once instead of reading the file (and warning) again.
_ABORTED: "OrderedDict[object, bool]" = OrderedDict()
#: Failed relocation reads per view (bounded like the cache); see ``MAX_READ_ATTEMPTS``.
_FAILED: "OrderedDict[object, int]" = OrderedDict()
#: Reads of a view's relocations tried (each failure logged) before the unknown result is cached.
MAX_READ_ATTEMPTS = 3
#: Views (by identity, bounded like the cache) holding relocation patches that a pass of this session could neither
#: record nor write back -> how many: every later read of their bytes is doubtful (see :func:`read_object_bytes`),
#: even when no stored record says so (storing the record is what failed).
_UNRECORDED: "OrderedDict[object, Tuple[int, object]]" = OrderedDict()


def _view_of(il):
    """The view of the function ``il`` is lifted for, or None (no function, or an API without one)."""
    try:
        function = getattr(il, "source_function", None)
        return getattr(function, "view", None) if function is not None else None
    except Exception:
        return None


def view_source(bv) -> str:
    """The file name of ``bv`` for log lines and reports (``"view"`` when it cannot be read)."""
    try:
        return str(view_attr(bv, "file", "filename", default="") or "view")
    except Exception:  # a file name whose str() raises
        return "view"


def _geometry(bv) -> Tuple[Optional[int], Optional[int]]:
    """Where ``bv`` starts and how long it is: a rebased view (same file, same session) gets its own cache entry."""
    try:
        return int(getattr(bv, "start", 0) or 0), int(getattr(bv, "length", 0) or 0)  # unknown, not 0, on failure
    except Exception:
        return None, None


def _cache_key(bv) -> object:
    session = view_attr(bv, "file", "session_id")
    if isinstance(session, int):
        return ("session", session, str(view_attr(bv, "view_type", default=""))) + _geometry(bv)
    return ("object", id(bv)) + _geometry(bv)


def _weak(bv):
    try:
        return weakref.ref(bv)
    except TypeError:
        return None


def _belongs_to(targets, key, bv) -> bool:
    """Whether the cached ``targets`` are ``bv``'s: an object id is reused after a view is collected, so entries
    cached under one are checked against a weak reference to their view."""
    if key[0] != "object":
        return True
    owner = getattr(targets, "owner", None)
    return owner is not None and owner() is bv


def _identity(bv) -> object:
    """``bv`` across changes of its geometry (an annotation pass adds stub sections): its session and view type,
    else its object id (checked against a weak reference where one is kept)."""
    key = _cache_key(bv)
    return key[:3] if key[0] == "session" else key[:2]


def _remember_unrecorded(bv, count: int) -> None:
    """Note that ``count`` patches stay in ``bv`` without a record (bounded; the oldest view is forgotten)."""
    identity = _identity(bv)
    with _CALL_TARGETS_LOCK:
        previous = _UNRECORDED.get(identity, (0, None))[0]
        _UNRECORDED[identity] = (previous + count, _weak(bv))
        _UNRECORDED.move_to_end(identity)
        while len(_UNRECORDED) > MAX_CACHED_VIEWS:
            _UNRECORDED.popitem(last=False)


def _unrecorded_patches(bv) -> int:
    """How many patches this session left in ``bv`` without a record (0 when none, or the view is another one)."""
    identity = _identity(bv)
    with _CALL_TARGETS_LOCK:
        count, owner = _UNRECORDED.get(identity, (0, None))
    if identity[0] == "object" and (owner is None or owner() is not bv):
        return 0
    return count


def forget_relocated_targets(bv) -> None:
    """Drop the cached relocated targets of ``bv`` (after a change of its sections)."""
    key = _cache_key(bv)
    with _CALL_TARGETS_LOCK:
        _CALL_TARGETS.pop(key, None)
        _ABORTED.pop(key, None)
        _FAILED.pop(key, None)


def _analysis_aborted(bv) -> Callable[[], bool]:
    """Cancellation callback of the lifting path: Binary Ninja's own abort flag for ``bv``."""
    def aborted() -> bool:
        try:
            return bool(view_attr(bv, "analysis_is_aborted", default=False))
        except Exception:
            return False
    return aborted


def _asked_to_stop(cancelled: Optional[Callable[[], bool]]) -> bool:
    """Whether a caller's cancellation callback says stop (a callback that raises does not)."""
    if cancelled is None:
        return False
    try:
        return bool(cancelled())
    except Exception:
        return False


def _compute_call_targets(bv, cancelled: Optional[Callable[[], bool]] = None) -> Optional[Dict[int, int]]:
    """The relocated targets of ``bv`` (a :class:`RelocatedTargets`), or None when the analysis was aborted while
    they were read.  Runs on an analysis thread (or a task); other lifting threads wait for it.  Linear in the
    file; every pass (the record restore included) polls the abort flag and ``cancelled`` (the task's flag,
    which raises :class:`AnalysisCancelled`; nothing is cached then).
    """
    aborted = _analysis_aborted(bv)
    stop = aborted if cancelled is None else (lambda: aborted() or _asked_to_stop(cancelled))
    name = view_source(bv)
    try:
        if _is_raw_dump(bv):  # before the size cap: a raw dump of any size has no relocations
            return RelocatedTargets()
        data = read_object_bytes(bv, cancelled=stop)  # the record restore polls the abort flag too
        if data[:4] != b"\x7fELF":
            return RelocatedTargets()  # a raw instruction dump: its local calls are PC-relative
        elf = elf_records.parse_elf(data, stop)
        sites, _others, warnings = relocs.join(data, elf, stop)
        sections = SectionMap(bv, elf, stop)
        calls = relocs.call_targets(sites, sections, stop)
        loads = relocs.load_targets(sites, sections, stop)
        problems = BoundedNotes(initial=elf.warnings)
        problems.extend(warnings)
        read_only = _mapped_ranges(relocs.read_only_ranges(sites, elf, stop, problems), sections, stop)[0]
        uncertain = provenance.uncertain_ranges(elf, sections, stop)
        problems.extend(sections.problems.freeze())
        _log_lifting_problems(name, problems)
        if any(elf.sections[index].executable for index in sections.failed):  # code at unknown addresses: none
            log("warn", f"{name}: {len(sections.failed)} section mappings could not be read; local calls and "
                        "LD_IMM64 loads lift as unresolved until they can be read")  # of its values is a fact
            return RelocatedTargets(unknown=True)
        return RelocatedTargets(calls, loads, read_only, uncertain=uncertain)
    except AnalysisCancelled:
        if _asked_to_stop(cancelled):
            raise  # the calling task was cancelled, not the analysis: nothing is cached or marked aborted
        log("warn", f"{name}: the analysis was aborted while the relocations were read; local calls and LD_IMM64 "
                    "loads lift as unresolved until it runs again")
        return None
    except Exception as exc:  # never fail a lifting callback; nothing read here is shown as a fact
        log("warn", f"{name}: the relocations could not be read ({describe(exc)}); rather than lifted as "
                    "PC-relative, local calls and LD_IMM64 loads lift as unresolved until they can be read")
        return RelocatedTargets(unknown=True)


def _log_lifting_problems(name: str, problems: BoundedNotes) -> None:
    """The lifting path drops what it cannot read (an ignored relocation table, a cap, an unmapped section):
    say so at warning level, once per view, instead of lifting wrong targets silently."""
    if not problems.total:
        return
    log("warn", f"{name}: {problems.total} problems while the relocations were read for lifting; relocated calls "
                "and LD_IMM64 loads they affect lift as unresolved (never as PC-relative calls or encoded "
                "constants). Show eBPF Report lists them all.")
    log_capped(name, (f"lifting: {text}" for text in problems.items), problems.total, "lifting problems")


def _cached_size(targets) -> int:
    return int(getattr(targets, "size", len(targets)))


#: Seconds a caller with a cancellation callback waits for another thread's read before it polls the callback.
PENDING_POLL_SECONDS = 0.1


def relocated_call_targets(bv, cancelled: Optional[Callable[[], bool]] = None) -> Dict[int, int]:
    """Address of every relocation site in ``bv`` -> where a local call there goes (cached per view).

    A relocated ``call``'s immediate is relative to its relocation's symbol;
    calls without a relocation are PC-relative.  ``cancelled`` (a task's flag)
    is polled during the read and while another thread's read is awaited.
    """
    key = _cache_key(bv)
    while True:
        if _asked_to_stop(cancelled):
            raise AnalysisCancelled("cancelled while the relocations were read")
        with _CALL_TARGETS_LOCK:
            found = _CALL_TARGETS.get(key)
            if found is not None and _belongs_to(found, key, bv):
                _CALL_TARGETS.move_to_end(key)
                return found
            was_aborted = key in _ABORTED
        if was_aborted and _analysis_aborted(bv)():
            return RelocatedTargets(unknown=True)  # still aborted: not read (or logged) again until it runs again
        with _CALL_TARGETS_LOCK:
            pending = _CALL_TARGETS_PENDING.get(key)
            if pending is None:
                pending = _CALL_TARGETS_PENDING[key] = threading.Event()
                break  # this thread computes them
        # Another thread reads the file; then take its result (or compute, if it failed).  A caller that can be
        # cancelled polls its flag meanwhile (the read is bounded, so the plain wait ends too).
        if cancelled is None:
            pending.wait()
        else:
            while not pending.wait(PENDING_POLL_SECONDS):
                if _asked_to_stop(cancelled):
                    raise AnalysisCancelled("cancelled while the relocations were read")
    try:
        computed = _compute_call_targets(bv) if cancelled is None else _compute_call_targets(bv, cancelled)
        if computed is None:
            with _CALL_TARGETS_LOCK:  # aborted: the targets are not cached, only that the read was aborted
                _ABORTED[key] = True
                _ABORTED.move_to_end(key)
                while len(_ABORTED) > MAX_CACHED_VIEWS:
                    _ABORTED.popitem(last=False)
            return RelocatedTargets(unknown=True)  # the read was stopped: nothing it would give is known
        targets = computed
        if getattr(targets, "unknown", False) and not _give_up(key, bv):
            return targets  # not cached: a later lift reads the file again (a bounded number of times)
        if key[0] == "object" and isinstance(targets, RelocatedTargets):
            targets.owner = _weak(bv)
        with _CALL_TARGETS_LOCK:
            _ABORTED.pop(key, None)
            if not getattr(targets, "unknown", False):
                _FAILED.pop(key, None)
            _CALL_TARGETS[key] = targets
            _CALL_TARGETS.move_to_end(key)
            while len(_CALL_TARGETS) > 1 and (len(_CALL_TARGETS) > MAX_CACHED_VIEWS or sum(
                    _cached_size(entry) for entry in _CALL_TARGETS.values()) > MAX_CACHED_SITES):
                _CALL_TARGETS.popitem(last=False)
    finally:  # also when the computation was interrupted: a waiting thread then computes them itself
        with _CALL_TARGETS_LOCK:
            _CALL_TARGETS_PENDING.pop(key, None)
        pending.set()
    return targets


def _give_up(key, bv) -> bool:
    """Count a failed read; True (logged once) when ``MAX_READ_ATTEMPTS`` reads failed: the result is cached."""
    with _CALL_TARGETS_LOCK:
        attempts = _FAILED.get(key, 0) + 1
        _FAILED[key] = attempts
        _FAILED.move_to_end(key)
        while len(_FAILED) > MAX_CACHED_VIEWS:
            _FAILED.popitem(last=False)
    if attempts < MAX_READ_ATTEMPTS:
        return False
    log("warn", f"{view_source(bv)}: the relocations could not be read in {attempts} attempts; local calls and "
                "LD_IMM64 loads stay unresolved until the view is annotated again or reopened")
    return True


def _relocated(il, insn: isa.Insn) -> provenance.Resolution:
    """What the relocations give ``insn`` (see :func:`lift_plan.plan`), through the one rule
    :func:`provenance.resolve`: a relocated local call's target, the address a relocated ``LD_IMM64`` (plain or
    function reference) loads, or unresolved where a relocation exists (or may have been lost) without a value."""
    if provenance.relocation_role(insn) is None:
        return provenance.ENCODED
    view = _view_of(il)
    if view is None:  # lifted without a function (another plugin or a script lifting bytes): whether relocations
        return provenance.resolve(insn, {}, {}, unknown=True)  # set this value is unknown, so it is unresolved
    targets = relocated_call_targets(view)
    return provenance.resolve(insn, targets, getattr(targets, "loads", None) or {},
                              bool(getattr(targets, "unknown", False)), getattr(targets, "uncertain", None))


# registration

@dataclass
class Registration:
    architectures: Dict[str, object] = field(default_factory=dict)
    platforms: Dict[str, object] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


_STATE = Registration()


def registration() -> Registration:
    return _STATE


def register_architectures() -> Registration:
    """Register both architectures, their calling convention and platforms, and EM_BPF for the ELF view."""
    for arch_class, platform_class, endianness in (
            (EbpfArchitecture, EbpfPlatform, bn.Endianness.LittleEndian),
            (EbpfBigEndianArchitecture, EbpfBigEndianPlatform, bn.Endianness.BigEndian)):
        if arch_class.name in _STATE.architectures:
            continue
        taken: Dict[str, bool] = {}
        if not _registration_step(f"checking for an existing {arch_class.name} architecture",
                                  lambda name=arch_class.name: taken.__setitem__("found", name in bn.Architecture)):
            continue  # unknown whether another plugin holds the name: it is not replaced (the other order goes on)
        if taken["found"]:
            note = f"an architecture named {arch_class.name!r} is already registered (another plugin?); it is kept"
            _STATE.notes.append(note)
            log("warn", note)
            continue
        _register_one(arch_class, platform_class, endianness)
    return _STATE


def _registration_step(what: str, action: Callable[[], object]) -> bool:
    """The one guard of every registration call: a failure is noted and logged, and only the steps that depend
    on it are skipped (the other byte order is still registered)."""
    try:
        action()
        return True
    except Exception as exc:
        note = f"{what} failed ({describe(exc)}); it is skipped"
        _STATE.notes.append(note)
        log("warn", note)
        return False


def _register_one(arch_class, platform_class, endianness) -> None:
    """Register one byte order, each step through :func:`_registration_step`."""
    name = arch_class.name
    held: Dict[str, object] = {}
    if not _registration_step(f"registering the {name} architecture",
                              lambda: held.__setitem__("arch", arch_class.register())):
        return
    arch = held["arch"]
    _STATE.architectures[name] = arch

    def convention() -> None:
        made = EbpfCallingConvention(arch, CALLING_CONVENTION)
        arch.register_calling_convention(made)
        arch.default_calling_convention = made
        held["convention"] = made

    _registration_step(f"registering the {name} calling convention", convention)

    def platform() -> None:
        made = platform_class(arch)
        if "convention" in held:
            made.register_calling_convention(held["convention"])
            made.default_calling_convention = held["convention"]
        made.register("linux")
        held["platform"] = made
        _STATE.platforms[name] = made

    _registration_step(f"registering the {name} platform", platform)

    def elf_mapping() -> None:
        try:
            elf = bn.BinaryViewType["ELF"]
        except KeyError:
            note = "the ELF view type is not available: EM_BPF objects will not pick the eBPF architecture"
            _STATE.notes.append(note)
            log("warn", note)
            return
        elf.register_arch(EM_BPF, endianness, arch)
        if "platform" in held:
            elf.register_default_platform(arch, held["platform"])

    _registration_step(f"mapping EM_BPF ({name}) in the ELF view type", elf_mapping)


def is_ebpf_view(bv) -> bool:
    return view_attr(bv, "arch", "name") in (ARCH_LE, ARCH_BE)


def btf_hint() -> str:
    """Where to get the BTF types applied: the suite's BTF Type Import plugin, when it is loaded."""
    if any(name.endswith("btf_import.plugin") for name in list(sys.modules)):
        return "Apply them with Plugins > BTF Type Import > Import BTF from View."
    return "The BTF Type Import plugin can apply them (it is not loaded here)."


# reading the object


def _brief(exc: BaseException) -> str:
    """A one-line, bounded description of ``exc`` for a user-facing message."""
    return describe(exc, 120)


def read_object_bytes(bv, problems: Optional[BoundedNotes] = None,
                      cancelled: Optional[Callable[[], bool]] = None) -> bytes:
    """The file bytes behind ``bv`` (its raw parent view), at most ``elf_records.MAX_INPUT`` bytes, as the file
    was before any annotation pass patched relocations into it.

    An annotation pass writes relocated values into the view, and Binary
    Ninja may keep those writes in the parent's bytes (a parsed view saves
    through its parent).  The relocations are defined over the file's own
    bytes, so every reader (the lifter, a second pass, the report) goes
    through here: the patches recorded under :data:`PATCH_RECORD_KEY` that
    the bytes still hold are put back to the original bytes.  Problems with
    the record go to ``problems`` (else they are logged at warning level).

    The result is a :class:`relocs.ObjectData`: when the bytes may still hold
    a patch (the record is not readable, keeps malformed entries, misses
    patches, a recorded site changed, or this session left patches it could
    neither record nor write back), its ``doubt`` says why and
    :func:`relocs.join` leaves every value read from instruction bytes
    unresolved instead of showing it as a fact.
    """
    try:
        raw = getattr(bv, "parent_view", None) or bv
        length = int(getattr(raw, "length", 0) or len(raw))
        start = int(getattr(raw, "start", 0) or 0)
    except Exception as exc:  # a closing view or an API difference: say so instead of an internal error
        raise ParseError(f"the file could not be read: its size is not available ({_brief(exc)})") from exc
    if length > elf_records.MAX_INPUT:
        raise ParseError(f"the file is {length} bytes, more than the {elf_records.MAX_INPUT} bytes accepted")
    try:
        data = raw.read(start, length)
        data = None if data is None else bytes(data)
    except Exception as exc:
        raise ParseError(f"the file could not be read ({_brief(exc)})") from exc
    if data is None:
        raise ParseError("the file could not be read (the view returned no data)")
    if len(data) != length:
        raise ParseError(f"only {len(data)} of the file's {length} bytes could be read")
    notes = BoundedNotes()
    record = _patch_record(bv, notes)
    data, restored = relocs.restore_original(bytes(data), record, cancelled)
    notes.extend(restored)
    unrecorded = _unrecorded_patches(bv)
    if unrecorded and not relocs.bytes_doubt(data):
        data = relocs.ObjectData(data, f"at least {unrecorded} relocation patches an earlier pass could neither record "
                                       "nor write back stay in the view")
        notes.append(f"{data.doubt}; relocated values read from instruction bytes are left unresolved")
    if problems is not None:
        problems.extend(notes.freeze())
    elif notes.total:
        name = view_source(bv)
        log_capped(name, notes.items, notes.total, "problems with the record of applied relocation patches")
    return data


def _is_raw_dump(bv) -> bool:
    """Whether the file behind ``bv`` is larger than :func:`read_object_bytes` accepts and a raw instruction dump
    (its first bytes are not the ELF magic): it has no relocations, so its PC-relative targets are facts whatever
    its size.  Unreadable bytes are not a raw dump (the full read then says why the relocations are unknown)."""
    try:
        raw = view_attr(bv, "parent_view") or bv
        if int(view_attr(raw, "length", default=0) or 0) <= elf_records.MAX_INPUT:
            return False  # read in full below, which checks the magic itself
        start = int(view_attr(raw, "start", default=0) or 0)
        head = raw.read(start, 4)
        head = b"" if head is None else bytes(head)
    except Exception:  # an API difference or a closing view: the full read decides (and reports it)
        return False
    return len(head) == 4 and head != b"\x7fELF"


def _patch_record(bv, notes: BoundedNotes):
    """The record of relocation patches stored in ``bv`` (None when there is none); a failed read is noted and gives
    :data:`relocs.UNREADABLE_RECORD`, which no pass stores over (the record may still exist)."""
    query = view_attr(bv, "query_metadata")
    if query is None:
        return None
    try:
        return query(PATCH_RECORD_KEY)
    except KeyError:
        return None
    except Exception as exc:  # an API difference or a closing view: the bytes are read as they are
        notes.append(f"the record of applied relocation patches could not be read ({_brief(exc)}); the bytes are read "
                     "as they are, so relocations an earlier pass applied may be read again from patched bytes")
        return relocs.UNREADABLE_RECORD


class SectionMap:
    """Where each ELF section is mapped in the view (by name, else by file offset), cached.

    Each view lookup goes through :meth:`_lookup`, the one guard: a lookup that
    raises is kept in ``problems`` (bounded) and the next way is tried (the
    file offset after the name).  A section that no way could place because a
    lookup raised (not because it is unmapped) is in ``failed``: where it lies
    is unknown, so callers must not treat it as known-unmapped.
    """

    def __init__(self, bv, elf: elf_records.ElfFile, cancelled: Optional[Callable[[], bool]] = None) -> None:
        self.bv = bv
        self.elf = elf
        self._cache: Dict[int, Optional[int]] = {}
        self.problems = BoundedNotes()
        self.failed: set = set()
        names: Dict[str, int] = {}
        for section in polled(elf.sections, cancelled, "finding where the sections are mapped"):
            names[section.name] = names.get(section.name, 0) + 1
        self._unique = {name for name, count in names.items() if count == 1 and name}

    def __call__(self, index: Optional[int]) -> Optional[int]:
        if index is None:
            return None
        if index not in self._cache:
            self._cache[index] = self._find(index)
        return self._cache[index]

    def _lookup(self, section, what: str, action: Callable[[], object]) -> Tuple[Optional[int], bool]:
        """``(address or None, whether the lookup raised)``; a raising lookup is noted, never propagated."""
        try:
            found = action()
            return (None if found is None else int(found)), False
        except AnalysisCancelled:
            raise
        except Exception as exc:  # an API difference or a closing view
            self.problems.append(f"where {section.name!r} is mapped could not be read "
                                 f"({describe(exc)}) through its {what}")
            return None, True

    def _find(self, index: int) -> Optional[int]:
        section = self.elf.section(index)
        if section is None or index == 0:
            return None
        raised = False
        if section.name in self._unique:
            def by_name():
                found = self.bv.get_section_by_name(section.name)
                return None if found is None else found.start
            address, broke = self._lookup(section, "name", by_name)
            raised = raised or broke
            if address is not None:
                return address
        if section.has_file_data and section.size:
            address, broke = self._lookup(section, "file offset",
                                          lambda: self.bv.get_address_for_data_offset(section.offset))
            raised = raised or broke
            if address is not None:
                return address
        if raised:
            self.failed.add(index)
            self.problems.append(f"where {section.name!r} is mapped is unknown; it is treated as not mapped and its "
                                 "relocated values are not shown as facts")
        return None


@dataclass
class AnnotateOptions:
    apply_relocations: bool = True
    create_stubs: bool = True


@dataclass
class Annotation:
    source: str
    info: objfile.ObjectInfo
    sites: Tuple[relocs.RelocSite, ...]
    others: Tuple[Tuple[str, int], ...]
    summary: ApplySummary
    section_address: SectionMap
    #: The input's warnings and those of the relocation join (bounded; logged by the commands).
    warnings: Tuple[str, ...] = ()


def _poll(cancelled: Optional[Callable[[], bool]], where: str) -> None:
    poll(cancelled, 0, where)  # the callers poll once per bounded batch of view calls


class _Changes:
    """Runs each single change of an annotation pass (one symbol, comment, tag, stub, patch, ...).

    Every Binary Ninja call of the pass goes through :meth:`run`: when one
    raises, that change is recorded in ``summary.failed`` (and logged at
    warning level, the first ``MAX_LOGGED_FAILURES`` one by one) and skipped;
    the pass goes on with the next one.  Cancellation is not a failure: it
    propagates and the transaction undoes the pass.
    """

    def __init__(self, summary: ApplySummary, source: str) -> None:
        self.summary = summary
        self.source = source

    def run(self, where: str, what: str, action: Callable[[], object]) -> bool:
        try:
            action()
            return True
        except AnalysisCancelled:
            raise
        except Exception as exc:
            self.summary.fail(where, plain(f"{what}: {describe(exc, 300)}", 300))
            if self.summary.failed_total <= MAX_LOGGED_FAILURES:
                log("warn", f"{self.source}: {where}: {plain(what, 200)} failed ({_brief(exc)}); this change is "
                            "skipped")
            return False


def _read_only_data_sites(sites, cancelled: Optional[Callable[[], bool]] = None) -> int:
    return sum(1 for site in polled(sites, cancelled, "counting the read-only data references")
               if site.note == relocs.READ_ONLY_DATA_NOTE)


def annotate(bv, options: AnnotateOptions, apply: bool = True, cancelled: Optional[Callable[[], bool]] = None,
             progress: Optional[Callable[[str], None]] = None) -> Annotation:
    """Read the view's eBPF object and (with ``apply``) annotate the view as one undo step.

    A single change that Binary Ninja refuses (one comment, symbol, tag, stub,
    ...) is listed in ``summary.failed`` and skipped; the rest is applied.
    Cancellation, or a failure outside those single changes, undoes the whole
    pass; a cancelled pass raises :class:`AnalysisCancelled` carrying the
    annotation (``summary.cancelled`` set) as its ``annotation`` attribute.
    """
    def say(text: str) -> None:
        if progress is not None:
            progress(text)

    say("Reading the object")
    record_problems = BoundedNotes()
    data = read_object_bytes(bv, record_problems, cancelled)
    elf = elf_records.parse_elf(data, cancelled)
    say("Finding programs and maps")
    info = objfile.analyze(data, elf, cancelled)
    sites, others, warnings = relocs.join(data, elf, cancelled)
    warnings = record_problems.freeze() + tuple(warnings)
    summary = ApplySummary(report_only=not apply)
    summary.notes.extend(warnings)
    summary.notes.extend(_STATE.notes)
    read_only = _read_only_data_sites(sites, cancelled)
    if read_only:
        summary.notes.append(f"{read_only} LD_IMM64 references point at read-only data (.rodata): libbpf lets user "
                             "space set it before load (const volatile globals), so its bytes here are only the "
                             "compiled defaults; do not read them as run-time values")
    sections = SectionMap(bv, elf, cancelled)
    for section in polled(elf.sections, cancelled, "finding where the sections are mapped"):
        sections(section.index)  # resolve each mapping once (at most MAX_SECTIONS): a failed lookup is noted now
    source = view_source(bv)
    found = BoundedNotes(initial=info.warnings)
    found.extend(warnings)
    result = Annotation(source, info, sites, others, summary, sections, found.freeze())
    if not apply:
        _note_section_problems(sections, summary, source)
        return result
    try:
        _poll(cancelled, "preparing the changes")
        reserved = {imm & isa.MASK32 for imm, _count in info.stats(cancelled).kfunc_calls}
        slots = relocs.extern_slots(sites, reserved, cancelled)
        changes = _Changes(summary, source)
        say("Annotating the view")
        with bv.undoable_transaction():
            if options.create_stubs:
                _create_stubs(bv, info, slots, summary, cancelled, changes)
            if options.apply_relocations:
                _record_and_apply_patches(bv, data, elf, sites, sections, slots, summary, cancelled, changes)
            _create_functions(bv, info, sections, summary, cancelled, changes)
            _annotate_sites(bv, sites, sections, summary, cancelled, changes)
            _poll(cancelled, "finding the read-only data references")
            range_problems = BoundedNotes()
            ranges, unmapped = _mapped_ranges(relocs.read_only_ranges(sites, elf, cancelled, range_problems), sections,
                                              cancelled)
            for text in range_problems.freeze():
                summary.notes.append(text)
                log("warn", f"{source}: {text}")
            _mark_read_only_data(bv, ranges, summary, cancelled, changes, user=True)
            if unmapped:
                summary.notes.append(f"{unmapped} read-only data ranges lie in sections that are not mapped in the "
                                     "view; they were not marked volatile")
                log("warn", f"{source}: {summary.notes[-1]}")
            _note_section_problems(sections, summary, source)
            _poll(cancelled, "storing the report")
            stored = json_report(source, info, sites, others, summary, sections, cancelled)
            for text in stored["truncated"]:
                log("warn", f"{source}: the stored JSON report is cut: {text}")
            if not changes.run("metadata", f"storing the report under {METADATA_KEY}",
                               lambda: bv.store_metadata(METADATA_KEY, stored)):
                summary.notes.append(f"the report could not be stored in the view's metadata ({METADATA_KEY})")
                log("warn", f"{source}: {summary.notes[-1]}")
            if summary.failed_total:  # the stored report lists them too (changes.failed, changes.failed_total)
                summary.notes.append(f"Binary Ninja failed to make {summary.failed_total} changes; each was skipped "
                                     "and the rest was applied (see Failed changes)")
                log("warn", f"{source}: {summary.notes[-1]}")
    except AnalysisCancelled as exc:
        summary.cancelled = True
        exc.annotation = result  # type: ignore[attr-defined]
        raise
    forget_relocated_targets(bv)  # the pass added sections: the next lift reads the mapping again
    try:
        bv.update_analysis()
    except Exception as exc:  # the annotation is committed and kept: report it rather than fail the command
        summary.notes.append(f"the analysis update could not be started ({_brief(exc)}); run it from the UI")
        log("warn", f"{source}: {summary.notes[-1]}")
    return result


def _note_section_problems(sections: SectionMap, summary: ApplySummary, source: str) -> None:
    for text in sections.problems.freeze():
        summary.notes.append(text)
        log("warn", f"{source}: {text}")
    sections.problems = BoundedNotes()


def _platform_for(bv):
    name = view_attr(bv, "arch", "name")
    try:
        return _STATE.platforms.get(name) or view_attr(bv, "platform")
    except Exception:  # a view without a usable platform: Binary Ninja's default is used
        return None


def _stub_region(bv, start: int, slots: int, name: str, summary: ApplySummary, changes: "_Changes") -> bool:
    """Map the stub section ``name`` (unless it exists); False when Binary Ninja refused it (noted)."""
    def create() -> None:
        if bv.get_section_by_name(name) is not None:
            return
        length = slots * isa.INSN_SIZE
        bv.add_user_segment(start, length, 0, 0, bn.SegmentFlag.SegmentReadable)
        bv.add_user_section(name, start, length, bn.SectionSemantics.ExternalSectionSemantics)
        summary.notes.append(f"created the stub section {name} at {start:#x} ({slots} slots)")

    if changes.run(name, f"creating the stub section {name}", create):
        return True
    summary.notes.append(f"the stub section {name} could not be created; its stubs were not defined")
    log("warn", summary.notes[-1])
    return False


def _define_stub(bv, address: int, name: str, stub_type) -> bool:
    changed = False
    if _may_name(bv.get_symbol_at(address), name):
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.ExternalSymbol, address, name))
        changed = True
    if stub_type is not None:
        existing = bv.get_data_var_at(address)
        if existing is None or bool(view_attr(existing, "auto_discovered", default=False)):
            bv.define_user_data_var(address, stub_type)  # never over a type the user (or an earlier pass) set
            changed = True
    return changed


def _create_stubs(bv, info: objfile.ObjectInfo, slots: Dict[str, int], summary: ApplySummary,
                  cancelled: Optional[Callable[[], bool]] = None, changes: Optional["_Changes"] = None) -> None:
    changes = changes or _Changes(summary, "view")
    stats = info.stats(cancelled)
    convention = None
    platform = _platform_for(bv)
    if platform is not None:
        convention = view_attr(platform, "default_calling_convention")
    used = [helper_id for helper_id, _count in stats.helper_calls if isa.helper_address(helper_id) is not None]
    if used and _stub_region(bv, isa.HELPER_BASE, max(used) + 1, HELPER_SECTION, summary, changes):
        for index, helper_id in enumerate(used):
            if index % 256 == 0:
                _poll(cancelled, "creating helper stubs")
            found = helpers.helper(helper_id)
            name = found.name if found is not None else f"bpf_helper_{helper_id}"

            def define(helper_id=helper_id, found=found, name=name) -> None:
                stub_type = helper_type(helpers.parse_prototype(found.prototype), convention) if found else None
                if _define_stub(bv, isa.helper_address(helper_id), name, stub_type):
                    summary.helper_stubs += 1  # counted only when something was new

            changes.run(f"{isa.helper_address(helper_id):#x}", f"defining the helper stub {name}", define)
    kfunc_ids = sorted(set(slots.values()) | {imm & isa.MASK32 for imm, _count in stats.kfunc_calls})
    if not kfunc_ids:
        return
    if kfunc_ids[-1] - kfunc_ids[0] >= MAX_KFUNC_SPAN:
        summary.notes.append(f"kfunc IDs span {kfunc_ids[-1] - kfunc_ids[0] + 1} slots, more than "
                             f"{MAX_KFUNC_SPAN}: no kfunc stubs were created")
        log("warn", summary.notes[-1])
        return
    if not _stub_region(bv, isa.kfunc_address(kfunc_ids[0]), kfunc_ids[-1] - kfunc_ids[0] + 1, KFUNC_SECTION,
                        summary, changes):
        return
    names = {slot: name for name, slot in slots.items()}
    for index, kfunc_id in enumerate(kfunc_ids):
        if index % 256 == 0:
            _poll(cancelled, "creating kfunc stubs")
        name = names.get(kfunc_id, f"kfunc_{kfunc_id}")
        address = isa.kfunc_address(kfunc_id)
        def define_kfunc(address=address, name=name) -> None:
            if _define_stub(bv, address, name, None):
                summary.extern_stubs += 1  # counted only when something was new

        changes.run(f"{address:#x}", f"defining the kfunc stub {name}", define_kfunc)


class _AppliedPatches:
    """The patches a pass leaves in the view: ``entries`` (file offset, original, patched) for the record, and
    ``written`` (address, original) of those this pass wrote, to undo them if the record cannot be stored."""

    def __init__(self, elf: elf_records.ElfFile) -> None:
        self.elf = elf
        self.entries: List[Tuple[int, bytes, bytes]] = []
        self.written: List[Tuple[int, bytes]] = []

    def add(self, patch, address: int, written: bool) -> None:
        offset = relocs.patch_file_offset(self.elf, patch)
        if offset is not None:
            self.entries.append((offset, patch.original, patch.patched))
        if written:
            self.written.append((address, patch.original))


def _record_and_apply_patches(bv, data, elf: elf_records.ElfFile, sites, sections: "SectionMap",
                              slots: Dict[str, int], summary: ApplySummary, cancelled, changes: "_Changes") -> None:
    """Apply the relocation patches with the record of them stored FIRST.

    Binary Ninja may lift the view while the pass runs.  A lift that saw
    patched bytes without a record would read the patched values as
    relocation addends (clang's REL tables keep the addend in the
    instruction) and cache wrong targets, so the record of every planned patch
    is stored before the first byte is written.  Afterwards the record is
    stored again only when it differs from what the view holds (a patch was
    skipped); when that last store is refused, this pass's patches are written
    back (see :func:`_write_back_patches`)."""
    problems = BoundedNotes()
    previous = relocs.read_patch_record(_patch_record(bv, problems), cancelled)
    problems.extend(previous.notes)
    for text in problems.freeze():
        summary.notes.append(text)
        log("warn", f"{changes.source}: {text}")
    if not previous.writable:
        _keep_unreadable_record(data, elf, sites, sections, slots, summary, cancelled, changes)
        return
    _poll(cancelled, "planning the relocation patches")
    planned = _AppliedPatches(elf)
    for index, (patch, _site, _why) in enumerate(relocs.iter_patches(data, elf, sites, sections, slots, cancelled)):
        if index % 256 == 0:
            _poll(cancelled, "planning the relocation patches")
        if patch is not None:
            planned.add(patch, 0, written=False)
    recorded, dropped = _store_record(bv, previous, planned.entries, cancelled, changes)
    if not recorded:  # one more try before any write, so that a transient refusal leaves no unrecorded window
        recorded, dropped = _store_record(bv, previous, planned.entries, cancelled, changes)
    if not recorded:
        summary.notes.append("the record of the planned relocation patches could not be stored before they were "
                             "written; until the pass ends, a concurrent lift may read patched bytes (the patches are "
                             "written back below if the record still cannot be stored)")
        log("warn", f"{changes.source}: {summary.notes[-1]}")
    applied = _AppliedPatches(elf)
    _apply_patches(bv, relocs.iter_patches(data, elf, sites, sections, slots, cancelled), sections, summary, cancelled,
                   changes, applied)
    if not recorded or applied.entries != planned.entries:
        recorded, dropped = _store_record(bv, previous, applied.entries, cancelled, changes)
        if not recorded:
            _write_back_patches(bv, applied, summary, cancelled, changes, previous)
    if recorded and dropped:
        summary.notes.append(f"at least {dropped} applied relocation patches are not in the stored record (it holds "
                             f"at most {relocs.MAX_RECORDED_PATCHES}); the record says so, and later reads leave "
                             "relocated values taken from instruction bytes unresolved")
        log("warn", f"{changes.source}: {summary.notes[-1]}")


def _keep_unreadable_record(data, elf: elf_records.ElfFile, sites, sections: "SectionMap", slots: Dict[str, int],
                            summary: ApplySummary, cancelled, changes: "_Changes") -> None:
    """The stored record cannot be read (another version, a corrupt shape, a failed query): it is kept as it is
    (never replaced, :data:`relocs.RECORD_KEPT_NOTE`) and no patch is written, each planned one listed as skipped,
    so no patched byte is left without a record that describes it."""
    planned = 0
    for index, (patch, site, _why) in enumerate(relocs.iter_patches(data, elf, sites, sections, slots, cancelled)):
        if index % 256 == 0:
            _poll(cancelled, "planning the relocation patches")
        if patch is not None or site.note == relocs.UNTRUSTED_BYTES_NOTE:
            planned += 1
            summary.skip(f"{site.section_name}+{site.offset:#x}", "not applied: the stored record of applied "
                         "relocation patches is not readable and is kept")
    summary.notes.append(f"{relocs.RECORD_KEPT_NOTE} ({planned} patches not applied)")
    log("warn", f"{changes.source}: {summary.notes[-1]}")


def _store_record(bv, previous, entries, cancelled, changes: "_Changes") -> Tuple[bool, int]:
    """``(stored, dropped)``: store ``previous`` with ``entries`` merged in under :data:`PATCH_RECORD_KEY` (nothing
    to store counts as stored).  A refused store is a listed failure (through ``changes``)."""
    if not entries:
        return True, 0
    _poll(cancelled, "recording the applied relocations")
    record, dropped = relocs.merge_patch_record(previous, entries, cancelled)
    stored = changes.run("metadata", f"recording the applied relocations under {PATCH_RECORD_KEY}",
                         lambda: bv.store_metadata(PATCH_RECORD_KEY, record))
    return stored, dropped


def _write_back_patches(bv, applied: "_AppliedPatches", summary: ApplySummary, cancelled, changes: "_Changes",
                        previous=None) -> None:
    """The record could not be stored: write this pass's patches back to the original bytes (a later read would
    misjoin them), each through ``changes``."""
    undone = 0
    for index, (address, original) in enumerate(applied.written):
        if index % 256 == 0:
            _poll(cancelled, "undoing the relocation patches")
        if changes.run(f"{address:#x}", "writing back the original bytes",
                       lambda address=address, original=original: _write_back(bv, address, original)):
            undone += 1
    summary.patches_applied -= undone
    total = len(applied.written)
    text = (f"the applied relocations could not be recorded in the view's metadata; {undone} of the {total} "
            "patches this pass wrote were written back to the file's bytes, so that later passes and the lifter do "
            "not read patched values as relocation addends")
    if undone < total:
        text += (f"; at least {total - undone} stay patched, so later reads leave relocated values taken from "
                 "instruction bytes unresolved")
        _remember_unrecorded(bv, total - undone)  # this session's reads distrust the bytes even without a record
    summary.notes.append(text)
    log("warn", f"{changes.source}: {summary.notes[-1]}")
    if undone < total:
        _mark_record_incomplete(bv, previous, total - undone, changes)


def _mark_record_incomplete(bv, previous, unrecorded: int, changes: "_Changes") -> None:
    """Try once more to store ``previous`` marked ``incomplete`` (no entries), so that later sessions distrust the
    bytes too; a refusal is one more listed failure."""
    record, _dropped = relocs.merge_patch_record(previous, (), unrecorded=unrecorded)
    changes.run("metadata", f"marking the record under {PATCH_RECORD_KEY} incomplete",
                lambda: bv.store_metadata(PATCH_RECORD_KEY, record))


def _write_back(bv, address: int, original: bytes) -> None:
    if bv.write(address, original) != len(original):
        raise ValueError("the view refused the write")


def _apply_patches(bv, patches, sections: SectionMap, summary: ApplySummary, cancelled,
                   changes: Optional["_Changes"] = None, applied: Optional[_AppliedPatches] = None) -> None:
    """Write each patch (``patches`` may be :func:`relocs.iter_patches` items or plain :class:`relocs.Patch`
    records); a patch that cannot be read or written is skipped with the reason.  ``applied`` collects the
    patches the view holds afterwards."""
    changes = changes or _Changes(summary, "view")
    for index, item in enumerate(patches):
        if index % 256 == 0:
            _poll(cancelled, "applying relocations")
        patch, site, why = item if isinstance(item, tuple) else (item, item.site, "")
        if patch is None:
            summary.skip(f"{site.section_name}+{site.offset:#x}", why)
            continue
        where = f"{patch.site.section_name}+{patch.offset:#x}"
        changes.run(where, "applying the relocation", lambda patch=patch, where=where: _write_patch(
            bv, patch, sections, summary, where, applied))


def _write_patch(bv, patch, sections: SectionMap, summary: ApplySummary, where: str,
                 applied: Optional[_AppliedPatches] = None) -> None:
    base = sections(patch.section_index)
    if base is None:
        summary.skip(where, "the section is not mapped in the view")
        return
    address = base + patch.offset
    current = bytes(bv.read(address, len(patch.original)))
    if current == patch.patched:
        if applied is not None:
            applied.add(patch, address, written=False)
        return  # applied by an earlier run
    if current != patch.original:
        summary.skip(where, "the view's bytes differ from the file's (already changed)")
        return
    try:
        written = bv.write(address, patch.patched)
    except Exception as exc:  # e.g. Binary Ninja tracks its own relocation there
        summary.skip(where, f"not written: {describe(exc)}")
        return
    if written != len(patch.patched):
        summary.skip(where, "the view refused the write")
        return
    summary.patches_applied += 1
    if applied is not None:
        applied.add(patch, address, written=True)


def _ensure_tag_type(bv) -> None:
    if bv.get_tag_type(TAG_TYPE) is None:
        bv.create_tag_type(TAG_TYPE, TAG_ICON)


def _has_program_tag(bv, address: int) -> bool:
    """Whether a program tag is at ``address``.  A tag whose type name cannot be read may be one: that raises, so
    the change (one tag) is skipped and listed as failed, never duplicated."""
    for tag in bv.get_tags_at(address) or ():
        name = view_attr(tag, "type", "name")
        if name is None:
            raise ValueError("the type of a tag already there could not be read; no second tag is added")
        if name == TAG_TYPE:
            return True
    return False


def _create_functions(bv, info: objfile.ObjectInfo, sections: SectionMap, summary: ApplySummary,
                      cancelled, changes: Optional["_Changes"] = None) -> None:
    changes = changes or _Changes(summary, "view")
    platform = _platform_for(bv)
    failed = BoundedNotes(limit=MAX_NAMED_FAILURES)
    try:
        _create_program_functions(bv, info, sections, summary, cancelled, platform, failed, changes)
    finally:  # also when cancelled: the log says which functions Binary Ninja refused
        if failed.total:
            shown = ", ".join(failed.items) + (", ..." if failed.dropped else "")
            summary.notes.append(f"Binary Ninja did not create {failed.total} program functions ({shown})")
            log("warn", summary.notes[-1])


def _create_program_functions(bv, info: objfile.ObjectInfo, sections: SectionMap, summary: ApplySummary, cancelled,
                              platform, failed: BoundedNotes, changes: "_Changes") -> None:
    tag_type: List[Optional[bool]] = [None]  # None: not tried yet; then whether the tag type exists

    def create(address: int, name: str) -> None:
        if bv.get_function_at(address) is None:
            if bv.create_user_function(address, platform) is not None:
                summary.functions_created += 1
            else:
                failed.append(f"{plain(name, 80)} at {address:#x}")

    def rename(address: int, name: str, aliases=(), placeholder: bool = False) -> None:
        if _may_name(bv.get_symbol_at(address), name, aliases, placeholder):
            bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, address, name))
            summary.symbols_defined += 1

    def tag(address: int, program) -> None:
        if _has_program_tag(bv, address):
            return  # tagged by an earlier pass (or by the user): one tag per program
        bv.add_tag(address, TAG_TYPE, program_tag_text(program))  # labelled as the section name's defaults
        summary.tags_added += 1

    for index, program in enumerate(info.programs):
        if index % 64 == 0:
            _poll(cancelled, "creating functions")
        base = sections(program.section_index)
        if base is None:
            summary.skip(f"{program.section_name}+{program.offset:#x}",
                         f"program {program.name} is in a section that is not mapped")
            continue
        address = base + program.offset
        where = f"{address:#x}"
        changes.run(where, f"creating the function {plain(program.name, 80)}", lambda: create(address, program.name))
        changes.run(where, f"naming the function {plain(program.name, 80)}",
                    lambda: rename(address, program.name, program.aliases, program.placeholder))
        if program.kind != "program":
            continue
        if tag_type[0] is None:
            tag_type[0] = changes.run("tag type", f"creating the tag type {TAG_TYPE!r}", lambda: _ensure_tag_type(bv))
        if tag_type[0]:
            changes.run(where, f"tagging the program {plain(program.name, 80)}", lambda: tag(address, program))


def _annotate_sites(bv, sites, sections: SectionMap, summary: ApplySummary, cancelled,
                    changes: Optional["_Changes"] = None) -> None:
    changes = changes or _Changes(summary, "view")
    unmapped = 0

    def comment(address: int, text: str) -> None:
        existing = bv.get_comment_at(address) or ""
        if text not in existing:
            bv.set_comment_at(address, f"{existing}\n{text}" if existing else text)
            summary.comments += 1

    def reference(address: int, target: int) -> None:
        if target in set(bv.get_data_refs_from(address) or ()):
            return  # added by an earlier pass
        bv.add_user_data_ref(address, target)
        summary.data_refs += 1

    for index, site in enumerate(sites):
        if index % 256 == 0:
            _poll(cancelled, "annotating relocations")
        base = sections(site.section_index)
        if base is None:
            unmapped += 1
            continue
        address = base + site.offset
        where = f"{address:#x}"
        changes.run(where, "commenting the relocation", lambda: comment(address, site.comment))
        if site.kind in ("map", "data", "func_addr") and site.target_offset is not None:
            target_base = sections(site.target_section)
            if target_base is not None:  # a patched call is a code reference already
                target = target_base + site.target_offset
                changes.run(where, "adding the data reference", lambda: reference(address, target))
    if unmapped:
        summary.notes.append(f"{unmapped} relocation sites lie in sections that are not mapped in the view; no "
                             "comment or data reference was added for them")
        log("warn", summary.notes[-1])


# read-only data (const volatile globals)


def _mark_read_only_data(bv, ranges, summary: ApplySummary, cancelled, changes: "_Changes", user: bool) -> None:
    """Make each read-only ``(address, size)`` range volatile (:func:`bn_build.mark_read_only_ranges`, through
    ``changes``); what it left foldable or could not finish is noted and logged at warning level."""
    for text in mark_read_only_ranges(bv, ranges, summary, lambda where: _poll(cancelled, where), changes, user):
        summary.notes.append(text)
        log("warn", f"{changes.source}: {text}")


def mark_read_only_data_of_view(bv, cancelled: Optional[Callable[[], bool]] = None) -> ApplySummary:
    """Before any annotation: define analysis (auto) ``volatile`` data variables over the read-only globals the
    view's relocated ``LD_IMM64`` loads point at, so that their compiled defaults are not folded into the IL.

    Uses the relocated targets the lifter reads (one read of the file per
    view).  Problems are logged at warning level; nothing here is a user edit.
    """
    source = view_source(bv)
    summary = ApplySummary(report_only=False)
    targets = relocated_call_targets(bv, cancelled)
    ranges = tuple(getattr(targets, "read_only", ()) or ())
    _mark_read_only_data(bv, ranges, summary, cancelled, _Changes(summary, source), user=False)
    if summary.failed_total:
        log("warn", f"{source}: {summary.failed_total} read-only globals could not be marked volatile; Binary Ninja "
                    "may read their compiled defaults as constants")
    return summary
