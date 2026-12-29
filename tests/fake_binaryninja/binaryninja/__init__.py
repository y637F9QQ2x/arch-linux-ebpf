"""Offline stand-in for the parts of the Binary Ninja Python API used by this plugin (tests only).

Signatures follow the real API (checked against Binary Ninja 6.0's Python
sources by ``tests/test_api_conformance.py`` when an installation is present)
so that wrong argument lists fail here as they would in the product.

* ``Architecture`` keeps a registry by name (``Architecture["ebpf"]``,
  ``"ebpf" in Architecture``); ``register()`` refuses a second registration of
  a name, as the real one does.
* ``LowLevelILFunction`` records every expression as a nested tuple
  ``(method name, *operands)`` and every appended instruction, so tests can
  read (and the test interpreter can execute) exactly what the adapter built.
* ``BinaryView`` is a bytearray-backed view with sections, segments, symbols,
  functions, comments, tags, data references, metadata and an undo
  transaction that reverts on an exception.
* ``BinaryViewType["ELF"]`` records ``register_arch`` and platform calls.

Module-level lists record what the plugin did; ``reset()`` clears every piece
of shared state.
"""

from __future__ import annotations

import enum
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

FAKE = True

# enums (names and values of the public API)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


class TypeClass(enum.IntEnum):
    VoidTypeClass = 0
    BoolTypeClass = 1
    IntegerTypeClass = 2
    FloatTypeClass = 3
    StructureTypeClass = 4
    EnumerationTypeClass = 5
    PointerTypeClass = 6
    ArrayTypeClass = 7
    FunctionTypeClass = 8
    VarArgsTypeClass = 9
    ValueTypeClass = 10
    NamedTypeReferenceClass = 11
    WideCharTypeClass = 12
    FragmentTypeClass = 13


class NamedTypeReferenceClass(enum.IntEnum):
    UnknownNamedTypeClass = 0
    TypedefNamedTypeClass = 1
    ClassNamedTypeClass = 2
    StructNamedTypeClass = 3
    UnionNamedTypeClass = 4
    EnumNamedTypeClass = 5


class ReferenceType(enum.IntEnum):
    PointerReferenceType = 0
    ReferenceReferenceType = 1
    RValueReferenceType = 2
    NoReference = 3


class BranchType(enum.IntEnum):
    UnconditionalBranch = 0
    FalseBranch = 1
    TrueBranch = 2
    CallDestination = 3
    FunctionReturn = 4
    SystemCall = 5
    IndirectBranch = 6
    ExceptionBranch = 7
    UnresolvedBranch = 127
    UserDefinedBranch = 128


class ImplicitRegisterExtend(enum.IntEnum):
    NoExtend = 0
    ZeroExtendToFullWidth = 1
    SignExtendToFullWidth = 2


class InstructionTextTokenType(enum.IntEnum):
    TextToken = 0
    InstructionToken = 1
    OperandSeparatorToken = 2
    RegisterToken = 3
    IntegerToken = 4
    PossibleAddressToken = 5
    BeginMemoryOperandToken = 6
    EndMemoryOperandToken = 7
    FloatingPointToken = 8
    AnnotationToken = 9
    CodeRelativeAddressToken = 10
    ArgumentNameToken = 11
    KeywordToken = 19
    CodeSymbolToken = 64
    DataSymbolToken = 65


# shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False, "elf_view": True}
TASKS: List["BackgroundTask"] = []


def queue_response(function: str, value: Any) -> None:
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def reset() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    RESPONSES.clear()
    TASKS.clear()
    STATE["ui"] = False
    STATE["elf_view"] = True
    PluginCommand.reset()
    Settings.reset()
    Architecture._registry.clear()
    Platform.registered.clear()
    BinaryViewType.reset()


# logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")


# plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": "view", "name": name, "description": description, "action": action,
                               "is_valid": is_valid})


# settings


class Settings:
    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def get_bool(self, key: str, resource: Any = None) -> bool:
        props = self._schema[key]
        if props["type"] != "boolean":
            raise TypeError(f"{key} is not a boolean setting")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return bool(self._values[(key, scope)])
        return bool(props.get("default"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        if self._schema.get(key, {}).get("type") != "boolean":
            raise TypeError(f"{key} is not a boolean setting")
        self._values[(key, self._resource_id(resource))] = bool(value)
        return True


# background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        TASKS.append(self)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("this task was already started")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    return _answer("show_message_box", (title, text), MessageBoxButtonResult.OKButton)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


# types (a small structural model)


class Type:
    """An immutable type: ``kind`` is a TypeClass, ``parts`` its description."""

    def __init__(self, kind: TypeClass, width: int, **parts: Any) -> None:
        self.type_class = kind
        self.width = width
        self.parts = parts

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Type) and (self.type_class, self.width, self.parts) == \
            (other.type_class, other.width, other.parts)

    def __hash__(self) -> int:
        return hash((self.type_class, self.width, str(self)))

    @property
    def volatile(self) -> bool:
        return bool(self.parts.get("volatile", False))

    def mutable_copy(self) -> "TypeBuilder":
        return TypeBuilder(self)

    def immutable_copy(self) -> "Type":
        return self

    @staticmethod
    def array(type: "Type", count: int) -> "Type":
        if not isinstance(type, Type):
            raise TypeError("array needs a Type")
        if not isinstance(count, int) or count < 0:
            raise ValueError("array counts are non-negative integers")
        return Type(TypeClass.ArrayTypeClass, type.width * count, element=type, count=count)

    @staticmethod
    def void() -> "Type":
        return Type(TypeClass.VoidTypeClass, 0)

    @staticmethod
    def int(width: int, sign: Any = True, alternate_name: str = "") -> "Type":
        if not isinstance(width, int) or width < 0:
            raise ValueError("integer widths are non-negative integers")
        return Type(TypeClass.IntegerTypeClass, width, signed=bool(sign), name=alternate_name)

    @staticmethod
    def pointer_of_width(width: int, type: Any, const: Any = False, volatile: Any = False,
                         ref_type: ReferenceType = ReferenceType.PointerReferenceType) -> "Type":
        if not isinstance(type, Type):
            raise TypeError("pointer_of_width needs a Type")
        return Type(TypeClass.PointerTypeClass, width, target=type, const=bool(const))

    @staticmethod
    def named_type_reference(type_class: NamedTypeReferenceClass, name: Any, type_id: Optional[str] = None,
                             alignment: int = 1, width: int = 0, const: Any = False,
                             volatile: Any = False) -> "Type":
        if not isinstance(type_class, NamedTypeReferenceClass):
            raise ValueError("named_type_class must be a NamedTypeReferenceClass")
        return Type(TypeClass.NamedTypeReferenceClass, width, ntr=type_class, name=str(name))

    @staticmethod
    def function(ret: Any = None, params: Optional[Sequence[Any]] = None, calling_convention: Any = None,
                 variable_arguments: Any = False, stack_adjust: Any = 0) -> "Type":
        result = Type.void() if ret is None else ret
        if not isinstance(result, Type):
            raise TypeError("the return type must be a Type")
        names = []
        for param in params or []:
            if not isinstance(param, FunctionParameter):
                raise ValueError(f"unsupported parameter {param!r}")
            names.append((param.name, param.type))
        if calling_convention is not None and not isinstance(calling_convention, CallingConvention):
            raise TypeError("calling_convention must be a CallingConvention")
        return Type(TypeClass.FunctionTypeClass, 0, ret=result, params=tuple(names),
                    varargs=bool(variable_arguments), convention=calling_convention)

    def __str__(self) -> str:
        if self.parts.get("volatile"):
            parts = dict(self.parts)
            del parts["volatile"]
            return f"volatile {Type(self.type_class, self.width, **parts)}"
        kind = self.type_class
        if kind == TypeClass.ArrayTypeClass:
            return f"{self.parts['element']}[{self.parts['count']:#x}]"
        if kind == TypeClass.VoidTypeClass:
            return "void"
        if kind == TypeClass.IntegerTypeClass:
            return self.parts["name"] or f"{'' if self.parts['signed'] else 'u'}int{8 * self.width}_t"
        if kind == TypeClass.PointerTypeClass:
            return f"{self.parts['target']}*"
        if kind == TypeClass.NamedTypeReferenceClass:
            return f"struct {self.parts['name']}"
        params = ", ".join(f"{t} {n}" for n, t in self.parts["params"])
        if self.parts["varargs"]:
            params = params + ", ..." if params else "..."
        return f"{self.parts['ret']} ({params})"


class TypeBuilder:
    """The mutable copy of a :class:`Type` (only the ``volatile`` qualifier is modelled)."""

    def __init__(self, base: Type) -> None:
        self._base = base
        self.volatile = base.volatile

    def immutable_copy(self) -> Type:
        parts = dict(self._base.parts)
        parts.pop("volatile", None)
        if self.volatile:
            parts["volatile"] = True
        return Type(self._base.type_class, self._base.width, **parts)


class FunctionParameter:
    def __init__(self, type: Any, name: str = "", location: Any = None, source: Any = None) -> None:
        if not isinstance(type, Type):
            raise TypeError("FunctionParameter needs a Type")
        if not isinstance(name, str):
            raise TypeError("parameter names are strings")
        self.type = type
        self.name = name


# architecture API


@dataclass(frozen=True)
class RegisterInfo:
    full_width_reg: str
    size: int
    offset: int = 0
    extend: ImplicitRegisterExtend = ImplicitRegisterExtend.NoExtend
    index: Optional[int] = None


@dataclass
class InstructionBranch:
    type: BranchType
    target: int
    arch: Optional["Architecture"]


@dataclass
class InstructionInfo:
    length: int = 0
    arch_transition_by_target_addr: bool = False
    branch_delay: int = 0
    branches: List[InstructionBranch] = field(default_factory=list)

    def add_branch(self, branch_type: BranchType, target: int = 0, arch: Optional["Architecture"] = None) -> None:
        if not isinstance(branch_type, BranchType):
            raise TypeError("branch_type must be a BranchType")
        if not isinstance(target, int) or not 0 <= target < 1 << 64:
            raise ValueError("branch targets are unsigned 64-bit integers")
        self.branches.append(InstructionBranch(branch_type, target, arch))


@dataclass
class InstructionTextToken:
    type: Any
    text: str
    value: int = 0
    size: int = 0
    operand: int = 0xFFFFFFFF

    def __post_init__(self) -> None:
        if not isinstance(self.type, InstructionTextTokenType):
            raise TypeError("token types are InstructionTextTokenType values")
        if not isinstance(self.text, str):
            raise TypeError("token text is a string")
        if not isinstance(self.value, int) or not 0 <= self.value < 1 << 64:
            raise ValueError("token values are unsigned 64-bit integers")


class _ArchitectureMetaClass(type):
    def __getitem__(cls, name: str) -> "Architecture":
        if name not in Architecture._registry:
            raise KeyError(f"no architecture named {name!r}")
        return Architecture._registry[name]

    def __contains__(cls, name: object) -> bool:
        return isinstance(name, str) and name in Architecture._registry

    def __iter__(cls) -> Iterator["Architecture"]:
        return iter(list(Architecture._registry.values()))


class Architecture(metaclass=_ArchitectureMetaClass):
    _registry: Dict[str, "Architecture"] = {}
    name: Optional[str] = None
    endianness = Endianness.LittleEndian
    address_size = 8
    default_int_size = 4
    instr_alignment = 1
    max_instr_length = 16
    opcode_display_length = 8
    regs: Dict[str, RegisterInfo] = {}
    stack_pointer: Optional[str] = None
    link_reg: Optional[str] = None
    flags: List[str] = []
    flag_write_types: List[str] = []

    def __init__(self) -> None:
        self.calling_conventions_registered: List["CallingConvention"] = []
        self._default_cc: Optional["CallingConvention"] = None
        for name, info in self.regs.items():
            if info.full_width_reg not in self.regs:
                raise ValueError(f"register {name} names an unknown full-width register")

    @classmethod
    def register(cls) -> "Architecture":
        if cls.name is None:
            raise ValueError("the architecture class has no name")
        if cls.name in Architecture._registry:
            raise ValueError(f"an architecture named {cls.name!r} exists already")
        arch = cls()
        Architecture._registry[cls.name] = arch
        return arch

    def register_calling_convention(self, cc: "CallingConvention") -> None:
        self.calling_conventions_registered.append(cc)

    @property
    def default_calling_convention(self) -> Optional["CallingConvention"]:
        return self._default_cc

    @default_calling_convention.setter
    def default_calling_convention(self, cc: "CallingConvention") -> None:
        if cc not in self.calling_conventions_registered:
            raise ValueError("register the calling convention first")
        self._default_cc = cc

    def get_instruction_info(self, data: bytes, addr: int) -> Optional[InstructionInfo]:
        raise NotImplementedError

    def get_instruction_text(self, data: bytes, addr: int) -> Optional[Tuple[List[InstructionTextToken], int]]:
        raise NotImplementedError

    def get_instruction_low_level_il(self, data: bytes, addr: int, il: "LowLevelILFunction") -> Optional[int]:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class CallingConvention:
    name: Optional[str] = None
    caller_saved_regs: List[str] = []
    callee_saved_regs: List[str] = []
    int_arg_regs: List[str] = []
    int_return_reg: Optional[str] = None
    eligible_for_heuristics = True

    def __init__(self, arch: Optional[Architecture] = None, name: Optional[str] = None, confidence: int = 255,
                 handle: Any = None) -> None:
        if arch is None or name is None:
            raise ValueError("a calling convention needs an architecture and a name")
        for reg in list(self.int_arg_regs) + list(self.caller_saved_regs) + list(self.callee_saved_regs) + \
                ([self.int_return_reg] if self.int_return_reg else []):
            if reg not in arch.regs:
                raise ValueError(f"calling convention register {reg} is not a register of {arch.name}")
        self.arch = arch
        self.name = name


class Platform:
    registered: List[Tuple[str, "Platform"]] = []
    name: Optional[str] = None

    def __init__(self, arch: Optional[Architecture] = None, handle: Any = None) -> None:
        if arch is None:
            raise ValueError("a platform needs an architecture")
        assert self.__class__.name is not None, "a platform subclass needs a name"
        self.arch = arch
        self.calling_conventions: List[CallingConvention] = []
        self._default_cc: Optional[CallingConvention] = None

    def register(self, os: str) -> None:
        Platform.registered.append((os, self))

    def register_calling_convention(self, cc: CallingConvention) -> None:
        self.calling_conventions.append(cc)

    @property
    def default_calling_convention(self) -> Optional[CallingConvention]:
        return self._default_cc

    @default_calling_convention.setter
    def default_calling_convention(self, value: CallingConvention) -> None:
        self._default_cc = value


class _BinaryViewTypeMetaclass(type):
    def __getitem__(cls, value: str) -> "BinaryViewType":
        if value != "ELF" or not STATE["elf_view"]:
            raise KeyError(f"no view type named {value!r}")
        return BinaryViewType.elf


class BinaryViewType(metaclass=_BinaryViewTypeMetaclass):
    elf: "BinaryViewType"
    #: Callbacks registered with add_binaryview_finalized_event (tests call them as Binary Ninja would).
    finalized_events: List[Callable[["BinaryView"], None]] = []

    def __init__(self, name: str) -> None:
        self.name = name
        self.arch_registrations: List[tuple] = []
        self.default_platforms: List[tuple] = []

    @classmethod
    def reset(cls) -> None:
        cls.elf = BinaryViewType("ELF")
        cls.finalized_events = []

    @staticmethod
    def add_binaryview_finalized_event(callback: Callable[["BinaryView"], None]) -> None:
        if not callable(callback):
            raise TypeError("the callback must be callable")
        BinaryViewType.finalized_events.append(callback)

    def register_arch(self, ident: int, endian: Endianness, arch: Architecture) -> None:
        if not isinstance(endian, Endianness) or not isinstance(arch, Architecture):
            raise TypeError("register_arch needs (int, Endianness, Architecture)")
        self.arch_registrations.append((ident, endian, arch))

    def register_default_platform(self, arch: Architecture, plat: Platform) -> None:
        self.default_platforms.append((arch, plat))


BinaryViewType.reset()


# low level IL


class LowLevelILLabel:
    _next = [0]

    def __init__(self, handle: Any = None) -> None:
        LowLevelILLabel._next[0] += 1
        self.id = LowLevelILLabel._next[0]

    def __repr__(self) -> str:
        return f"<label {self.id}>"


def _need(value: Any, what: str) -> None:
    if not isinstance(value, tuple):
        raise TypeError(f"{what} must be an expression")


def _sized(size: Any) -> None:
    if size not in (1, 2, 4, 8, 16):
        raise ValueError(f"bad expression size {size!r}")


class LowLevelILFunction:
    """Records expressions as ``(method, *operands)`` tuples; ``instructions`` holds what was appended."""

    def __init__(self, arch: Optional[Architecture] = None, source_func: Any = None, handle: Any = None) -> None:
        self.arch = arch
        self.source_function = source_func
        self.instructions: List[tuple] = []
        self.address_labels: Dict[int, LowLevelILLabel] = {}

    def _reg_name(self, reg: Any) -> Any:
        if isinstance(reg, int):
            if not reg & 0x8000_0000:
                raise ValueError("integer registers must be LLIL temporaries")
            return reg
        if self.arch is not None and reg not in self.arch.regs:
            raise ValueError(f"unknown register {reg!r}")
        return reg

    def append(self, expr: tuple) -> int:
        _need(expr, "append")
        self.instructions.append(expr)
        return len(self.instructions) - 1

    def nop(self, loc: Any = None) -> tuple:
        return ("nop",)

    def set_reg(self, size: int, reg: Any, value: tuple, flags: Any = None, loc: Any = None) -> tuple:
        _sized(size)
        _need(value, "set_reg value")
        return ("set_reg", size, self._reg_name(reg), value)

    def reg(self, size: int, reg: Any, loc: Any = None) -> tuple:
        _sized(size)
        return ("reg", size, self._reg_name(reg))

    def const(self, size: int, value: int, loc: Any = None) -> tuple:
        _sized(size)
        if not isinstance(value, int) or not 0 <= value < 1 << (8 * size):
            raise ValueError(f"constant {value!r} does not fit {size} bytes")
        return ("const", size, value)

    def const_pointer(self, size: int, value: int, loc: Any = None) -> tuple:
        _sized(size)
        if not isinstance(value, int) or not 0 <= value < 1 << (8 * size):
            raise ValueError(f"pointer {value!r} does not fit {size} bytes")
        return ("const_pointer", size, value)

    def load(self, size: int, addr: tuple, flags: Any = None, loc: Any = None) -> tuple:
        _sized(size)
        _need(addr, "load address")
        return ("load", size, addr)

    def store(self, size: int, addr: tuple, value: tuple, flags: Any = None, loc: Any = None) -> tuple:
        _sized(size)
        _need(addr, "store address")
        _need(value, "store value")
        return ("store", size, addr, value)

    def _binary(name: str):  # noqa: N805 - a factory used while the class body runs
        def method(self, size: int, a: tuple, b: tuple, flags: Any = None, loc: Any = None) -> tuple:
            _sized(size)
            _need(a, name)
            _need(b, name)
            return (name, size, a, b)
        method.__name__ = name
        return method

    add = _binary("add")
    sub = _binary("sub")
    mult = _binary("mult")
    div_unsigned = _binary("div_unsigned")
    div_signed = _binary("div_signed")
    mod_unsigned = _binary("mod_unsigned")
    mod_signed = _binary("mod_signed")
    and_expr = _binary("and_expr")
    or_expr = _binary("or_expr")
    xor_expr = _binary("xor_expr")
    shift_left = _binary("shift_left")
    logical_shift_right = _binary("logical_shift_right")
    arith_shift_right = _binary("arith_shift_right")

    def _compare(name: str):  # noqa: N805
        def method(self, size: int, a: tuple, b: tuple, loc: Any = None) -> tuple:
            _sized(size)
            _need(a, name)
            _need(b, name)
            return (name, size, a, b)
        method.__name__ = name
        return method

    compare_equal = _compare("compare_equal")
    compare_not_equal = _compare("compare_not_equal")
    compare_signed_less_than = _compare("compare_signed_less_than")
    compare_unsigned_less_than = _compare("compare_unsigned_less_than")
    compare_signed_less_equal = _compare("compare_signed_less_equal")
    compare_unsigned_less_equal = _compare("compare_unsigned_less_equal")
    compare_signed_greater_equal = _compare("compare_signed_greater_equal")
    compare_unsigned_greater_equal = _compare("compare_unsigned_greater_equal")
    compare_signed_greater_than = _compare("compare_signed_greater_than")
    compare_unsigned_greater_than = _compare("compare_unsigned_greater_than")

    def _unary(name: str):  # noqa: N805
        def method(self, size: int, value: tuple, flags: Any = None, loc: Any = None) -> tuple:
            _sized(size)
            _need(value, name)
            return (name, size, value)
        method.__name__ = name
        return method

    neg_expr = _unary("neg_expr")
    sign_extend = _unary("sign_extend")
    zero_extend = _unary("zero_extend")
    low_part = _unary("low_part")

    del _binary, _compare, _unary

    def jump(self, dest: tuple, loc: Any = None) -> tuple:
        _need(dest, "jump")
        return ("jump", dest)

    def call(self, dest: tuple, loc: Any = None) -> tuple:
        _need(dest, "call")
        return ("call", dest)

    def ret(self, dest: tuple, loc: Any = None) -> tuple:
        _need(dest, "ret")
        return ("ret", dest)

    def undefined(self, loc: Any = None) -> tuple:
        return ("undefined",)

    def unimplemented(self, loc: Any = None) -> tuple:
        return ("unimplemented",)

    def goto(self, label: LowLevelILLabel, loc: Any = None) -> tuple:
        if not isinstance(label, LowLevelILLabel):
            raise TypeError("goto needs a LowLevelILLabel")
        return ("goto", label)

    def if_expr(self, operand: tuple, t: LowLevelILLabel, f: LowLevelILLabel, loc: Any = None) -> tuple:
        _need(operand, "if_expr")
        if not isinstance(t, LowLevelILLabel) or not isinstance(f, LowLevelILLabel):
            raise TypeError("if_expr needs two LowLevelILLabels")
        return ("if", operand, t, f)

    def mark_label(self, label: LowLevelILLabel) -> None:
        if not isinstance(label, LowLevelILLabel):
            raise TypeError("mark_label needs a LowLevelILLabel")
        self.instructions.append(("label", label))

    def add_label_for_address(self, arch: Architecture, addr: int) -> None:
        self.address_labels.setdefault(addr, LowLevelILLabel())

    def get_label_for_address(self, arch: Architecture, addr: int) -> Optional[LowLevelILLabel]:
        return self.address_labels.get(addr)


# views


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.auto = auto

    @property
    def name(self) -> str:
        return self.raw_name


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        if not isinstance(addr, int) or not 0 <= addr < 1 << 64:
            raise OverflowError("symbol addresses are unsigned 64-bit integers")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


class Segment:
    def __init__(self, start: int, length: int, data_offset: int, data_length: int, flags: int) -> None:
        self.start = start
        self.length = length
        self.data_offset = data_offset
        self.data_length = data_length
        self.flags = int(flags)

    @property
    def end(self) -> int:
        return self.start + self.length


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.semantics = semantics

    @property
    def end(self) -> int:
        return self.start + self.length


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self.session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1


class Function:
    def __init__(self, view: "BinaryView", start: int, platform: Any = None) -> None:
        self.view = view
        self.start = start
        self.platform = platform

    @property
    def name(self) -> str:
        symbol = self.view.get_symbol_at(self.start)
        return symbol.name if symbol is not None else f"sub_{self.start:x}"


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


class Tag:
    def __init__(self, tag_type: TagType, data: str) -> None:
        self._type = tag_type
        self._data = data

    @property
    def type(self) -> TagType:
        return self._type

    @property
    def data(self) -> str:
        return self._data


class CoreDataVariable:
    def __init__(self, address: int, type: "Type", auto_discovered: bool) -> None:
        self._address = address
        self._type = type
        self._auto_discovered = auto_discovered

    @property
    def type(self) -> "Type":
        return self._type

    @property
    def address(self) -> int:
        return self._address

    @property
    def auto_discovered(self) -> bool:
        return self._auto_discovered


class DataVariable(CoreDataVariable):
    def __init__(self, view: "BinaryView", address: int, type: "Type", auto_discovered: bool) -> None:
        super().__init__(address, type, auto_discovered)
        self.view = view


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, (str, bytes, int, float, bool, list, tuple, dict)):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, int) and not isinstance(value, bool) and not -(1 << 63) <= value < (1 << 64):
        raise ValueError("integer metadata must fit in 64 bits")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


class BinaryView:
    """A view with ``sections`` placed at given addresses over a raw parent holding the file bytes.

    ``mapping`` lists ``(view address, file offset, length)`` ranges: reads
    and writes at those addresses go to the view's copy of the file bytes.
    Whether Binary Ninja's own writes to a parsed view reach its raw parent is
    not settled here (a parsed view saves through its parent, so they may):
    ``tests/views.py`` builds both models, a parent with its own copy and a
    parent sharing the view's bytes (``share_bytes``), and the tests run the
    annotation pass under both.
    """

    def __init__(self, data: bytes = b"", *, arch: Optional[Architecture] = None, platform: Any = None,
                 sections: Sequence[Section] = (), mapping: Sequence[Tuple[int, int, int]] = (),
                 view_type: str = "ELF", filename: str = "sample.o", parent_view: Optional["BinaryView"] = None,
                 start: int = 0) -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch
        self.platform = platform
        self.view_type = view_type
        self.file = FileMetadata(filename)
        self.parent_view = parent_view
        self._sections: Dict[str, Section] = {s.name: s for s in sections}
        self._mapping = list(mapping) if mapping else ([(start, 0, len(data))] if data else [])
        self._segments: List[Segment] = []
        self._memory: Dict[int, int] = {}
        self._functions: Dict[int, Function] = {}
        self._symbols: Dict[int, CoreSymbol] = {}
        self.data_vars: Dict[int, Type] = {}
        self.auto_data_vars: set = set()
        self.comments: Dict[int, str] = {}
        self.tag_types: Dict[str, TagType] = {}
        self.tags: List[tuple] = []
        self.data_refs: List[tuple] = []
        self._metadata: Dict[str, Any] = {}
        self.undo_groups = 0
        self.reverted = 0
        self.analysis_updates = 0
        self.writes: List[tuple] = []
        self.analysis_aborted = False  # what the analysis_is_aborted property returns
        self.write_hook: Optional[Callable[[int, bytes], None]] = None
        self.function_hook: Optional[Callable[[int], None]] = None

    @property
    def analysis_is_aborted(self) -> bool:
        return bool(self.analysis_aborted)

    # -- geometry and bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def length(self) -> int:
        return len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def _offset(self, addr: int) -> Optional[int]:
        for start, offset, length in self._mapping:
            if start <= addr < start + length:
                return offset + addr - start
        return None

    def read(self, addr: int, length: int) -> bytes:
        if not isinstance(addr, int) or not isinstance(length, int) or length < 0:
            raise TypeError("read needs an address and a length")
        out = bytearray()
        for position in range(addr, addr + length):
            offset = self._offset(position)
            if offset is not None and offset < len(self._data):
                out.append(self._data[offset])
            elif any(s.start <= position < s.end for s in self._segments):
                out.append(self._memory.get(position, 0))
            else:
                break
        return bytes(out)

    def write(self, addr: int, data: bytes, except_on_relocation: bool = True) -> int:
        if self.write_hook is not None:
            self.write_hook(addr, bytes(data))
        written = 0
        for index, value in enumerate(bytes(data)):
            offset = self._offset(addr + index)
            if offset is None or offset >= len(self._data):
                break
            self._data[offset] = value
            written += 1
        self.writes.append((addr, bytes(data[:written])))
        return written

    def share_bytes(self, other: "BinaryView") -> None:
        """Make this view read and write ``other``'s bytes (a raw parent that sees its child's writes)."""
        self._data = other._data

    def get_address_for_data_offset(self, offset: int) -> Optional[int]:
        for start, file_offset, length in self._mapping:
            if file_offset <= offset < file_offset + length:
                return start + offset - file_offset
        return None

    @property
    def sections(self) -> Dict[str, Section]:
        return dict(self._sections)

    def get_section_by_name(self, name: str) -> Optional[Section]:
        return self._sections.get(name)

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    def add_user_segment(self, start: int, length: int, data_offset: int, data_length: int,
                         flags: SegmentFlag) -> None:
        if not all(isinstance(v, int) for v in (start, length, data_offset, data_length)) or length <= 0:
            raise ValueError("segment geometry must be integers with a positive length")
        self._segments.append(Segment(start, length, data_offset, data_length, flags))

    def add_user_section(self, name: str, start: int, length: int,
                         semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics, type: str = "",
                         align: int = 1, entry_size: int = 1, linked_section: str = "", info_section: str = "",
                         info_data: int = 0) -> None:
        self._sections[name] = Section(name, start, length, semantics)

    # -- functions and symbols
    def get_function_at(self, addr: int, plat: Any = None) -> Optional[Function]:
        return self._functions.get(addr)

    def create_user_function(self, addr: int, plat: Any = None) -> Optional[Function]:
        if self.function_hook is not None:
            self.function_hook(addr)
        if self._offset(addr) is None:
            return None
        function = Function(self, addr, plat)
        self._functions[addr] = function
        return function

    @property
    def functions(self) -> List[Function]:
        return [self._functions[a] for a in sorted(self._functions)]

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return self._symbols.get(addr)

    def define_user_symbol(self, sym: CoreSymbol) -> None:
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._symbols[sym.address] = sym

    def define_auto_symbol_for_test(self, sym_type: SymbolType, addr: int, name: str) -> None:
        """Test helper (not part of the real API): a symbol from the loader."""
        self._symbols[addr] = CoreSymbol(sym_type, addr, name, auto=True)

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Any:
        if not isinstance(var_type, Type):
            raise TypeError("define_user_data_var needs a Type")
        self.data_vars[addr] = var_type
        self.auto_data_vars.discard(addr)
        return var_type

    def define_data_var(self, addr: int, var_type: Any, name: Any = None) -> None:
        """A data variable that is not the user's (as the loader or analysis would define it)."""
        if not isinstance(var_type, Type):
            raise TypeError("define_data_var needs a Type")
        self.data_vars[addr] = var_type
        self.auto_data_vars.add(addr)

    def define_auto_data_var_for_test(self, addr: int, var_type: Any) -> None:
        """Test helper (not part of the real API): a data variable found by analysis."""
        self.data_vars[addr] = var_type
        self.auto_data_vars.add(addr)

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        if addr not in self.data_vars:
            return None
        return DataVariable(self, addr, self.data_vars[addr], addr in self.auto_data_vars)

    def get_previous_data_var_before(self, addr: int) -> Optional[DataVariable]:
        """The data variable with the highest start below ``addr`` (as Binary Ninja's), whether or not it covers it."""
        starts = [start for start in self.data_vars if start < addr]
        if not starts:
            return None
        start = max(starts)
        return DataVariable(self, start, self.data_vars[start], start in self.auto_data_vars)

    def get_next_data_var_after(self, addr: int) -> Optional[DataVariable]:
        """The data variable with the lowest start above ``addr`` (as Binary Ninja's)."""
        starts = [start for start in self.data_vars if start > addr]
        if not starts:
            return None
        start = min(starts)
        return DataVariable(self, start, self.data_vars[start], start in self.auto_data_vars)

    # -- comments, tags, references
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if not isinstance(comment, str):
            raise TypeError("comments are strings")
        self.comments[addr] = comment

    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self.tag_types.get(name)

    def create_tag_type(self, name: str, icon: str) -> TagType:
        self.tag_types[name] = TagType(name, icon)
        return self.tag_types[name]

    def add_tag(self, addr: int, tag_type_name: str, data: str, user: bool = True) -> None:
        if tag_type_name not in self.tag_types:
            raise ValueError(f"no tag type {tag_type_name!r}")
        self.tags.append((addr, tag_type_name, data))

    def get_tags_at(self, addr: int, auto: Optional[bool] = None) -> List[Tag]:
        return [Tag(self.tag_types[name], data) for at, name, data in self.tags if at == addr]

    def add_user_data_ref(self, from_addr: int, to_addr: int) -> None:
        self.data_refs.append((from_addr, to_addr))

    def get_data_refs_from(self, addr: int, length: Optional[int] = None) -> Iterator[int]:
        end = addr + (1 if length is None else length)
        for source, target in list(self.data_refs):
            if addr <= source < end:
                yield target

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(md))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    def _snapshot(self) -> tuple:
        return (bytes(self._data), list(self._segments), dict(self._sections), dict(self._functions),
                dict(self._symbols), dict(self.data_vars), dict(self.comments), list(self.tags),
                list(self.data_refs), dict(self._metadata), dict(self.tag_types), set(self.auto_data_vars))

    def _restore(self, snap: tuple) -> None:
        (data, self._segments, self._sections, self._functions, self._symbols, self.data_vars, self.comments,
         self.tags, self.data_refs, self._metadata, self.tag_types, self.auto_data_vars) = snap
        self._data[:] = data  # in place: a parent sharing these bytes sees the undo too
        self.reverted += 1

    @contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        self.undo_groups += 1
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise

    def update_analysis(self) -> None:
        self.analysis_updates += 1

    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))
