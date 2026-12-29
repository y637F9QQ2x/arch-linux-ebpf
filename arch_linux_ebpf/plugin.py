"""Plugin registration (architectures, settings, commands) and the command implementations.

The architectures are registered when the plugin loads.  Both commands run as
cancellable background tasks, one at a time per view; the changes of one
annotation pass are a single undo step.
"""

from __future__ import annotations

import functools
import json
import threading
import traceback
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Set, Tuple, Union

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import AnalysisCancelled, BoundedNotes, ParseError, polled
from .core.report import Completeness, bounded_text, count_text, describe, markdown_report, plain, plaintext_of

__all__ = ["AnnotateTask", "COMMANDS", "MENU", "Options", "SETTINGS", "SETTINGS_GROUP", "annotate_command",
           "register", "report_command"]

MENU = "Linux eBPF Architecture"
SETTINGS_GROUP = "arch_linux_ebpf"
MAX_MESSAGE = 2000
#: Notes about the input (caps reached, unreadable tables) also written to the log at warning level.
MAX_LOGGED_NOTES = 20

_REGISTERED = False
#: Attribute of the ``binaryninja`` module naming the package of the copy of this plugin that registered the
#: commands.  ``_REGISTERED`` only covers one module instance; Binary Ninja (or a script) may import the plugin
#: under a second package name, and that copy must not register every command again.
PROCESS_MARKER = "_arch_linux_ebpf_registered_by"
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("applyRelocations", {
        "title": "Apply relocations",
        "type": "boolean",
        "default": True,
        "description": ("When annotating a relocatable object, write the relocated values into the view: LD_IMM64 "
                        "map, global-data and function references get the target's address (a BPF_PSEUDO_FUNC "
                        "reference the offset that reaches it), sub-program calls the offset that "
                        "reaches their target, and calls to extern kernel functions the kfunc form with the slot of a "
                        "named stub. The original bytes are kept in the file and the change is one undo step."),
    }),
    ("createStubs", {
        "title": "Create helper and kfunc stubs",
        "type": "boolean",
        "default": True,
        "description": ("Map an external section with one named, typed stub per helper (and per extern kernel "
                        "function) the code calls, so that calls show the helper's name and prototype."),
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Show a Markdown report after annotating.",
        "ignore": ["SettingsProjectScope", "SettingsResourceScope"],
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    apply_relocations: bool = True
    create_stubs: bool = True
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read_bool(name: str) -> bool:
            try:
                if not settings.contains(_key(name)):
                    return bool(_DEFAULTS[name])
                return bool(settings.get_bool(_key(name), bv))
            except Exception:  # API differences: fall back to the default
                return bool(_DEFAULTS[name])

        return cls(apply_relocations=read_bool("applyRelocations"), create_stubs=read_bool("createStubs"),
                   show_report=read_bool("showReport"))


def _file_name(bv) -> str:
    text = adapter.view_source(bv)
    return text.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


def _view_key(bv) -> object:
    session = adapter.view_attr(bv, "file", "session_id")
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _launch(bv, make: Union["AnnotateTask", Callable[[], "AnnotateTask"]], quiet: bool = False):
    """Start a task unless another task of this plugin runs on ``bv`` (the task is created only once it can run).

    Every task of the plugin on a view (the commands and the open-time read-only pass) goes through this one
    guard, so no two of them change the same view at once.  ``quiet`` (the open-time pass, started from a
    notification callback): a busy view is only logged, with no message box."""
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        if isinstance(make, bn.BackgroundTaskThread):
            make.finish()
        if quiet:
            adapter.log("warn", f"{_file_name(bv)}: another {MENU} task runs on this view; the read-only globals are "
                                "not marked volatile now (Annotate eBPF Object marks them)")
            return None
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    task = None
    try:
        task = make if isinstance(make, bn.BackgroundTaskThread) else make()
        task.guard = key
        task.start()
    except Exception:
        if task is not None:
            task.finish()
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        raise
    return task


def _log_capped(name: str, lines: Sequence[str], total: int, what: str) -> None:
    """Log the first ``MAX_LOGGED_NOTES`` of ``lines`` at warning level, then how many of ``total`` were not."""
    adapter.log_capped(name, (plain(line, MAX_MESSAGE) for line in lines), total, what, MAX_LOGGED_NOTES)


class AnnotateTask(bn.BackgroundTaskThread):
    """Read the view's eBPF object, annotate the view (``apply``) or only report, and show the report."""

    def __init__(self, bv, apply: bool = True, options: Optional[Options] = None) -> None:
        super().__init__(f"{MENU}: {'annotating' if apply else 'reading'} the eBPF object", True)
        self.bv = bv
        self.apply = apply
        self.options = options or Options.from_settings(bv)
        self.guard: Optional[object] = None
        self.completed = False
        self.error: Optional[str] = None
        self.result: Optional[adapter.Annotation] = None

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled as exc:
            done = "the changes made so far were undone" if self.apply else "the view was not changed"
            adapter.log("warn", f"cancelled: {describe(exc)}; {done}")
            self._report_cancelled(getattr(exc, "annotation", None))
        except ParseError as exc:
            self.error = describe(exc, MAX_MESSAGE)
            _notify(plain(f"{_file_name(self.bv)}: {self.error}", MAX_MESSAGE), level="error")
        except Exception:
            self.error = "internal error"
            adapter.log("error", f"{type(self).__name__} failed:\n{bounded_text(traceback.format_exc())}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _report_cancelled(self, result: Optional[adapter.Annotation]) -> None:
        """After a pass cancelled while it changed the view: keep its result and show the report, which says that
        the changes were undone (``summary.cancelled``)."""
        if result is None:
            return
        self.result = result
        if not self.options.show_report:
            return
        self._show_safely(result, "the report of the cancelled pass", cancellable=False)

    def _show_safely(self, result: adapter.Annotation, what: str, cancellable: bool = True) -> bool:
        """Show the report of ``result``; a failure to render or show it is logged at warning level and never turns
        a finished (or cancelled) pass into a failed command: the view's changes and ``self.result`` stay.
        Rendering polls the task's cancel flag (``cancellable``; not for the report that says a pass was
        cancelled, which must still be shown)."""
        try:
            self._show(result, self._cancelled if cancellable else None)
        except AnalysisCancelled:
            adapter.log("warn", f"{_file_name(self.bv)}: showing {what} was cancelled; the pass itself is not affected")
            return False
        except Exception as exc:
            why = describe(exc, MAX_MESSAGE)
            adapter.log("warn", f"{_file_name(self.bv)}: {what} could not be shown ({why}); the pass itself is "
                                "not affected")
            return False
        return True

    def _show(self, result: adapter.Annotation, cancelled: Optional[Callable[[], bool]] = None) -> None:
        name = plain(_file_name(self.bv))
        title = f"{MENU}: {name}"
        hint = adapter.btf_hint()
        markdown = markdown_report(title, result.source, result.info, result.sites, result.others, result.summary,
                                   hint, result.section_address, cancelled)  # rendered once, for both forms
        adapter.show_report(self.bv, title, markdown, plaintext_of(markdown))

    def _run(self) -> None:
        options = adapter.AnnotateOptions(apply_relocations=self.options.apply_relocations,
                                          create_stubs=self.options.create_stubs)
        result = adapter.annotate(self.bv, options, apply=self.apply, cancelled=self._cancelled,
                                  progress=self._progress)
        self.result = result
        info, summary = result.info, result.summary
        name = plain(_file_name(self.bv))
        # The pass is committed here: a cancellation now must not be reported as an undo, so these bounded
        # passes (the statistics are memoized by the pass) do not poll the task's flag.
        stats = info.stats()
        known = Completeness.of(info)
        programs = sum(1 for p in polled(info.programs, None, "counting the programs") if p.kind == "program")
        if self.apply:
            adapter.log("info", f"{name}: {programs} programs, {summary.functions_created} functions created, "
                                f"{summary.patches_applied} relocations applied, {summary.helper_stubs} helper stubs")
        else:
            adapter.log("info", f"{name}: {programs} programs, {count_text(stats.instructions, known.code)} "
                                f"instructions, {count_text(len(result.sites), known.relocations)} code relocations "
                                "(no changes made)")
        if stats.unsupported_total:
            adapter.log("warn", f"{name}: {stats.unsupported_total} instructions could not be decoded")
        warnings = BoundedNotes(initial=result.warnings)
        _log_capped(name, list(warnings.items), warnings.total, "warnings about the input")
        _log_capped(name, [f"relocation at {where} not applied: {why}" for where, why in
                           summary.skipped[:MAX_LOGGED_NOTES]], summary.skipped_total, "skipped changes")
        if self.options.show_report or not self.apply:
            self._show_safely(result, "the report")
        self.completed = True


class ReadOnlyDataTask(bn.BackgroundTaskThread):
    """When an eBPF object is opened: type its read-only globals ``volatile`` (analysis variables, not user edits),
    so that Binary Ninja does not fold their compiled defaults into the IL before any annotation."""

    def __init__(self, bv) -> None:
        super().__init__(f"{MENU}: marking read-only globals volatile", True)
        self.bv = bv
        self.summary = None
        self.guard: Optional[object] = None

    def run(self) -> None:
        try:
            self._run()
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:
        try:
            self.summary = adapter.mark_read_only_data_of_view(self.bv, lambda: bool(self.cancelled))
        except AnalysisCancelled:
            adapter.log("warn", f"{_file_name(self.bv)}: marking the read-only globals volatile was cancelled; "
                                "Annotate eBPF Object marks them")
        except Exception as exc:  # never fail on opening a file; the annotation pass marks them too
            adapter.log("warn", f"{_file_name(self.bv)}: the read-only globals could not be marked volatile "
                                f"({describe(exc)}); Annotate eBPF Object marks them")


def _on_view_finalized(bv) -> None:
    """Binary Ninja notification (bounded work: one check and one task start, through the per-view guard of
    :func:`_launch`, so it never runs beside an annotation pass on the same view)."""
    try:
        if _is_ebpf(bv) and adapter.view_attr(bv, "parent_view") is not None:
            _launch(bv, lambda: ReadOnlyDataTask(bv), quiet=True)
    except Exception as exc:
        adapter.log("warn", f"the read-only globals of {_file_name(bv)} could not be marked volatile ({describe(exc)})")


# commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {describe(exc)}\n{bounded_text(traceback.format_exc())}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, describe(exc, MAX_MESSAGE), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def _need_view(bv, command: str) -> None:
    if bv is None:
        raise ValueError(f"{command} needs an open view")


def annotate_command(bv) -> Optional[AnnotateTask]:
    """Command: create the programs' functions, apply relocations and stubs, and show the report."""
    _need_view(bv, "Annotate eBPF Object")
    return _launch(bv, lambda: AnnotateTask(bv, apply=True))


def report_command(bv) -> Optional[AnnotateTask]:
    """Command: report the object's programs, maps, helpers and relocations without changing the view."""
    _need_view(bv, "Show eBPF Report")
    return _launch(bv, lambda: AnnotateTask(bv, apply=False))


def _is_ebpf(bv) -> bool:
    return bv is not None and adapter.is_ebpf_view(bv)


COMMANDS = (
    ("Annotate eBPF Object", "Create program functions, apply relocations and helper stubs, and report",
     annotate_command, _is_ebpf),
    ("Show eBPF Report (No Changes)", "Report programs, maps, helpers and relocations without changing the view",
     report_command, _is_ebpf),
)


def register() -> None:
    """Register the architectures, settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    owner = getattr(bn, PROCESS_MARKER, None)
    if owner is not None and owner != __name__:
        adapter.log("warn", f"{MENU} is already loaded (as {owner}); this copy ({__name__}) registers nothing")
        return
    setattr(bn, PROCESS_MARKER, __name__)
    try:
        adapter.register_architectures()
    except Exception:
        adapter.log("error", f"the eBPF architectures could not be registered:\n{bounded_text(traceback.format_exc())}")
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({describe(exc)}); their defaults are used")
    for name, description, action, check in COMMANDS:  # each command on its own: one failure skips only it
        try:
            bn.PluginCommand.register(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
        except Exception as exc:
            adapter.log("warn", f"the command {name!r} could not be registered ({describe(exc)}); the others are")
    try:
        bn.BinaryViewType.add_binaryview_finalized_event(_on_view_finalized)
    except Exception as exc:  # an API without the event: the annotation pass still marks them
        adapter.log("warn", f"the view event could not be registered ({describe(exc)}); read-only globals are marked "
                            "volatile only by Annotate eBPF Object")
