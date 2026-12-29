"""Commands, settings and background tasks (fake API)."""

from __future__ import annotations

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf import plugin
from arch_linux_ebpf.core.errors import ParseError
from golden_objects import object_bytes
from views import object_view


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(adapter, "_STATE", adapter.Registration())
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin._RUNNING.clear()
    yield
    plugin._RUNNING.clear()


@pytest.fixture
def view():
    state = adapter.register_architectures()
    return object_view(object_bytes("el_v4"), arch=state.architectures["ebpf"],
                       platform=state.platforms["ebpf"], filename="/tmp/x/probe.o")


def test_register_is_idempotent_and_complete():
    plugin.register()
    plugin.register()
    names = [c["name"] for c in bn.PluginCommand.registered]
    assert names == [f"{plugin.MENU}\\{name}" for name, *_rest in plugin.COMMANDS]
    for key, _props in plugin.SETTINGS:
        assert bn.Settings().contains(f"arch_linux_ebpf.{key}")
    assert adapter.ARCH_LE in bn.Architecture and adapter.ARCH_BE in bn.Architecture


def test_register_survives_architecture_and_settings_failures(monkeypatch):
    monkeypatch.setattr(adapter, "register_architectures", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(plugin, "_register_settings", lambda: (_ for _ in ()).throw(RuntimeError("settings")))
    plugin.register()
    assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)
    errors = [text for level, text, _l in bn.LOG if level == "error"]
    assert any("could not be registered" in text and "boom" in text for text in errors)
    assert any("settings could not be registered" in text for level, text, _l in bn.LOG if level == "warn")


def test_settings_that_cannot_register_are_logged(monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, props: False)
    plugin._register_settings()
    assert sum("could not be registered" in t for _l, t, _g in bn.LOG) == len(plugin.SETTINGS)


def test_options_from_settings():
    assert plugin.Options.from_settings() == plugin.Options()
    plugin._register_settings()
    bn.Settings().set_bool("arch_linux_ebpf.applyRelocations", False)
    assert plugin.Options.from_settings().apply_relocations is False
    assert plugin.Options.from_settings().create_stubs is True


def test_options_fall_back_to_defaults_on_api_errors(monkeypatch):
    plugin._register_settings()
    monkeypatch.setattr(bn.Settings, "get_bool", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    assert plugin.Options.from_settings() == plugin.Options()


def test_annotate_command_runs_and_reports(view):
    bn.STATE["ui"] = True
    task = plugin.annotate_command(view)
    assert task.completed and task.finished and task.error is None
    assert task.result.summary.functions_created == 9
    (report_view, title, markdown, _plain) = bn.REPORTS[-1]
    assert report_view is view and title == f"{plugin.MENU}: probe.o" and "## Changes" in markdown
    assert any("9 functions created" in text for level, text, _l in bn.LOG if level == "info")
    assert not plugin._RUNNING


def test_report_command_changes_nothing(view):
    task = plugin.report_command(view)
    assert task.completed and not view.functions
    assert any("(no changes made)" in text for _level, text, _l in bn.LOG)
    assert any("## Programs" in text for _level, text, _l in bn.LOG)  # without a UI the report goes to the log


def test_annotate_without_the_report(view):
    plugin._register_settings()
    bn.Settings().set_bool("arch_linux_ebpf.showReport", False)
    bn.STATE["ui"] = True
    task = plugin.annotate_command(view)
    assert task.completed and bn.REPORTS == []


def test_a_second_task_on_the_same_view_waits(view):
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.annotate_command(view) is None
    assert any("already running" in text for level, text, _l in bn.LOG if level == "warn")
    assert bn.TASKS == []  # no task was begun
    built = plugin.AnnotateTask(view)
    assert plugin._launch(view, built) is None and built.finished


def test_launch_releases_the_guard_when_start_fails(view, monkeypatch):
    task = plugin.AnnotateTask(view)
    monkeypatch.setattr(task, "start", lambda: (_ for _ in ()).throw(RuntimeError("thread")))
    with pytest.raises(RuntimeError):
        plugin._launch(view, task)
    assert task.finished and not plugin._RUNNING


def test_parse_errors_internal_errors_and_cancellation(view, monkeypatch):
    bn.STATE["ui"] = True
    monkeypatch.setattr(adapter, "annotate", lambda *a, **k: (_ for _ in ()).throw(ParseError("not an ELF file")))
    task = plugin.annotate_command(view)
    assert task.error == "not an ELF file" and "not an ELF file" in bn.MESSAGES[-1][1]
    monkeypatch.setattr(adapter, "annotate", lambda *a, **k: (_ for _ in ()).throw(KeyError("bug")))
    task = plugin.annotate_command(view)
    assert task.error == "internal error" and "details are in the log" in bn.MESSAGES[-1][1]
    assert any("AnnotateTask failed" in text for level, text, _l in bn.LOG if level == "error")
    cancelled = plugin.AnnotateTask(view)
    cancelled.cancel()
    monkeypatch.undo()
    plugin._launch(view, cancelled)
    assert not cancelled.completed and any("cancelled" in t for level, t, _l in bn.LOG if level == "warn")
    assert not plugin._RUNNING


@pytest.mark.parametrize("read", [lambda address, length: None,
                                  lambda address, length: (_ for _ in ()).throw(OSError("disk gone"))],
                         ids=["returns-none", "raises"])
def test_an_unreadable_file_is_reported_plainly(view, read):
    """A raw parent view that cannot be read gives "the file could not be read", not "internal error"."""
    bn.STATE["ui"] = True
    view.parent_view.read = read
    task = plugin.AnnotateTask(view)
    task.run()
    assert task.error and task.error != "internal error" and "the file could not be read" in task.error
    assert "the file could not be read" in bn.MESSAGES[-1][1]
    assert not any("AnnotateTask failed" in text for level, text, _l in bn.LOG if level == "error")


def test_unsupported_and_skipped_are_logged(monkeypatch):
    state = adapter.register_architectures()
    from asm import insn
    from elfgen import ElfBuilder

    builder = ElfBuilder()
    builder.section("xdp", insn(0x85, 0, 1, imm=-1) + insn(0xFF) + insn(0x95))
    builder.section(".text", insn(0x95))
    target = builder.symbol("t", ".text", 0, 8)
    builder.rel("xdp", 0, 10, target)
    view = object_view(builder.build().data, arch=state.architectures["ebpf"], skip=(".text",))
    task = plugin.annotate_command(view)
    warnings = [text for level, text, _l in bn.LOG if level == "warn"]
    assert task.completed
    assert any("1 instructions could not be decoded" in text for text in warnings)
    assert any("not applied" in text for text in warnings)


def test_input_warnings_are_logged(monkeypatch):
    state = adapter.register_architectures()
    from asm import insn
    from elfgen import ElfBuilder

    builder = ElfBuilder()
    builder.section("xdp", insn(0x95))
    for _copy in range(3):
        builder.rel("xdp", 0, 1, 0)
    view = object_view(builder.build().data, arch=state.architectures["ebpf"])
    monkeypatch.setattr(plugin.adapter.elf_records, "MAX_RELOCATIONS", 1)
    task = plugin.report_command(view)
    assert task.completed
    assert any("at least 3 relocations" in text for level, text, _l in bn.LOG if level == "warn")


def test_safe_wrappers():
    def broken(bv):
        raise RuntimeError("nope")

    assert plugin._safe(broken)(None) is None
    assert any("broken failed: nope" in t for level, t, _l in bn.LOG if level == "error")
    bn.STATE["ui"] = True
    plugin._safe(broken)(None)
    assert bn.MESSAGES[-1][1] == "nope"
    assert plugin._safe_check(broken)(None) is False
    with pytest.raises(ValueError):
        plugin.annotate_command(None)
    with pytest.raises(ValueError):
        plugin.report_command(None)


def test_commands_are_valid_only_on_ebpf_views(view):
    assert plugin._is_ebpf(view)
    assert not plugin._is_ebpf(None)
    other = bn.BinaryView(b"", arch=bn.Architecture())
    assert not plugin._is_ebpf(other)


def test_view_keys_and_file_names(view):
    assert plugin._view_key(view) == ("session", view.file.session_id)
    assert plugin._view_key(object())[0] == "object"
    assert plugin._file_name(view) == "probe.o" and plugin._file_name(None) == "view"


def test_dropped_warnings_and_skips_are_counted_in_the_log(monkeypatch):
    """Only the first MAX_LOGGED_NOTES are logged one by one; one more warning line counts the rest."""
    state = adapter.register_architectures()
    from asm import insn
    from elfgen import ElfBuilder

    builder = ElfBuilder()
    builder.section("xdp", insn(0x85, 0, 1, imm=-1) * 30 + insn(0x95))
    builder.section(".text", insn(0x95))
    target = builder.symbol("t", ".text", 0, 8)
    for offset in range(0, 30 * 8, 8):
        builder.rel("xdp", offset, 10, target)
    for index in range(25):
        builder.symbol(f"gone{index}", "xdp", 0x1000 + index * 8, 8)  # outside the section: one warning each
    view = object_view(builder.build().data, arch=state.architectures["ebpf"], skip=(".text",))
    monkeypatch.setattr(plugin, "MAX_LOGGED_NOTES", 4)
    task = plugin.annotate_command(view)
    assert task.completed
    warnings = [text for level, text, _l in bn.LOG if level == "warn"]
    assert sum("lies outside section 'xdp'" in text for text in warnings) == 4
    assert any("21 more warnings about the input are not logged (see the report)" in text for text in warnings)
    assert sum("not applied" in text and "relocation at" in text for text in warnings) == 4
    skipped = task.result.summary.skipped  # the 30 calls into unmapped .text, and the sub-program there
    assert len(skipped) == 31
    assert any("27 more skipped changes are not logged" in text for text in warnings)


def test_relocation_read_failures_are_logged(monkeypatch):
    state = adapter.register_architectures()
    view = object_view(object_bytes("el_v4"), arch=state.architectures["ebpf"])
    real_join = adapter.relocs.join

    def join(data, elf, cancelled=None):
        sites, others, _warnings = real_join(data, elf, cancelled)
        return sites, others, ("relocation at xdp+0x0: unreadable",)

    monkeypatch.setattr(adapter.relocs, "join", join)
    task = plugin.report_command(view)
    assert task.completed
    assert any("relocation at xdp+0x0: unreadable" in text for level, text, _l in bn.LOG if level == "warn")


def test_a_cancelled_report_says_the_view_was_not_changed(view):
    for apply, expected, absent in ((False, "the view was not changed", "undone"),
                                    (True, "the changes made so far were undone", "not changed")):
        bn.LOG.clear()
        task = plugin.AnnotateTask(view, apply=apply)
        task.cancel()
        plugin._launch(view, task)
        cancelled = [t for level, t, _l in bn.LOG if level == "warn" and t.startswith("cancelled")]
        assert not task.completed and len(cancelled) == 1
        assert cancelled[0].endswith(expected) and absent not in cancelled[0]


def test_one_refused_comment_does_not_fail_the_command(view):
    """The inspection's reproduction through the command: the 2nd set_comment_at raises.  The task completes,
    nothing is undone, and the failure is in the report and the log."""
    real = view.set_comment_at
    calls = []

    def second_fails(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("comment refused")
        return real(*args)

    view.set_comment_at = second_fails
    task = plugin.AnnotateTask(view)
    task.run()
    assert task.completed and task.error is None and view.reverted == 0 and len(view.functions) == 9
    assert task.result.summary.failed_total == 1
    assert any(level == "warn" and "comment refused" in text for level, text, _l in bn.LOG)
    assert any("Failed changes" in text for level, text, _l in bn.LOG if level == "info")


def test_a_cancelled_annotation_reports_that_it_was_undone(view):
    task = plugin.AnnotateTask(view)
    task.cancelled = False
    view_groups = view.undo_groups
    task._cancelled = lambda: view.undo_groups > view_groups
    task.run()
    assert not task.completed and task.result is not None and task.result.summary.cancelled
    assert view.reverted == 1
    assert any("view is as it was" in text for level, text, _l in bn.LOG if level == "info")
    quiet = plugin.AnnotateTask(view, options=plugin.Options(show_report=False))
    quiet._cancelled = lambda: view.undo_groups > view_groups + 1
    before = len(bn.LOG)
    quiet.run()
    assert quiet.result.summary.cancelled and not any("view is as it was" in t for _lv, t, _l in bn.LOG[before:])


def test_a_failing_report_of_a_cancelled_pass_is_logged(view, monkeypatch):
    task = plugin.AnnotateTask(view)
    task._cancelled = lambda: view.undo_groups > 0
    monkeypatch.setattr(plugin, "markdown_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad")))
    task.run()
    assert any("could not be shown (bad)" in t for level, t, _l in bn.LOG if level == "warn")


@pytest.mark.parametrize("apply", [True, False], ids=["annotate", "report-only"])
@pytest.mark.parametrize("broken", ["render", "show"])
def test_a_failing_report_never_fails_a_finished_pass(view, monkeypatch, apply, broken):
    """Graceful degradation at the last step: when rendering or showing the report raises after the pass
    finished, the command still completes (its changes, one undo step, are kept and not reverted), the failure is
    logged at warning level, and the user is not told that the command failed."""
    bn.STATE["ui"] = True
    if broken == "render":
        monkeypatch.setattr(plugin, "markdown_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad")))
    else:
        view.show_markdown_report = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad"))
    task = plugin.AnnotateTask(view, apply=apply)
    task.run()
    assert task.completed and task.error is None and task.result is not None
    assert view.reverted == 0 and (view.undo_groups == 1) == apply
    assert any("the report could not be shown (bad)" in t for level, t, _l in bn.LOG if level == "warn")
    assert not any("AnnotateTask failed" in t for level, t, _l in bn.LOG if level == "error")
    assert not any("command failed" in text for _title, text, *_rest in bn.MESSAGES)
    assert not plugin._RUNNING


# fourth inspection fixes


def test_opening_an_ebpf_object_marks_its_read_only_globals(view, monkeypatch):
    """register() hooks the view-finalized event; for an eBPF object it starts one background task (the
    callback itself does a bounded check and a task start) that types the read-only globals volatile."""
    monkeypatch.setattr(adapter, "_CALL_TARGETS", type(adapter._CALL_TARGETS)())
    plugin.register()
    assert bn.BinaryViewType.finalized_events == [plugin._on_view_finalized]
    bn.TASKS.clear()
    plugin._on_view_finalized(view)
    task = bn.TASKS[-1]
    assert isinstance(task, plugin.ReadOnlyDataTask) and task.can_cancel and task.finished
    assert task.summary.read_only_marked >= 1
    assert any(var.volatile for var in view.data_vars.values())
    bn.TASKS.clear()
    plugin._on_view_finalized(bn.BinaryView(b"\0" * 16, view_type="Raw"))  # not eBPF: nothing starts
    plugin._on_view_finalized(None)
    assert not bn.TASKS


def test_the_read_only_task_never_fails_on_opening_a_file(view, monkeypatch):
    def boom(bv, cancelled=None):
        raise RuntimeError("closed")

    monkeypatch.setattr(adapter, "mark_read_only_data_of_view", boom)
    plugin.ReadOnlyDataTask(view).start()
    assert any(level == "warn" and "could not be marked volatile (closed)" in t for level, t, _l in bn.LOG)
    from arch_linux_ebpf.core.errors import AnalysisCancelled

    def cancelled(bv, cancelled=None):
        assert cancelled() is False
        raise AnalysisCancelled("stop")

    monkeypatch.setattr(adapter, "mark_read_only_data_of_view", cancelled)
    plugin.ReadOnlyDataTask(view).start()
    assert any(level == "warn" and "volatile was cancelled" in t for level, t, _l in bn.LOG)
    monkeypatch.setattr(plugin, "ReadOnlyDataTask", lambda bv: (_ for _ in ()).throw(RuntimeError("no thread")))
    plugin._on_view_finalized(view)
    assert any(level == "warn" and "could not be marked volatile (no thread)" in t for level, t, _l in bn.LOG)


def test_a_missing_view_event_api_is_logged(monkeypatch):
    def missing(callback):
        raise AttributeError("no such event")

    monkeypatch.setattr(bn.BinaryViewType, "add_binaryview_finalized_event", staticmethod(missing))
    plugin.register()
    assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)
    assert any(level == "warn" and "view event could not be registered (no such event)" in t
               for level, t, _l in bn.LOG)
