"""The Binary Ninja side: architecture callbacks, LLIL emission, registration and the annotation pass (fake API)."""

from __future__ import annotations

import random
import sys
import types

import binaryninja as bn
import pytest

from arch_linux_ebpf import bn_adapter as adapter
from arch_linux_ebpf.core import elf_records, helpers, isa, lift_plan
from arch_linux_ebpf.core.errors import AnalysisCancelled, ParseError
from arch_linux_ebpf.core.report import markdown_report
from asm import insn, ld_imm64
from golden_objects import object_bytes
from plan_eval import Machine, Unimplemented, run_llil, run_plan
from views import object_view, section_start


@pytest.fixture(autouse=True)
def _fresh_registration(monkeypatch):
    monkeypatch.setattr(adapter, "_STATE", adapter.Registration())
    monkeypatch.setattr(adapter, "_CALL_TARGETS", type(adapter._CALL_TARGETS)())


@pytest.fixture
def archs():
    state = adapter.register_architectures()
    return state.architectures[adapter.ARCH_LE], state.architectures[adapter.ARCH_BE]


# registration


def test_registration_wires_architectures_platforms_and_the_elf_view(archs):
    little, big = archs
    assert bn.Architecture[adapter.ARCH_LE] is little and adapter.ARCH_BE in bn.Architecture
    assert (little.endianness, big.endianness) == (bn.Endianness.LittleEndian, bn.Endianness.BigEndian)
    assert little.default_calling_convention.name == "ebpf"
    elf = bn.BinaryViewType["ELF"]
    assert [(ident, endian) for ident, endian, _a in elf.arch_registrations] == [
        (247, bn.Endianness.LittleEndian), (247, bn.Endianness.BigEndian)]
    assert [(a.name, p.name) for a, p in elf.default_platforms] == [("ebpf", "linux-ebpf"), ("ebpf_be", "linux-ebpf_be")]
    assert [(os_name, p.name) for os_name, p in bn.Platform.registered] == [("linux", "linux-ebpf"),
                                                                           ("linux", "linux-ebpf_be")]
    platform = adapter.registration().platforms[adapter.ARCH_LE]
    assert platform.default_calling_convention is little.default_calling_convention
    adapter.register_architectures()  # idempotent
    assert len(elf.arch_registrations) == 2


def test_registration_keeps_an_existing_architecture_of_the_same_name():
    class Other(bn.Architecture):
        name = adapter.ARCH_LE
        regs = {"r0": bn.RegisterInfo("r0", 8)}

    Other.register()
    state = adapter.register_architectures()
    assert adapter.ARCH_LE not in state.architectures and adapter.ARCH_BE in state.architectures
    assert any("already registered" in note for note in state.notes)
    assert any(level == "warn" for level, _t, _l in bn.LOG)


def test_registration_without_an_elf_view_type():
    bn.STATE["elf_view"] = False
    state = adapter.register_architectures()
    assert len(state.architectures) == 2 and any("ELF view type" in note for note in state.notes)


def test_calling_convention_and_registers(archs):
    little, _big = archs
    convention = adapter.EbpfCallingConvention
    assert convention.int_arg_regs == ["r1", "r2", "r3", "r4", "r5"] and convention.int_return_reg == "r0"
    assert set(convention.callee_saved_regs) == {"r6", "r7", "r8", "r9", "r10"}
    assert little.stack_pointer == "r10" and little.max_instr_length == 16 and little.instr_alignment == 8
    assert little.regs["w3"].full_width_reg == "r3" and little.regs["w3"].size == 4
    assert little.regs["w3"].extend == bn.ImplicitRegisterExtend.ZeroExtendToFullWidth


# architecture callbacks


def test_instruction_info(archs):
    little, big = archs
    info = little.get_instruction_info(insn(0x15, 1, 0, 3, 0), 0x100)
    assert info.length == 8 and [(b.type, b.target) for b in info.branches] == [
        (bn.BranchType.TrueBranch, 0x120), (bn.BranchType.FalseBranch, 0x108)]
    assert [(b.type, b.target) for b in little.get_instruction_info(insn(0x05, off=-1), 0x10).branches] == [
        (bn.BranchType.UnconditionalBranch, 0x10)]
    assert little.get_instruction_info(insn(0x95), 0).branches[0].type == bn.BranchType.FunctionReturn
    assert little.get_instruction_info(insn(0x0D, 2), 0).branches[0].type == bn.BranchType.IndirectBranch
    may_goto = little.get_instruction_info(insn(0xE5, off=1), 0)
    assert [b.type for b in may_goto.branches] == [bn.BranchType.TrueBranch, bn.BranchType.FalseBranch]
    # a local call's immediate may be relative to its relocation's symbol, which this callback cannot see: no
    # CallDestination (the lifted call carries the real target, test_relocated_local_calls_lift_to_their_target)
    assert little.get_instruction_info(insn(0x85, 0, 1, imm=2), 0).branches == []
    assert little.get_instruction_info(insn(0x85, 0, 1, imm=-1), 0).branches == []
    assert little.get_instruction_info(insn(0x85, imm=1), 0).branches == []
    assert little.get_instruction_info(ld_imm64(1, 5), 0).length == 16
    assert little.get_instruction_info(insn(0xFF), 0) is None
    assert little.get_instruction_info(insn(0x18, 1, imm=1), 0) is None  # truncated LD_IMM64
    assert big.get_instruction_info(insn(0x05, off=2, big_endian=True), 0).branches[0].target == 24


def test_instruction_text(archs):
    little, big = archs
    tokens, length = little.get_instruction_text(insn(0x61, 0, 1, 8) + b"\0" * 8, 0)
    assert length == 8 and "".join(t.text for t in tokens) == "r0 = *(u32 *)(r1 +8)"
    assert tokens[0].type == bn.InstructionTextTokenType.RegisterToken
    assert tokens[2].type == bn.InstructionTextTokenType.BeginMemoryOperandToken
    call, _length = little.get_instruction_text(insn(0x85, imm=1), 0)
    assert call[0].type == bn.InstructionTextTokenType.InstructionToken
    assert call[-1].type == bn.InstructionTextTokenType.PossibleAddressToken and call[-1].value == isa.helper_address(1)
    jump, _length = little.get_instruction_text(insn(0x05, off=1), 0x40)
    assert jump[-1].type == bn.InstructionTextTokenType.CodeRelativeAddressToken and jump[-1].value == 0x50
    invalid, length = little.get_instruction_text(insn(0xFF), 0)
    assert length == 8 and invalid[0].text == "invalid"
    assert little.get_instruction_text(b"\x95\x00", 0) is None
    truncated, length = little.get_instruction_text(insn(0x18, 1, imm=1), 0)
    assert length == 8
    text, _length = big.get_instruction_text(insn(0x61, 0, 1, 8, big_endian=True), 0)
    assert "".join(t.text for t in text) == "r0 = *(u32 *)(r1 +8)"


def _random_state(rng: random.Random, big: bool) -> Machine:
    machine = Machine(big_endian=big)
    for name in machine.regs:
        machine.regs[name] = rng.choice((0, 1, 0xFFFF_FFFF, 0x8000_0000_0000_0000, rng.getrandbits(64)))
    for reg in ("r1", "r2", "r10"):
        machine.regs[reg] = 0x4000 + 8 * rng.randrange(16)
    for address in range(0x3F00, 0x4200):
        machine.memory[address] = rng.randrange(256)
    return machine


@pytest.mark.parametrize("big", [False, True], ids=["le", "be"])
def test_emitted_llil_behaves_like_the_plan(archs, big):
    """The adapter's mapping onto LLIL builder calls preserves the plan's semantics, for every opcode."""
    arch = archs[1] if big else archs[0]
    rng = random.Random(77 + big)
    checked = 0
    # Lifted for a function of a raw instruction dump (no ELF, so no relocations): every encoded value is a fact
    # there, as in the plan built without relocation facts.  (Without a source function the view is unknown and
    # relocation-sensitive values lift as unresolved; see test_local_calls_without_a_relocation_stay_pc_relative.)
    raw = bn.BinaryView(insn(0x95, big_endian=big) * 2, arch=arch, view_type="Raw")
    combos = [dict(dst=d, src=s, off=o, imm=i) for d in (1, 2, 3) for s in (0, 1, 2) for o in (0, 1, 8, 16, 32, -8)
              for i in (0, 1, -1, 16, 32, 64, 0x100, 0x110, 0xF1, 0xE1, 0x41, 0x51, 7)]
    for opcode in range(256):
        valid = [c for c in combos if isa.decode(insn(opcode, big_endian=big, **c) + insn(0, big_endian=big), 0,
                                                 big).valid]
        for fields in rng.sample(valid, min(6, len(valid))) + [rng.choice(combos)]:
            data = insn(opcode, big_endian=big, **fields) + insn(0, big_endian=big)
            decoded = isa.decode(data, 0x200, big)
            seed = rng.getrandbits(32)
            plan_machine = _random_state(random.Random(seed), big)
            il_machine = _random_state(random.Random(seed), big)
            il = bn.LowLevelILFunction(arch, bn.Function(raw, 0x200))
            length = arch.get_instruction_low_level_il(data, 0x200, il)
            assert length == decoded.length
            try:
                expected = run_plan(plan_machine, lift_plan.plan(decoded, big))
            except Unimplemented:
                with pytest.raises(Unimplemented):
                    run_llil(il_machine, il.instructions)
                continue
            except ZeroDivisionError:
                pytest.fail(f"the plan divides by zero for {decoded}")
            got = run_llil(il_machine, il.instructions)
            if expected[0] == "jump":
                assert got == ("jump", expected[1]) or got == ("next",) and expected[1] == 0x200 + decoded.length
            else:
                assert got == expected
            assert il_machine.regs == plan_machine.regs and il_machine.memory == plan_machine.memory
            assert il_machine.calls == plan_machine.calls
            checked += 1
    assert checked > 600


def test_branches_use_existing_address_labels(archs):
    little, _big = archs
    il = bn.LowLevelILFunction(little)
    il.add_label_for_address(little, 0x120)
    il.add_label_for_address(little, 0x108)
    little.get_instruction_low_level_il(insn(0x15, 1, 0, 3, 0), 0x100, il)
    assert [s[0] for s in il.instructions] == ["if"]
    assert il.instructions[0][2] is il.address_labels[0x120] and il.instructions[0][3] is il.address_labels[0x108]
    jump = bn.LowLevelILFunction(little)
    jump.add_label_for_address(little, 0x18)
    little.get_instruction_low_level_il(insn(0x05, off=1), 0x8, jump)
    assert jump.instructions == [("goto", jump.address_labels[0x18])]
    far = bn.LowLevelILFunction(little)
    little.get_instruction_low_level_il(insn(0x05, off=1), 0x8, far)
    assert far.instructions == [("jump", ("const_pointer", 8, 0x18))]
    assert little.get_instruction_low_level_il(b"\x95", 0, bn.LowLevelILFunction(little)) is None


def test_emit_rejects_unknown_nodes(archs):
    little, _big = archs
    il = bn.LowLevelILFunction(little)
    with pytest.raises(ValueError):
        adapter.emit_plan(little, il, [("teleport",)])
    with pytest.raises(ValueError):
        adapter.emit_expression(il, ("quantum", 8))


# annotation pass


#: Whether the views of this test share their bytes with their raw parent (see the ``bytes_model`` fixture).
_WRITE_THROUGH = [False]


@pytest.fixture(autouse=True, params=["own-copy", "write-through"])
def bytes_model(request):
    """Every test of this module runs under both models of Binary Ninja's parsed views: the view's writes stay in
    the view, or they reach the raw parent the plugin reads the file from (not settled for the real API)."""
    _WRITE_THROUGH[0] = request.param == "write-through"
    yield request.param
    _WRITE_THROUGH[0] = False


def _view(archs, name="el_v4", **kwargs):
    arch = archs[1] if name.startswith("eb") else archs[0]
    platform = adapter.registration().platforms[arch.name]
    kwargs.setdefault("write_through", _WRITE_THROUGH[0])
    return object_view(object_bytes(name), arch=arch, platform=platform, **kwargs)


@pytest.mark.parametrize("name", ["el_v4", "eb_v4", "el_v1"])
def test_annotate_a_golden_object(archs, name):
    view = _view(archs, name)
    big = name.startswith("eb")
    result = adapter.annotate(view, adapter.AnnotateOptions())
    summary = result.summary
    assert view.undo_groups == 1 and view.analysis_updates == 1 and view.reverted == 0
    programs = {p.name: p for p in result.info.programs}
    for program in programs.values():
        address = section_start(view, program.section_name) + program.offset
        assert view.get_function_at(address) is not None
        assert view.get_symbol_at(address).name == program.name
    assert summary.functions_created == len(programs) == 9 and summary.tags_added == 7
    assert view.tag_types[adapter.TAG_TYPE].icon == adapter.TAG_ICON
    kprobe = section_start(view, "kprobe/do_sys_open")
    # the tag keeps the type, section and attach target, labelled as the section name's defaults (user space may
    # change them before load: bpf_program__set_type and friends)
    tag = ("KPROBE kprobe/do_sys_open do_sys_open (section-name defaults; user space may change them before load)")
    assert (kprobe, adapter.TAG_TYPE, tag) in view.tags
    assert all("(section-name defaults;" in data for _a, kind, data in view.tags if kind == adapter.TAG_TYPE)
    # relocations: every LD_IMM64 now holds its target's address, every call reaches its target
    maps = section_start(view, ".maps")
    text_start = section_start(view, ".text")
    sites = {(s.section_name, s.offset): s for s in result.sites}
    for (section_name, offset), site in sites.items():
        address = section_start(view, section_name) + offset
        decoded = isa.decode(view.read(address, 16), address, big)
        if site.kind == "map":
            assert decoded.imm64 == maps + site.target_offset
            assert (address, decoded.imm64) in view.data_refs
        elif site.kind == "call":
            assert decoded.target == text_start + site.target_offset
        elif site.kind == "extern_call":
            assert decoded.kind == "call_kfunc"
            assert view.get_symbol_at(isa.kfunc_address(decoded.imm)).name == site.symbol_name
        assert site.comment in view.get_comment_at(address)
    assert summary.patches_applied == len([s for s in result.sites if s.kind != "other"])
    assert view.read(text_start + 0x20, 8) == object_bytes(name)[elf_records.parse_elf(object_bytes(name))
                                                                    .section_named(".text").offset + 0x20:][:8]
    # helper stubs: named, typed, in an external section
    stub_section = view.get_section_by_name(adapter.HELPER_SECTION)
    assert stub_section.semantics == bn.SectionSemantics.ExternalSectionSemantics
    lookup = view.get_symbol_at(isa.helper_address(1))
    assert (lookup.name, lookup.type) == ("bpf_map_lookup_elem", bn.SymbolType.ExternalSymbol)
    lookup_type = view.data_vars[isa.helper_address(1)]
    assert str(lookup_type) == "void* (struct bpf_map* map, void* key)"
    assert lookup_type.parts["convention"].name == "ebpf"
    printk = view.data_vars[isa.helper_address(6)]
    assert printk.parts["varargs"] and str(view.data_vars[isa.helper_address(14)]) == "uint64_t ()"
    assert summary.helper_stubs == 5 and summary.extern_stubs == 2
    stored = view.query_metadata(adapter.METADATA_KEY)
    assert stored["changes"]["patches_applied"] == summary.patches_applied and stored["version"] == 1
    # a second pass changes nothing more
    again = adapter.annotate(view, adapter.AnnotateOptions())
    assert again.summary.patches_applied == 0 and again.summary.functions_created == 0
    assert again.summary.comments == 0 and again.summary.symbols_defined == 0
    assert again.summary.tags_added == 0 and len(view.tags) == 7


def test_report_only_changes_nothing(archs):
    view = _view(archs)
    before = view.read(section_start(view, "kprobe/do_sys_open"), 400)
    result = adapter.annotate(view, adapter.AnnotateOptions(), apply=False)
    assert result.summary.report_only and view.undo_groups == 0 and not view.writes
    assert view.read(section_start(view, "kprobe/do_sys_open"), 400) == before
    assert not view.functions and not view.comments and len(result.info.programs) == 9


def test_options_turn_off_relocations_and_stubs(archs):
    view = _view(archs)
    result = adapter.annotate(view, adapter.AnnotateOptions(apply_relocations=False, create_stubs=False))
    assert result.summary.patches_applied == 0 and not view.writes
    assert view.get_section_by_name(adapter.HELPER_SECTION) is None and result.summary.helper_stubs == 0
    assert result.summary.comments > 0 and result.summary.functions_created == 9


def test_unmapped_sections_and_changed_bytes_are_reported(archs):
    view = _view(archs, skip=("lsm/file_open",))
    target = section_start(view, "kprobe/do_sys_open") + 0x20
    view.write(target, b"\xEE" * 16)
    view.writes.clear()
    result = adapter.annotate(view, adapter.AnnotateOptions())
    reasons = {why for _where, why in result.summary.skipped}
    if _WRITE_THROUGH[0]:  # the user's edit is in the file bytes: the relocation meets no LD_IMM64 and says so
        edited = [site for site in result.sites if site.section_name == "kprobe/do_sys_open" and site.offset == 0x20]
        assert [(site.kind, site.note) for site in edited] == [("other", "not applied to a invalid instruction")]
    else:
        assert "the view's bytes differ from the file's (already changed)" in reasons
    assert any("not mapped" in why for why in reasons)
    assert any("lsm_open" in why for why in reasons)
    assert not any(addr == target for addr, _data in view.writes)


def test_refused_and_failing_writes_are_reported(archs):
    view = _view(archs)

    def refuse(addr, data):
        raise RuntimeError("relocation present")

    view.write_hook = refuse
    result = adapter.annotate(view, adapter.AnnotateOptions())
    assert result.summary.patches_applied == 0
    assert all(why.startswith("not written: relocation present") for _w, why in result.summary.skipped)
    short = _view(archs)
    real_write = short.write
    short.write = lambda addr, data, except_on_relocation=True: real_write(addr, data[:4]) and 4
    result = adapter.annotate(short, adapter.AnnotateOptions())
    assert any(why == "the view refused the write" for _w, why in result.summary.skipped)


def test_cancellation_reverts_the_whole_pass(archs):
    view = _view(archs)
    with pytest.raises(AnalysisCancelled):  # cancelled once the changes have started
        adapter.annotate(view, adapter.AnnotateOptions(), cancelled=lambda: view.undo_groups > 0)
    assert view.reverted == 1 and not view.functions and not view.comments
    assert view.get_section_by_name(adapter.HELPER_SECTION) is None


#: Every Binary Ninja view call the annotation pass makes, with the summary counters that depend on it.
_COUNTERS = ("functions_created", "symbols_defined", "tags_added", "comments", "data_refs", "patches_applied",
             "helper_stubs", "extern_stubs")
_VIEW_CALLS = {
    "create_user_function": {"functions_created"}, "get_function_at": {"functions_created"},
    "define_user_symbol": {"symbols_defined", "helper_stubs", "extern_stubs"},
    "get_symbol_at": {"symbols_defined", "helper_stubs", "extern_stubs"},
    "add_tag": {"tags_added"}, "get_tags_at": {"tags_added"}, "create_tag_type": {"tags_added"},
    "get_tag_type": {"tags_added"}, "set_comment_at": {"comments"}, "get_comment_at": {"comments"},
    "add_user_data_ref": {"data_refs"}, "add_user_segment": {"helper_stubs", "extern_stubs"},
    "add_user_section": {"helper_stubs", "extern_stubs"}, "define_user_data_var": {"helper_stubs"},
    "get_data_var_at": {"helper_stubs"}, "read": {"patches_applied"},
    # the record of applied patches: without it the pass writes its patches back (see test_patch_record_*)
    "store_metadata": {"patches_applied"},
    # a record that cannot be fetched may exist: it is never stored over, so no patch is applied (see
    # test_sweep_r5.py::test_an_unreadable_record_is_never_replaced); and the bytes may then hold an earlier pass's
    # patches, so every value read from instruction bytes (a call, a REL addend) is unresolved: no data reference
    # is added for it (see test_sweep_record_trust.py)
    "query_metadata": {"patches_applied", "data_refs"},
    "get_section_by_name": set(_COUNTERS), "get_address_for_data_offset": set(_COUNTERS),
    "get_data_refs_from": {"data_refs"},
    # the read-only pass's lookup of a variable covering a global (only read_only_marked depends on it)
    "get_previous_data_var_before": set(),
}


@pytest.mark.parametrize("fail_on", ["every", "second"])
@pytest.mark.parametrize("method", sorted(_VIEW_CALLS))
def test_a_failing_view_call_skips_only_that_change(archs, method, fail_on):
    """Fault injection over every view call of the pass (graceful per-change degradation): whichever call raises,
    on every call or only on its second, the pass completes as one undo step that is not reverted, each failure
    is listed in ``summary.failed`` (and the report, the stored JSON and the log at warning level), and every
    change that does not depend on the failing call is made exactly as in a pass without the fault."""
    reference = adapter.annotate(_view(archs), adapter.AnnotateOptions()).summary
    view = _view(archs)
    original = getattr(view, method)
    calls = []

    def broken(*args, **kwargs):
        calls.append(1)
        if fail_on == "every" or len(calls) == 2:
            raise RuntimeError(f"{method} broke")
        return original(*args, **kwargs)

    setattr(view, method, broken)
    result = adapter.annotate(view, adapter.AnnotateOptions())
    setattr(view, method, original)
    summary = result.summary
    assert view.undo_groups == 1 and view.reverted == 0 and not summary.cancelled
    injected = fail_on == "every" and calls or len(calls) >= 2
    if not injected:  # the pass made that call less than twice: nothing failed, nothing differs
        assert summary.failed_total == 0
        assert [getattr(summary, c) for c in _COUNTERS] == [getattr(reference, c) for c in _COUNTERS]
        return
    texts = [why for _w, why in summary.failed] + list(summary.notes)
    assert any(f"{method} broke" in text for text in texts), texts
    assert any(level == "warn" and f"{method} broke" in text for level, text, _l in bn.LOG)
    for counter in _COUNTERS:
        if counter not in _VIEW_CALLS[method]:
            assert getattr(summary, counter) == getattr(reference, counter), counter
    if summary.failed_total:
        assert any(n.startswith(f"Binary Ninja failed to make {summary.failed_total} changes") for n in summary.notes)
        assert "## Failed changes" in markdown_report("t", "s", result.info, result.sites, result.others, summary)
    report_lost = any("could not be stored" in n for n in summary.notes)
    # the pass stores two records (the applied patches, then the report): "second" breaks the report's
    assert report_lost == (method == "store_metadata")
    if report_lost:
        with pytest.raises(KeyError):
            view.query_metadata(adapter.METADATA_KEY)
    else:
        stored = view.query_metadata(adapter.METADATA_KEY)
        assert stored["changes"]["failed_total"] == summary.failed_total
        assert len(stored["changes"]["failed"]) == min(summary.failed_total, 10000)


@pytest.mark.parametrize("method", ["set_comment_at", "add_tag", "define_user_data_var", "add_user_data_ref",
                                    "define_user_symbol"])
def test_one_failing_item_keeps_every_other_change(archs, method):
    """The inspection's reproduction: only the 2nd call of one method raises.  The pass used to raise and revert
    everything; now exactly one change is missing and listed."""
    view = _view(archs)
    original = getattr(view, method)
    calls = []

    def second_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("one item is refused")
        return original(*args, **kwargs)

    setattr(view, method, second_fails)
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert view.reverted == 0 and summary.failed_total == 1 and "one item is refused" in summary.failed[0][1]
    assert summary.functions_created == 9 and len(view.functions) == 9


def test_an_internal_failure_outside_the_view_calls_still_reverts_everything(archs, monkeypatch):
    """Only single view changes degrade; a defect of the pass itself still undoes the whole step."""
    view = _view(archs)
    before = (view.read(section_start(view, "kprobe/do_sys_open"), 392), dict(view.comments), list(view.tags))

    def broken(*args, **kwargs):
        raise RuntimeError("report bug")

    monkeypatch.setattr(adapter, "json_report", broken)
    with pytest.raises(RuntimeError, match="report bug"):
        adapter.annotate(view, adapter.AnnotateOptions())
    after = (view.read(section_start(view, "kprobe/do_sys_open"), 392), dict(view.comments), list(view.tags))
    assert after == before and view.reverted == 1 and not view.functions


def test_progress_is_reported(archs):
    view = _view(archs)
    seen = []
    adapter.annotate(view, adapter.AnnotateOptions(), progress=seen.append)
    assert seen == ["Reading the object", "Finding programs and maps", "Annotating the view"]


# reading and mapping


def test_read_object_bytes(archs):
    view = _view(archs)
    assert adapter.read_object_bytes(view) == object_bytes("el_v4")
    raw = bn.BinaryView(b"abc", view_type="Raw")
    assert adapter.read_object_bytes(raw) == b"abc"
    short = bn.BinaryView(b"abcdef", view_type="Raw")
    short.read = lambda addr, length: b"ab"
    with pytest.raises(ParseError, match="only 2"):
        adapter.read_object_bytes(short)


def test_read_object_bytes_refuses_huge_files(monkeypatch):
    monkeypatch.setattr(elf_records, "MAX_INPUT", 2)
    with pytest.raises(ParseError, match="more than"):
        adapter.read_object_bytes(bn.BinaryView(b"abc", view_type="Raw"))


def test_not_an_elf_file(archs):
    raw = bn.BinaryView(insn(0x95) * 4, arch=archs[0], view_type="Raw")
    with pytest.raises(ParseError, match="not an ELF"):
        adapter.annotate(raw, adapter.AnnotateOptions())


def test_section_map_by_name_offset_and_duplicates(archs):
    data = object_bytes("el_v4")
    elf = elf_records.parse_elf(data)
    view = _view(archs)
    sections = adapter.SectionMap(view, elf)
    xdp = elf.section_named("xdp")
    assert sections(xdp.index) == section_start(view, "xdp") and sections(None) is None and sections(0) is None
    assert sections(elf.section_named(".BTF").index) is None
    renamed = bn.BinaryView(data, sections=[], mapping=[(0x9000, xdp.offset, xdp.size)])
    assert adapter.SectionMap(renamed, elf)(xdp.index) == 0x9000
    duplicated = elf_records.ElfFile(elf.elf_class, elf.big_endian, elf.etype, elf.machine,
                                     elf.sections + (elf.sections[xdp.index],), elf.symbols, elf.relocations, ())
    by_offset = adapter.SectionMap(view, duplicated)
    assert by_offset(xdp.index) == section_start(view, "xdp")  # found through the file offset instead


def test_kfunc_stubs_for_btf_ids_and_their_span_limit(archs, monkeypatch):
    builder = __import__("elfgen").ElfBuilder()
    builder.section("xdp", insn(0x85, 0, 2, imm=100) + insn(0x85, 0, 2, imm=103) + insn(0x95))
    data = builder.build().data
    view = object_view(data, arch=archs[0], platform=adapter.registration().platforms["ebpf"])
    result = adapter.annotate(view, adapter.AnnotateOptions())
    assert view.get_symbol_at(isa.kfunc_address(103)).name == "kfunc_103" and result.summary.extern_stubs == 2
    assert view.get_section_by_name(adapter.KFUNC_SECTION).length == 4 * 8
    monkeypatch.setattr(adapter, "MAX_KFUNC_SPAN", 2)
    wide = object_view(data, arch=archs[0])
    result = adapter.annotate(wide, adapter.AnnotateOptions())
    assert any("no kfunc stubs" in note for note in result.summary.notes)


def test_helper_types(archs):
    little, _big = archs
    proto = helpers.parse_prototype("long bpf_x(u64 *a, const char *b, struct s **c, int d)")
    built = adapter.helper_type(proto, little.default_calling_convention)
    assert str(built) == "int64_t (uint64_t* a, int8_t* b, struct s** c, int32_t d)"
    assert str(adapter.helper_type(helpers.parse_prototype("void bpf_y(void)"))) == "void ()"


def test_is_ebpf_view_and_btf_hint(archs, monkeypatch):
    assert adapter.is_ebpf_view(_view(archs)) and not adapter.is_ebpf_view(bn.BinaryView(b""))
    assert "not loaded" in adapter.btf_hint()
    monkeypatch.setitem(sys.modules, "somewhere.btf_import.plugin", types.ModuleType("x"))
    assert "Import BTF from View" in adapter.btf_hint()


def test_messages_reports_and_logging():
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", adapter.LOGGER)
    adapter.show_message("t", "x", error=True)
    adapter.show_message("t", "y", warning=True)
    adapter.show_message("t", "z")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                           bn.MessageBoxIcon.InformationIcon]
    view = bn.BinaryView(b"")
    adapter.show_report(view, "t", "# md", "plain")
    assert bn.REPORTS == [] and bn.LOG[-1][1] == "plain"
    bn.STATE["ui"] = True
    adapter.show_report(view, "t", "# md", "plain")
    assert bn.REPORTS[-1][:3] == (view, "t", "# md")


def test_ui_enabled_survives_a_broken_core(monkeypatch):
    monkeypatch.setattr(bn, "core_ui_enabled", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert adapter.ui_enabled() is False


# relocated local calls


def _lift_at(arch, view, address: int):
    """The LLIL of the instruction at ``address``, lifted for a function of ``view`` (as Binary Ninja does)."""
    il = bn.LowLevelILFunction(arch, bn.Function(view, address))
    arch.get_instruction_low_level_il(view.read(address, 16), address, il)
    return il.instructions


@pytest.mark.parametrize("name", ["el_v4", "eb_v4"])
def test_relocated_local_calls_lift_to_their_target(archs, name):
    """In an un-annotated object a static call's immediate is .text-relative: the lifted call follows the
    relocation, before and after the annotation applies it, and no wrong CallDestination is reported."""
    view = _view(archs, name)
    arch = archs[1] if name.startswith("eb") else archs[0]
    text = section_start(view, ".text")
    call = section_start(view, "kprobe/do_sys_open") + 0xF8
    late = section_start(view, "fentry/tcp_connect") + 0x10
    for address in (call, late):
        data = view.read(address, 16)
        assert isa.decode(data, address, arch.big_endian).target != text + 0x20  # the PC-relative misreading
        assert arch.get_instruction_info(data, address).branches == []
        assert _lift_at(arch, view, address) == [("call", ("const_pointer", 8, text + 0x20))]
    sites = adapter.annotate(view, adapter.AnnotateOptions(), apply=False).sites
    calls = [s for s in sites if s.kind in ("call", "extern_call")]
    expected = {}
    for site in calls:
        address = section_start(view, site.section_name) + site.offset
        expected[address] = (section_start(view, ".text") + site.target_offset if site.kind == "call"
                              else isa.UNRESOLVED_CALL)
        assert _lift_at(arch, view, address) == [("call", ("const_pointer", 8, expected[address]))]
    adapter.annotate(view, adapter.AnnotateOptions())  # the patched calls are PC-relative now: same targets
    for address, target in expected.items():
        decoded = isa.decode(view.read(address, 16), address, arch.big_endian)
        if decoded.kind == "call_local":
            assert decoded.target == target and _lift_at(arch, view, address) == [
                ("call", ("const_pointer", 8, target))]


def test_local_calls_without_a_relocation_stay_pc_relative(archs, monkeypatch):
    little = archs[0]
    builder = __import__("elfgen").ElfBuilder()
    builder.section("xdp", insn(0x85, 0, 1, imm=1) + insn(0x95) + insn(0x95))
    view = object_view(builder.build().data, arch=little)
    start = section_start(view, "xdp")
    assert _lift_at(little, view, start) == [("call", ("const_pointer", 8, start + 16))]
    raw = bn.BinaryView(insn(0x85, 0, 1, imm=1) + insn(0x95) * 2, arch=little, view_type="Raw")
    assert _lift_at(little, raw, 0) == [("call", ("const_pointer", 8, 16))]
    assert adapter.relocated_call_targets(raw) == {}
    # No source function (bytes lifted by a script or another plugin): the view, so its relocations, are unknown,
    # and the encoded immediate is not a fact (the full-sweep provenance rule): the call lifts as unresolved.
    detached = bn.LowLevelILFunction(little)
    little.get_instruction_low_level_il(insn(0x85, 0, 1, imm=1), 0x40, detached)
    assert detached.instructions == [("call", ("const_pointer", 8, isa.UNRESOLVED_CALL))]

    class Broken:
        @property
        def source_function(self):
            raise RuntimeError("no function")

    assert adapter._view_of(Broken()) is None
    unreadable = _view(archs)
    unreadable.parent_view.read = lambda addr, length: b""
    assert adapter.relocated_call_targets(unreadable) == {}
    assert any(level == "warn" and "lifted as PC-relative" in text for level, text, _l in bn.LOG)


def test_call_targets_are_cached_per_view_and_bounded(archs, monkeypatch):
    computed = []
    real = adapter._compute_call_targets
    monkeypatch.setattr(adapter, "_compute_call_targets", lambda bv: computed.append(bv) or real(bv))
    monkeypatch.setattr(adapter, "MAX_CACHED_VIEWS", 2)
    first, second, third = _view(archs), _view(archs), _view(archs)
    assert adapter.relocated_call_targets(first) is adapter.relocated_call_targets(first)
    adapter.relocated_call_targets(second)
    adapter.relocated_call_targets(first)  # most recently used again
    adapter.relocated_call_targets(third)  # evicts second
    assert len(adapter._CALL_TARGETS) == 2 and computed == [first, second, third]
    adapter.relocated_call_targets(second)
    assert computed[-1] is second
    nameless = types.SimpleNamespace(file=None, parent_view=None, length=0, start=0, read=lambda a, n: b"")
    assert adapter._cache_key(nameless)[0] == "object"


def test_local_call_text_carries_no_address(archs):
    little, _big = archs
    tokens, _length = little.get_instruction_text(insn(0x85, 0, 1, imm=3), 0x40)
    assert "".join(t.text for t in tokens) == "call pc+3"
    assert tokens[-1].type == bn.InstructionTextTokenType.IntegerToken and tokens[-1].value == 3
    assert not [t for t in tokens if t.type == bn.InstructionTextTokenType.CodeRelativeAddressToken]


# what a second pass keeps


def test_a_second_pass_keeps_the_users_names_types_and_tags(archs):
    view = _view(archs)
    adapter.annotate(view, adapter.AnnotateOptions())
    trace_open = section_start(view, "kprobe/do_sys_open")
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, trace_open, "my_renamed_probe"))
    lookup = isa.helper_address(1)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ExternalSymbol, lookup, "my_lookup"))
    view.define_user_data_var(lookup, bn.Type.int(4, False))
    tags = list(view.tags)
    again = adapter.annotate(view, adapter.AnnotateOptions())
    assert view.get_symbol_at(trace_open).name == "my_renamed_probe"
    assert view.get_symbol_at(lookup).name == "my_lookup" and str(view.data_vars[lookup]) == "uint32_t"
    assert view.tags == tags and again.summary.tags_added == 0 and again.summary.symbols_defined == 0


def test_loader_symbols_and_analysis_types_are_replaced(archs):
    """Auto symbols (from the ELF loader) and auto data variables are the pass's to replace; user ones are not."""
    view = _view(archs)
    trace_open = section_start(view, "kprobe/do_sys_open")
    view.define_auto_symbol_for_test(bn.SymbolType.FunctionSymbol, trace_open, "kprobe_do_sys_open")
    lookup = isa.helper_address(1)
    view.define_auto_data_var_for_test(lookup, bn.Type.int(8, False))
    xdp = section_start(view, "xdp")
    view.define_auto_symbol_for_test(bn.SymbolType.FunctionSymbol, xdp, "xdp_pass")  # already right: kept
    adapter.annotate(view, adapter.AnnotateOptions())
    assert view.get_symbol_at(trace_open).name == "trace_open" and not view.get_symbol_at(trace_open).auto
    assert view.get_symbol_at(xdp).auto and view.get_data_var_at(lookup).auto_discovered is False
    assert str(view.data_vars[lookup]) == "void* (struct bpf_map* map, void* key)"


def test_annotate_passes_cancellation_to_the_relocation_phases(archs, monkeypatch):
    from arch_linux_ebpf.core import relocs

    seen = {}
    real_join, real_plan = relocs.join, relocs.iter_patches  # the pass streams the patches (one at a time)
    monkeypatch.setattr(relocs, "join", lambda data, elf, cancelled=None: seen.setdefault("join", cancelled)
                        and real_join(data, elf, cancelled))
    monkeypatch.setattr(relocs, "iter_patches", lambda *args: seen.setdefault("plan", args[-1]) and real_plan(*args))
    check = lambda: False  # noqa: E731
    adapter.annotate(_view(archs), adapter.AnnotateOptions(), cancelled=check)
    assert seen == {"join": check, "plan": check}


# review fixes


def test_relocation_sites_in_unmapped_sections_are_noted(archs):
    view = _view(archs, skip=("kprobe/do_sys_open",))
    result = adapter.annotate(view, adapter.AnnotateOptions())
    notes = [n for n in result.summary.notes if "relocation sites lie in sections that are not mapped" in n]
    assert len(notes) == 1 and int(notes[0].split()[0]) > 0
    assert any(level == "warn" and notes[0] in text for level, text, _l in bn.LOG)
    mapped = adapter.annotate(_view(archs), adapter.AnnotateOptions())
    assert not any("relocation sites lie in sections" in n for n in mapped.summary.notes)


def test_a_failing_analysis_update_keeps_the_committed_annotation(archs):
    view = _view(archs)

    def broken():
        raise RuntimeError("analysis is shutting down")

    view.update_analysis = broken
    result = adapter.annotate(view, adapter.AnnotateOptions())
    assert result.summary.functions_created == 9 and view.functions and view.reverted == 0
    assert any("analysis update could not be started (analysis is shutting down)" in n for n in result.summary.notes)


def test_the_stored_report_is_bounded_and_the_cut_is_logged(archs, monkeypatch):
    from arch_linux_ebpf.core import report

    monkeypatch.setattr(report, "MAX_JSON_ITEMS", 2)
    view = _view(archs)
    adapter.annotate(view, adapter.AnnotateOptions())
    stored = view.query_metadata(adapter.METADATA_KEY)
    assert len(stored["relocations"]) == 2 and stored["relocations_total"] > 2
    assert any(level == "warn" and "the stored JSON report is cut: relocations:" in text for level, text, _l in bn.LOG)


def test_concurrent_lifts_read_the_relocations_once(archs, monkeypatch):
    import threading

    view = _view(archs)
    started, release = threading.Event(), threading.Event()
    computed = []
    real = adapter._compute_call_targets

    def slow(bv):
        computed.append(bv)
        started.set()
        release.wait()
        return real(bv)

    def lift_first():
        try:
            results.append(adapter.relocated_call_targets(view))
        finally:  # also when it failed: the main thread never waits on a clock for it
            started.set()

    monkeypatch.setattr(adapter, "_compute_call_targets", slow)
    results = []
    first = threading.Thread(target=lift_first, daemon=True)
    first.start()
    started.wait()  # no deadline: set by the computation, or by the thread's end if it failed earlier
    assert computed == [view]
    others = [threading.Thread(target=lambda: results.append(adapter.relocated_call_targets(view)), daemon=True)
              for _i in range(3)]
    for thread in others:
        thread.start()
    release.set()
    for thread in [first] + others:
        thread.join()
    assert len(computed) == 1 and len(results) == 4 and all(r is results[0] for r in results)
    assert results[0] and not adapter._CALL_TARGETS_PENDING


def test_a_failing_computation_releases_the_waiting_lifts(archs, monkeypatch):
    view = _view(archs)
    calls = []

    def boom(bv):
        calls.append(bv)
        raise KeyboardInterrupt  # not an Exception: _compute_call_targets cannot catch it

    monkeypatch.setattr(adapter, "_compute_call_targets", boom)
    with pytest.raises(KeyboardInterrupt):
        adapter.relocated_call_targets(view)
    assert not adapter._CALL_TARGETS_PENDING and not adapter._CALL_TARGETS and len(calls) == 1
    monkeypatch.setattr(adapter, "_compute_call_targets", lambda bv: calls.append(bv) or {8: 16})
    assert adapter.relocated_call_targets(view) == {8: 16} and len(calls) == 2  # not cached: computed again


# second inspection fixes


def test_cancelling_at_every_poll_reverts_the_pass(archs):
    """Fault injection over every cancellation poll of a pass: whichever poll says "cancel", the pass raises
    AnalysisCancelled and leaves the view as it was."""
    polls = []
    adapter.annotate(_view(archs), adapter.AnnotateOptions(), cancelled=lambda: polls.append(1) and False)
    assert len(polls) > 5
    for stop in range(len(polls)):
        view = _view(archs)
        count = []
        with pytest.raises(AnalysisCancelled):
            adapter.annotate(view, adapter.AnnotateOptions(), cancelled=lambda: count.append(1) or len(count) > stop)
        assert view.reverted == view.undo_groups and not view.functions and not view.comments, stop
        with pytest.raises(KeyError):
            view.query_metadata(adapter.METADATA_KEY)


def test_stub_creation_polls_cancellation(archs):
    code = b"".join(insn(0x85, 0, 0, imm=helper_id) for helper_id in range(1, 600)) + insn(0x95)
    builder = __import__("elfgen").ElfBuilder()
    builder.section("xdp", code)
    view = object_view(builder.build().data, arch=archs[0], platform=adapter.registration().platforms["ebpf"])
    defined = []
    real = view.define_user_symbol
    view.define_user_symbol = lambda symbol: defined.append(symbol) or real(symbol)
    with pytest.raises(AnalysisCancelled, match="helper stubs"):
        adapter.annotate(view, adapter.AnnotateOptions(), cancelled=lambda: len(defined) >= 300)
    assert len(defined) == 512 and view.reverted == 1  # stopped at the first poll after the 300th stub
    kfuncs = b"".join(insn(0x85, 0, 2, imm=kfunc_id) for kfunc_id in range(1, 600)) + insn(0x95)
    builder = __import__("elfgen").ElfBuilder()
    builder.section("xdp", kfuncs)
    view = object_view(builder.build().data, arch=archs[0], platform=adapter.registration().platforms["ebpf"])
    real_kfunc = view.define_user_symbol
    defined.clear()
    view.define_user_symbol = lambda symbol: defined.append(symbol) or real_kfunc(symbol)
    with pytest.raises(AnalysisCancelled, match="kfunc stubs"):
        adapter.annotate(view, adapter.AnnotateOptions(), cancelled=lambda: len(defined) >= 10)
    assert len(defined) == 256 and view.reverted == 1


def test_functions_binary_ninja_refuses_are_noted(archs):
    view = _view(archs)
    view.create_user_function = lambda address, platform=None: None
    result = adapter.annotate(view, adapter.AnnotateOptions())
    programs = len(result.info.programs)
    notes = [n for n in result.summary.notes if n.startswith("Binary Ninja did not create")]
    assert result.summary.functions_created == 0 and len(notes) == 1
    assert notes[0].startswith(f"Binary Ninja did not create {programs} program functions (")
    assert notes[0].count(" at 0x") == min(programs, adapter.MAX_NAMED_FAILURES)
    assert notes[0].endswith(", ...)") == (programs > adapter.MAX_NAMED_FAILURES)
    assert any(level == "warn" and text == notes[0] for level, text, _l in bn.LOG)


def test_an_aborted_analysis_stops_the_relocation_read_and_is_not_cached(archs):
    view = _view(archs)
    view.analysis_aborted = True
    assert adapter.relocated_call_targets(view) == {}
    assert not adapter._CALL_TARGETS and not adapter._CALL_TARGETS_PENDING
    assert any(level == "warn" and "analysis was aborted" in text for level, text, _l in bn.LOG)
    view.analysis_aborted = False
    targets = adapter.relocated_call_targets(view)
    assert targets and adapter.relocated_call_targets(view) is targets
    broken = _view(archs)
    type(broken).analysis_is_aborted  # the property exists on the fake, as in Binary Ninja
    assert adapter._analysis_aborted(types.SimpleNamespace())() is False

    class Failing:
        @property
        def analysis_is_aborted(self):
            raise RuntimeError("closed")

    assert adapter._analysis_aborted(Failing())() is False


# third inspection fixes


@pytest.mark.parametrize("name", ["el_v4", "eb_v4"])
def test_relocated_loads_lift_to_their_target_before_annotation(archs, name):
    """An un-annotated LD_IMM64 holds only the offset inside its target: the lifted value comes from the
    relocation (the same address the annotation then writes), and an extern variable lifts as unimplemented."""
    view = _view(archs, name)
    arch = archs[1] if name.startswith("eb") else archs[0]
    sites = adapter.annotate(view, adapter.AnnotateOptions(), apply=False).sites
    loads = [s for s in sites if s.kind in ("map", "data")]
    assert loads
    for site in loads:
        address = section_start(view, site.section_name) + site.offset
        target = section_start(view, elf_section_name(site)) + site.target_offset
        lifted = _lift_at(arch, view, address)
        assert len(lifted) == 1 and lifted[0][0] == "set_reg" and lifted[0][3] == ("const_pointer", 8, target)
    adapter.annotate(view, adapter.AnnotateOptions())
    for site in loads:
        address = section_start(view, site.section_name) + site.offset
        target = section_start(view, elf_section_name(site)) + site.target_offset
        assert _lift_at(arch, view, address)[0][3] == ("const_pointer", 8, target)
    builder = __import__("elfgen").ElfBuilder()
    builder.section("xdp", ld_imm64(1, 0) + insn(0x95))
    builder.rel("xdp", 0, 1, builder.symbol("kvar", 0, type=0))
    extern = object_view(builder.build().data, arch=archs[0])
    assert _lift_at(archs[0], extern, section_start(extern, "xdp")) == [("set_reg", 8, "r1", ("unimplemented",))]


def elf_section_name(site) -> str:
    return elf_records.parse_elf(object_bytes("el_v4")).section(site.target_section).name


def test_the_lifting_cache_is_bounded_by_its_site_count(archs, monkeypatch):
    monkeypatch.setattr(adapter, "MAX_CACHED_SITES", 1)
    first, second = _view(archs), _view(archs)
    adapter.relocated_call_targets(first)
    adapter.relocated_call_targets(second)
    assert list(adapter._CALL_TARGETS) == [adapter._cache_key(second)]  # one view is always kept
    assert adapter._cached_size({1: 2}) == 1 and adapter.RelocatedTargets({1: 2}, {3: None}).size == 2


def test_read_only_data_references_are_noted_as_compiled_defaults(archs):
    view = _view(archs)
    result = adapter.annotate(view, adapter.AnnotateOptions())
    notes = [n for n in result.summary.notes if "read-only data (.rodata)" in n]
    assert len(notes) == 1 and notes[0].startswith("2 LD_IMM64 references")
    filter_pid = next(s for s in result.sites if s.target_name == "filter_pid")
    address = section_start(view, filter_pid.section_name) + filter_pid.offset
    assert "compiled default" in view.get_comment_at(address)
    report_only = adapter.annotate(_view(archs), adapter.AnnotateOptions(), apply=False)
    assert any("read-only data (.rodata)" in n for n in report_only.summary.notes)


def test_a_direct_kfunc_call_and_an_extern_never_share_a_stub(archs):
    builder = __import__("elfgen").ElfBuilder()
    builder.section("xdp", insn(0x85, 0, 2, imm=1) + insn(0x85, 0, 1, imm=-1) + insn(0x95))
    builder.rel("xdp", 8, 10, builder.symbol("bpf_obj_drop", 0, type=0))
    view = object_view(builder.build().data, arch=archs[0], platform=adapter.registration().platforms["ebpf"])
    adapter.annotate(view, adapter.AnnotateOptions())
    start = section_start(view, "xdp")
    patched = isa.decode(view.read(start + 8, 8), start + 8)
    assert patched.kind == "call_kfunc" and patched.imm == 2
    assert view.get_symbol_at(isa.kfunc_address(1)).name == "kfunc_1"
    assert view.get_symbol_at(isa.kfunc_address(2)).name == "bpf_obj_drop"


def test_a_failing_section_lookup_is_noted_not_fatal(archs):
    view = _view(archs)

    def broken(name):
        raise RuntimeError("view closing")

    view.get_section_by_name = broken
    view.get_address_for_data_offset = lambda offset: (_ for _ in ()).throw(RuntimeError("view closing"))
    for apply in (False, True):
        result = adapter.annotate(view, adapter.AnnotateOptions(create_stubs=False), apply=apply)
        assert any("could not be read (view closing)" in n for n in result.summary.notes)
    assert view.reverted == 0


def test_a_failing_stub_section_skips_its_stubs_only(archs):
    view = _view(archs)
    view.add_user_section = lambda *args: (_ for _ in ()).throw(RuntimeError("no room"))
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert summary.helper_stubs == 0 and summary.extern_stubs == 0 and summary.functions_created == 9
    assert any(f"the stub section {adapter.HELPER_SECTION} could not be created" in n for n in summary.notes)
    assert any(f"the stub section {adapter.KFUNC_SECTION} could not be created" in n for n in summary.notes)


def test_failures_beyond_the_log_limit_are_only_counted(archs, monkeypatch):
    monkeypatch.setattr(adapter, "MAX_LOGGED_FAILURES", 2)
    view = _view(archs)
    view.set_comment_at = lambda *args: (_ for _ in ()).throw(RuntimeError("refused"))
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    logged = [t for level, t, _l in bn.LOG if level == "warn" and "commenting the relocation failed" in t]
    assert len(logged) == 2 and summary.failed_total > 2 and summary.comments == 0


def test_a_cancelled_pass_carries_its_annotation(archs):
    view = _view(archs)
    with pytest.raises(AnalysisCancelled) as caught:
        adapter.annotate(view, adapter.AnnotateOptions(), cancelled=lambda: view.undo_groups > 0)
    assert caught.value.annotation.summary.cancelled and view.reverted == 1


def test_a_broken_platform_lookup_falls_back(archs):
    class Broken:
        arch = None

        @property
        def platform(self):
            raise RuntimeError("closed")

    assert adapter._platform_for(Broken()) is None


def test_apply_patches_accepts_plain_patch_records(archs):
    from arch_linux_ebpf.core import relocs
    from arch_linux_ebpf.core.report import ApplySummary

    view = _view(archs)
    data = object_bytes("el_v4")
    elf = elf_records.parse_elf(data)
    sites, _o, _w = relocs.join(data, elf)
    sections = adapter.SectionMap(view, elf)
    patches, _skipped = relocs.plan_patches(data, elf, sites, sections, relocs.extern_slots(sites))
    summary = ApplySummary(report_only=False)
    adapter._apply_patches(view, patches, sections, summary, None)
    assert summary.patches_applied == len(patches) and not summary.failed


# fourth inspection fixes


def _filter_pid_address(view) -> int:
    elf = elf_records.parse_elf(object_bytes("el_v4"))
    symbol = next(s for s in elf.symbols if s.name == "filter_pid")
    return section_start(view, elf.section(symbol.shndx).name) + symbol.value


def test_read_only_globals_are_typed_volatile_once(archs):
    """`const volatile` globals: the annotation types each referenced read-only global volatile (so Binary Ninja
    does not fold the compiled default), as part of the one undo step; a second pass changes and counts nothing."""
    view = _view(archs)
    result = adapter.annotate(view, adapter.AnnotateOptions())
    address = _filter_pid_address(view)
    var = view.get_data_var_at(address)
    assert var.type.volatile and str(var.type) == "volatile uint32_t" and not var.auto_discovered
    assert result.summary.read_only_marked >= 1 and view.undo_groups == 1
    stored = view.query_metadata(adapter.METADATA_KEY)
    assert stored["changes"]["read_only_marked"] == result.summary.read_only_marked
    again = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert (again.data_refs, again.helper_stubs, again.extern_stubs, again.read_only_marked) == (0, 0, 0, 0)
    assert (again.functions_created, again.symbols_defined, again.tags_added, again.comments,
            again.patches_applied) == (0, 0, 0, 0, 0)
    for counter in ("data_refs", "helper_stubs", "extern_stubs"):
        assert getattr(result.summary, counter) > 0, counter


def test_a_user_type_on_a_read_only_global_is_kept_and_noted(archs):
    view = _view(archs)
    address = _filter_pid_address(view)
    view.define_user_data_var(address, bn.Type.int(4, False))
    summary = adapter.annotate(view, adapter.AnnotateOptions()).summary
    assert str(view.data_vars[address]) == "uint32_t"
    assert any(n.startswith("1 read-only globals keep a type the user set") for n in summary.notes)
    assert any(level == "warn" and "keep a type the user set" in text for level, text, _l in bn.LOG)
    volatile_view = _view(archs)
    adapter.annotate(volatile_view, adapter.AnnotateOptions())
    assert adapter._is_volatile(volatile_view.data_vars[_filter_pid_address(volatile_view)])

    class Broken:
        @property
        def volatile(self):
            raise RuntimeError("closed")

    assert adapter._is_volatile(Broken()) is False
    assert str(adapter._volatile_type(12)) == "volatile uint8_t[0xc]"


def test_read_only_globals_are_typed_volatile_before_any_annotation(archs):
    """Opening the object (the view-finalized task) defines analysis (auto) volatile variables from the
    relocations the lifter reads, so the IL never shows the compiled default as the run-time value; the
    annotation then makes them user variables; the lifted LD_IMM64 still points at the global."""
    view = _view(archs)
    address = _filter_pid_address(view)
    view.define_auto_data_var_for_test(address, bn.Type.int(4, False))  # what the ELF loader would define
    summary = adapter.mark_read_only_data_of_view(view)
    var = view.get_data_var_at(address)
    assert var.type.volatile and var.auto_discovered and summary.read_only_marked >= 1
    assert view.undo_groups == 0 and not view.functions  # not a user edit
    assert adapter.mark_read_only_data_of_view(view).read_only_marked == 0  # nothing new the second time
    targets = adapter.relocated_call_targets(view)
    assert (address, 4) in targets.read_only
    result = adapter.annotate(view, adapter.AnnotateOptions())
    assert not view.get_data_var_at(address).auto_discovered and result.summary.read_only_marked >= 1
    user = _view(archs)
    user.define_user_data_var(_filter_pid_address(user), bn.Type.int(4, False))
    adapter.mark_read_only_data_of_view(user)
    assert str(user.data_vars[_filter_pid_address(user)]) == "uint32_t"  # the user's type is kept


@pytest.mark.parametrize("value", [12345, 20000, 30000, 0x4241])
def test_a_read_only_integer_that_looks_like_a_short_string_stays_an_integer(archs, value):
    """A `const volatile` u32 whose little-endian bytes are two printable characters and NUL padding (12345 is
    "90\\0\\0") is typed an unsigned integer, both on open and by the annotation, never a char array."""
    data = bytearray(object_bytes("el_v4"))
    elf = elf_records.parse_elf(bytes(data))
    symbol = next(s for s in elf.symbols if s.name == "filter_pid")
    assert symbol.size == 4
    at = elf.section(symbol.shndx).offset + symbol.value
    data[at:at + 4] = value.to_bytes(4, "little")
    arch = archs[0]
    platform = adapter.registration().platforms[arch.name]
    for annotate in (False, True):
        view = object_view(bytes(data), arch=arch, platform=platform)
        address = _filter_pid_address(view)
        if annotate:
            adapter.annotate(view, adapter.AnnotateOptions())
        else:
            assert adapter.mark_read_only_data_of_view(view).read_only_marked >= 1
        assert str(view.get_data_var_at(address).type) == "volatile uint32_t", (value, annotate)


@pytest.mark.parametrize("method", ["get_data_var_at", "define_data_var"])
def test_marking_before_annotation_degrades_per_global(archs, method):
    """Fault injection: a view call that raises skips that global only, is logged at warning level, and never
    escapes the task."""
    view = _view(archs)

    def broken(*args, **kwargs):
        raise RuntimeError(f"{method} broke")

    setattr(view, method, broken)
    summary = adapter.mark_read_only_data_of_view(view)
    assert summary.failed_total >= 1 and summary.read_only_marked == 0
    assert any(level == "warn" and f"{method} broke" in text for level, text, _l in bn.LOG)
    assert any(level == "warn" and "could not be marked volatile" in text for level, text, _l in bn.LOG)
    with pytest.raises(AnalysisCancelled):
        adapter.mark_read_only_data_of_view(_view(archs), cancelled=lambda: True)


def _relocation_table_moved_out(data: bytes, name: str) -> bytes:
    elf = elf_records.parse_elf(data)
    index = elf.section_named(name).index
    shoff = int.from_bytes(data[0x28:0x30], "little")
    patched = bytearray(data)
    patched[shoff + 64 * index + 24:shoff + 64 * index + 32] = (len(data) + 0x1000).to_bytes(8, "little")
    return bytes(patched)


def test_the_lifting_path_logs_what_it_cannot_read(archs):
    """The inspection's reproduction: a relocation table outside the input used to be dropped silently by the
    lifting path (its calls and loads lifted from the encoded bytes); now it is logged at warning level."""
    data = _relocation_table_moved_out(object_bytes("el_v4"), ".relkprobe/do_sys_open")
    view = object_view(data, arch=archs[0])
    targets = adapter.relocated_call_targets(view)
    warns = [text for level, text, _l in bn.LOG if level == "warn"]
    assert any("problems while the relocations were read for lifting" in t for t in warns)
    assert any("lifting: relocation table '.relkprobe/do_sys_open' lies outside the input" in t for t in warns)
    kprobe = section_start(view, "kprobe/do_sys_open")
    assert not any(kprobe <= address < kprobe + 0x200 for address in targets)
    bn.LOG.clear()
    adapter.relocated_call_targets(view)  # cached: logged once per view
    assert not bn.LOG
    clean = _view(archs)
    adapter.relocated_call_targets(clean)
    assert not any("lifting" in text for _level, text, _l in bn.LOG)


def test_lifting_problems_are_logged_bounded(archs, monkeypatch):
    from arch_linux_ebpf.core.errors import BoundedNotes

    monkeypatch.setattr(adapter, "MAX_LOGGED_PROBLEMS", 3)
    adapter._log_lifting_problems("x.o", BoundedNotes(initial=[f"p{i}" for i in range(10)]))
    warns = [text for level, text, _l in bn.LOG if level == "warn"]
    assert len(warns) == 5 and warns[0].startswith("x.o: 10 problems") and warns[-1] == \
        "x.o: 7 more lifting problems are not logged (see the report)"


def test_a_rebased_view_and_a_reused_object_id_are_not_served_stale_targets(archs, monkeypatch):
    computed = []
    real = adapter._compute_call_targets
    monkeypatch.setattr(adapter, "_compute_call_targets", lambda bv: computed.append(bv) or real(bv))
    view = _view(archs)
    first = adapter.relocated_call_targets(view)
    rebased = _view(archs, base=0x40000)
    rebased.file = view.file  # same file and session, other addresses (as BinaryView.rebase gives)
    rebased._start = 0x40000
    second = adapter.relocated_call_targets(rebased)
    assert computed == [view, rebased] and set(first).isdisjoint(second)
    assert adapter.relocated_call_targets(view) is first
    nameless = _view(archs)
    nameless.file = types.SimpleNamespace(filename="x.o")  # no session id: cached by object id
    targets = adapter.relocated_call_targets(nameless)
    assert adapter.relocated_call_targets(nameless) is targets and targets.owner() is nameless
    key = adapter._cache_key(nameless)
    stale = adapter.RelocatedTargets({1: 2})
    adapter._CALL_TARGETS[key] = stale  # an entry of a collected view whose id was reused
    assert adapter.relocated_call_targets(nameless) is not stale
    adapter.forget_relocated_targets(view)
    assert adapter._cache_key(view) not in adapter._CALL_TARGETS

    class Unsized:
        file = None

        @property
        def start(self):
            raise RuntimeError("closed")

    assert adapter._cache_key(Unsized())[2:] == (None, None) and adapter._weak(1) is None


def test_annotation_drops_the_cached_targets(archs):
    view = _view(archs)
    adapter.relocated_call_targets(view)
    adapter.annotate(view, adapter.AnnotateOptions())
    assert adapter._cache_key(view) not in adapter._CALL_TARGETS


def test_an_aborted_read_is_not_repeated_while_the_analysis_stays_aborted(archs, monkeypatch):
    monkeypatch.setattr(adapter, "_ABORTED", type(adapter._ABORTED)())
    monkeypatch.setattr(adapter, "MAX_CACHED_VIEWS", 2)
    reads = []
    real = adapter.read_object_bytes
    monkeypatch.setattr(adapter, "read_object_bytes", lambda bv, *a, **k: reads.append(bv) or real(bv, *a, **k))
    view = _view(archs)
    view.analysis_aborted = True
    for _attempt in range(5):
        assert adapter.relocated_call_targets(view) == {}
    assert len(reads) == 1 and sum("analysis was aborted" in t for _l, t, _g in bn.LOG) == 1
    view.analysis_aborted = False
    assert adapter.relocated_call_targets(view) and len(reads) == 2 and not adapter._ABORTED
    for _index in range(3):
        other = _view(archs)
        other.analysis_aborted = True
        adapter.relocated_call_targets(other)
    assert len(adapter._ABORTED) == 2


def test_a_cancelled_task_stops_the_relocation_read(archs, monkeypatch):
    """The open-time task's cancel flag reaches the file read and join (not only the marking loop), and a
    cancelled read is neither cached nor taken for an aborted analysis."""
    monkeypatch.setattr(adapter, "_ABORTED", type(adapter._ABORTED)())
    joins = []
    real_join = adapter.relocs.join
    monkeypatch.setattr(adapter.relocs, "join", lambda *a, **k: joins.append(1) or real_join(*a, **k))
    view = _view(archs)
    polls = []

    def cancelled() -> bool:
        polls.append(1)
        return len(polls) > 1  # not at the entry check: during the read of the ELF tables

    with pytest.raises(AnalysisCancelled):
        adapter.mark_read_only_data_of_view(view, cancelled)
    key = adapter._cache_key(view)
    assert len(polls) >= 2 and not joins and key not in adapter._CALL_TARGETS and key not in adapter._ABORTED
    assert key not in adapter._CALL_TARGETS_PENDING
    with pytest.raises(AnalysisCancelled):
        adapter.relocated_call_targets(view, lambda: True)  # cancelled before anything is read
    assert not joins
    summary = adapter.mark_read_only_data_of_view(view, lambda: False)  # not cancelled: read once and cached
    assert summary.read_only_marked >= 1 and joins == [1] and key in adapter._CALL_TARGETS

    def broken() -> bool:
        raise RuntimeError("flag gone")

    assert adapter._asked_to_stop(broken) is False and adapter._asked_to_stop(None) is False


def test_a_cancelled_task_does_not_wait_for_another_threads_read(archs, monkeypatch):
    import threading
    monkeypatch.setattr(adapter, "PENDING_POLL_SECONDS", 0.001)
    view = _view(archs)
    key = adapter._cache_key(view)
    busy = threading.Event()  # another thread's read that never ends here
    monkeypatch.setitem(adapter._CALL_TARGETS_PENDING, key, busy)
    polls = []
    with pytest.raises(AnalysisCancelled):
        adapter.relocated_call_targets(view, lambda: polls.append(1) or len(polls) > 3)
    assert len(polls) == 4 and adapter._CALL_TARGETS_PENDING[key] is busy  # the other thread's entry is kept


def test_an_aborted_analysis_with_a_live_task_flag_is_still_an_abort(archs, monkeypatch):
    monkeypatch.setattr(adapter, "_ABORTED", type(adapter._ABORTED)())
    view = _view(archs)
    view.analysis_aborted = True
    assert adapter.relocated_call_targets(view, lambda: False) == {}
    assert adapter._cache_key(view) in adapter._ABORTED


@pytest.mark.parametrize("failure", ["none", "raises", "no_length"])
def test_an_unreadable_file_is_a_plain_parse_error(archs, failure):
    view = _view(archs)
    raw = view.parent_view
    if failure == "none":
        raw.read = lambda address, length: None
    elif failure == "raises":
        raw.read = lambda address, length: (_ for _ in ()).throw(OSError("disk gone"))
    else:
        view.parent_view = type("Closing", (), {"length": property(lambda s: (_ for _ in ()).throw(
            RuntimeError("closed")))})()
    with pytest.raises(ParseError, match="the file could not be read"):
        adapter.read_object_bytes(view)

