"""The helper table and the prototype parser."""

from __future__ import annotations

import pytest

from arch_linux_ebpf.core import helpers
from arch_linux_ebpf.core.errors import ParseError

#: Spot checks against include/uapi/linux/bpf.h (ID, name, number of named parameters).
KNOWN = [(1, "bpf_map_lookup_elem", 2), (2, "bpf_map_update_elem", 4), (6, "bpf_trace_printk", 2),
         (12, "bpf_tail_call", 3), (14, "bpf_get_current_pid_tgid", 0), (25, "bpf_perf_event_output", 5),
         (113, "bpf_probe_read_kernel", 3), (130, "bpf_ringbuf_output", 4), (164, "bpf_for_each_map_elem", 4),
         (181, "bpf_loop", 4), (209, "bpf_user_ringbuf_drain", 4), (211, "bpf_cgrp_storage_delete", 2)]


def test_table_is_complete_and_ordered():
    ids = [helper_id for helper_id, _proto in helpers.HELPER_PROTOTYPES]
    assert ids == list(range(1, 212))
    assert helpers.MAX_HELPER_ID == 211
    names = [helpers.helper(i).name for i in ids]
    assert len(set(names)) == len(names) and all(name.startswith("bpf_") for name in names)


@pytest.mark.parametrize("helper_id, name, arg_count", KNOWN)
def test_known_helpers(helper_id, name, arg_count):
    found = helpers.helper(helper_id)
    assert (found.id, found.name, found.arg_count) == (helper_id, name, arg_count)
    assert helpers.helper_name(helper_id) == name


def test_every_prototype_parses_into_at_most_five_arguments():
    for helper_id, proto in helpers.HELPER_PROTOTYPES:
        parsed = helpers.parse_prototype(proto)
        assert parsed.name == helpers.helper(helper_id).name
        assert len(parsed.params) <= 5, proto
        for name, ctype in parsed.params:
            assert name and ctype.width in (1, 2, 4, 8), proto
        assert parsed.ret.width in (0, 4, 8), proto


def test_prototype_details():
    lookup = helpers.parse_prototype(helpers.helper(1).prototype)
    assert str(lookup.ret) == "void *" and lookup.ret.pointer == 1 and lookup.ret.width == 8
    (map_name, map_type), (key_name, key_type) = lookup.params
    assert (map_name, map_type.struct, map_type.pointer, key_type.const) == ("map", "bpf_map", 1, True)
    assert str(key_type) == "const void *"
    printk = helpers.parse_prototype(helpers.helper(6).prototype)
    assert printk.varargs and [n for n, _t in printk.params] == ["fmt", "fmt_size"]
    assert printk.ret.signed and printk.ret.width == 8
    pid = helpers.parse_prototype(helpers.helper(14).prototype)
    assert pid.params == () and not pid.ret.signed
    u64p = helpers.parse_prototype("long bpf_x(u64 *a, unsigned long b, struct s **c)")
    assert (u64p.params[0][1].base_width, u64p.params[0][1].base_signed) == (8, False)
    assert u64p.params[1][1].width == 8 and u64p.params[2][1].pointer == 2
    assert helpers.CType("struct", 1, False, "x").base_width == 0
    assert helpers.CType("void").width == 0 and str(helpers.CType("u32")) == "u32"


def test_unknown_ids():
    assert helpers.helper(0) is None and helpers.helper(212) is None and helpers.helper(-1) is None
    assert helpers.helper_name(5000) == "unknown"


@pytest.mark.parametrize("bad", ["", "long foo(int a)", "long bpf_x(float a)", "long bpf_x(int a, ..., int b)",
                                 "long bpf_x(void a)", "long bpf_x(int [3])", "x" * 600])
def test_bad_prototypes_raise_parse_error(bad):
    with pytest.raises(ParseError):
        helpers.parse_prototype(bad)


def test_parse_prototype_needs_a_string():
    with pytest.raises(TypeError):
        helpers.parse_prototype(None)
    assert helpers.parse_prototype("void bpf_x(void)").params == ()
    assert helpers.parse_prototype("void bpf_x()").params == ()
    assert helpers.parse_prototype("long bpf_x(int)").params[0][0] == "arg1"
