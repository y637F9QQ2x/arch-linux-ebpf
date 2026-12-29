"""libbpf's section-name grammar."""

from __future__ import annotations

import pytest

from arch_linux_ebpf.core import sections


@pytest.mark.parametrize("name, prog_type, attach_type, target, sleepable", [
    ("kprobe/do_sys_open", "KPROBE", "", "do_sys_open", False),
    ("kprobe", "KPROBE", "", "", False),
    ("kretprobe/tcp_v4_connect", "KPROBE", "", "tcp_v4_connect", False),
    ("uprobe.s//usr/lib/libc.so.6:malloc", "KPROBE", "", "/usr/lib/libc.so.6:malloc", True),
    ("kprobe.multi/vfs_*", "KPROBE", "TRACE_KPROBE_MULTI", "vfs_*", False),
    ("tracepoint/syscalls/sys_enter_execve", "TRACEPOINT", "", "syscalls/sys_enter_execve", False),
    ("tp/sched/sched_switch", "TRACEPOINT", "", "sched/sched_switch", False),
    ("raw_tp.w/foo", "RAW_TRACEPOINT_WRITABLE", "", "foo", False),
    ("fentry/tcp_connect", "TRACING", "TRACE_FENTRY", "tcp_connect", False),
    ("fexit.s/x", "TRACING", "TRACE_FEXIT", "x", True),
    ("lsm/file_open", "LSM", "LSM_MAC", "file_open", False),
    ("lsm.s/bprm_check_security", "LSM", "LSM_MAC", "bprm_check_security", True),
    ("xdp", "XDP", "XDP", "", False),
    ("xdp.frags", "XDP", "XDP", "", False),
    ("xdp/devmap", "XDP", "XDP_DEVMAP", "", False),
    ("socket", "SOCKET_FILTER", "", "", False),
    ("tc", "SCHED_CLS", "", "", False),
    ("tcx/ingress", "SCHED_CLS", "TCX_INGRESS", "", False),
    ("cgroup/connect4", "CGROUP_SOCK_ADDR", "CGROUP_INET4_CONNECT", "", False),
    ("cgroup_skb/egress", "CGROUP_SKB", "CGROUP_INET_EGRESS", "", False),
    ("struct_ops/tcp_init", "STRUCT_OPS", "", "tcp_init", False),
    ("syscall", "SYSCALL", "", "", True),
    ("iter/task", "TRACING", "TRACE_ITER", "task", False),
    ("sk_reuseport/migrate", "SK_REUSEPORT", "SK_REUSEPORT_SELECT_OR_MIGRATE", "", False),
    ("netfilter", "NETFILTER", "NETFILTER", "", False),
])
def test_known_sections(name, prog_type, attach_type, target, sleepable):
    kind = sections.classify(name)
    assert (kind.prog_type, kind.attach_type, kind.attach_target, kind.sleepable) == (
        prog_type, attach_type, target, sleepable)
    assert kind.section == name


@pytest.mark.parametrize("name", ["kprobex", "xdp/other", "tracepointy/x", ".text", "maps", "", "kprobe.multi",
                                  "socket/x", "license"])
def test_names_libbpf_does_not_accept(name):
    found = sections.classify(name)
    if name == "kprobe.multi":
        assert found.pattern == "kprobe.multi+"  # bare "+" names match
    else:
        assert found is None


def test_first_match_wins_and_order_matters():
    assert sections.classify("sk_reuseport/migrate").attach_type == "SK_REUSEPORT_SELECT_OR_MIGRATE"
    assert sections.classify("sk_reuseport").attach_type == "SK_REUSEPORT_SELECT"
    assert sections._matches("prefix/", "prefix/abc") == "abc"
    assert sections._matches("prefix/", "other") is None
    patterns = [p for p, *_rest in sections.SEC_DEFS]
    assert len(patterns) == len(set(patterns))


def test_function_names():
    assert sections.function_name("kprobe/do_sys_open") == "kprobe_do_sys_open"
    assert sections.function_name("uprobe//usr/bin/x:main") == "uprobe_usr_bin_x_main"
    assert sections.function_name("///") == "program"
    assert len(sections.function_name("a" * 500)) == 200


def test_classify_needs_a_string():
    with pytest.raises(TypeError):
        sections.classify(None)


@pytest.mark.parametrize("name, prog_type, target", [
    ("?kprobe/do_sys_open", "KPROBE", "do_sys_open"),
    ("?xdp", "XDP", ""),
    ("?tp/syscalls/sys_enter_open", "TRACEPOINT", "syscalls/sys_enter_open"),
])
def test_non_autoloaded_programs_are_classified_like_libbpf(name, prog_type, target):
    """libbpf drops a leading '?' (SEC("?kprobe/x"): not loaded automatically) before matching."""
    found = sections.classify(name)
    assert found is not None and (found.prog_type, found.attach_target, found.section) == (prog_type, target, name)
    assert sections.classify("??xdp") is None and sections.classify("?") is None
