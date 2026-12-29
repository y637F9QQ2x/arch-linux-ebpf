"""libbpf's section-name grammar: from an ELF section name to a program type and attach target.

The table restates, as data, the ``SEC_DEF`` entries of libbpf (``section_defs``
in ``src/libbpf.c``): the section pattern, the ``BPF_PROG_TYPE_*`` and
``BPF_*`` attach type it selects, and whether programs there are sleepable.
Matching follows libbpf: a pattern ending in ``+`` matches the bare name or the
name followed by ``/`` and an attach target; a pattern ending in ``/`` matches
by prefix; any other pattern matches exactly.  The first matching entry wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = ["SEC_DEFS", "SectionKind", "classify", "function_name"]

#: (pattern, program type, expected attach type or "", sleepable)
SEC_DEFS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("socket", "SOCKET_FILTER", "", False),
    ("sk_reuseport/migrate", "SK_REUSEPORT", "SK_REUSEPORT_SELECT_OR_MIGRATE", False),
    ("sk_reuseport", "SK_REUSEPORT", "SK_REUSEPORT_SELECT", False),
    ("kprobe+", "KPROBE", "", False),
    ("uprobe+", "KPROBE", "", False),
    ("uprobe.s+", "KPROBE", "", True),
    ("kretprobe+", "KPROBE", "", False),
    ("uretprobe+", "KPROBE", "", False),
    ("uretprobe.s+", "KPROBE", "", True),
    ("kprobe.multi+", "KPROBE", "TRACE_KPROBE_MULTI", False),
    ("kretprobe.multi+", "KPROBE", "TRACE_KPROBE_MULTI", False),
    ("kprobe.session+", "KPROBE", "TRACE_KPROBE_SESSION", False),
    ("uprobe.multi+", "KPROBE", "TRACE_UPROBE_MULTI", False),
    ("uretprobe.multi+", "KPROBE", "TRACE_UPROBE_MULTI", False),
    ("uprobe.session+", "KPROBE", "TRACE_UPROBE_SESSION", False),
    ("uprobe.multi.s+", "KPROBE", "TRACE_UPROBE_MULTI", True),
    ("uretprobe.multi.s+", "KPROBE", "TRACE_UPROBE_MULTI", True),
    ("uprobe.session.s+", "KPROBE", "TRACE_UPROBE_SESSION", True),
    ("ksyscall+", "KPROBE", "", False),
    ("kretsyscall+", "KPROBE", "", False),
    ("usdt+", "KPROBE", "", False),
    ("usdt.s+", "KPROBE", "", True),
    ("tc/ingress", "SCHED_CLS", "TCX_INGRESS", False),
    ("tc/egress", "SCHED_CLS", "TCX_EGRESS", False),
    ("tcx/ingress", "SCHED_CLS", "TCX_INGRESS", False),
    ("tcx/egress", "SCHED_CLS", "TCX_EGRESS", False),
    ("tc", "SCHED_CLS", "", False),
    ("classifier", "SCHED_CLS", "", False),
    ("action", "SCHED_ACT", "", False),
    ("netkit/primary", "SCHED_CLS", "NETKIT_PRIMARY", False),
    ("netkit/peer", "SCHED_CLS", "NETKIT_PEER", False),
    ("tracepoint+", "TRACEPOINT", "", False),
    ("tp+", "TRACEPOINT", "", False),
    ("tracepoint.s+", "TRACEPOINT", "", True),
    ("tp.s+", "TRACEPOINT", "", True),
    ("raw_tracepoint+", "RAW_TRACEPOINT", "", False),
    ("raw_tp+", "RAW_TRACEPOINT", "", False),
    ("raw_tracepoint.s+", "RAW_TRACEPOINT", "", True),
    ("raw_tp.s+", "RAW_TRACEPOINT", "", True),
    ("raw_tracepoint.w+", "RAW_TRACEPOINT_WRITABLE", "", False),
    ("raw_tp.w+", "RAW_TRACEPOINT_WRITABLE", "", False),
    ("tp_btf+", "TRACING", "TRACE_RAW_TP", False),
    ("tp_btf.s+", "TRACING", "TRACE_RAW_TP", True),
    ("fentry+", "TRACING", "TRACE_FENTRY", False),
    ("fmod_ret+", "TRACING", "MODIFY_RETURN", False),
    ("fexit+", "TRACING", "TRACE_FEXIT", False),
    ("fentry.s+", "TRACING", "TRACE_FENTRY", True),
    ("fmod_ret.s+", "TRACING", "MODIFY_RETURN", True),
    ("fexit.s+", "TRACING", "TRACE_FEXIT", True),
    ("fsession+", "TRACING", "TRACE_FSESSION", False),
    ("fsession.s+", "TRACING", "TRACE_FSESSION", True),
    ("fsession.multi+", "TRACING", "TRACE_FSESSION_MULTI", False),
    ("fsession.multi.s+", "TRACING", "TRACE_FSESSION_MULTI", True),
    ("fentry.multi+", "TRACING", "TRACE_FENTRY_MULTI", False),
    ("fexit.multi+", "TRACING", "TRACE_FEXIT_MULTI", False),
    ("fentry.multi.s+", "TRACING", "TRACE_FENTRY_MULTI", True),
    ("fexit.multi.s+", "TRACING", "TRACE_FEXIT_MULTI", True),
    ("freplace+", "EXT", "", False),
    ("lsm+", "LSM", "LSM_MAC", False),
    ("lsm.s+", "LSM", "LSM_MAC", True),
    ("lsm_cgroup+", "LSM", "LSM_CGROUP", False),
    ("iter+", "TRACING", "TRACE_ITER", False),
    ("iter.s+", "TRACING", "TRACE_ITER", True),
    ("syscall", "SYSCALL", "", True),
    ("xdp.frags/devmap", "XDP", "XDP_DEVMAP", False),
    ("xdp/devmap", "XDP", "XDP_DEVMAP", False),
    ("xdp.frags/cpumap", "XDP", "XDP_CPUMAP", False),
    ("xdp/cpumap", "XDP", "XDP_CPUMAP", False),
    ("xdp.frags", "XDP", "XDP", False),
    ("xdp", "XDP", "XDP", False),
    ("perf_event", "PERF_EVENT", "", False),
    ("lwt_in", "LWT_IN", "", False),
    ("lwt_out", "LWT_OUT", "", False),
    ("lwt_xmit", "LWT_XMIT", "", False),
    ("lwt_seg6local", "LWT_SEG6LOCAL", "", False),
    ("sockops", "SOCK_OPS", "CGROUP_SOCK_OPS", False),
    ("sk_skb/stream_parser", "SK_SKB", "SK_SKB_STREAM_PARSER", False),
    ("sk_skb/stream_verdict", "SK_SKB", "SK_SKB_STREAM_VERDICT", False),
    ("sk_skb/verdict", "SK_SKB", "SK_SKB_VERDICT", False),
    ("sk_skb", "SK_SKB", "", False),
    ("sk_msg", "SK_MSG", "SK_MSG_VERDICT", False),
    ("lirc_mode2", "LIRC_MODE2", "LIRC_MODE2", False),
    ("flow_dissector", "FLOW_DISSECTOR", "FLOW_DISSECTOR", False),
    ("cgroup_skb/ingress", "CGROUP_SKB", "CGROUP_INET_INGRESS", False),
    ("cgroup_skb/egress", "CGROUP_SKB", "CGROUP_INET_EGRESS", False),
    ("cgroup/skb", "CGROUP_SKB", "", False),
    ("cgroup/sock_create", "CGROUP_SOCK", "CGROUP_INET_SOCK_CREATE", False),
    ("cgroup/sock_release", "CGROUP_SOCK", "CGROUP_INET_SOCK_RELEASE", False),
    ("cgroup/sock", "CGROUP_SOCK", "CGROUP_INET_SOCK_CREATE", False),
    ("cgroup/post_bind4", "CGROUP_SOCK", "CGROUP_INET4_POST_BIND", False),
    ("cgroup/post_bind6", "CGROUP_SOCK", "CGROUP_INET6_POST_BIND", False),
    ("cgroup/bind4", "CGROUP_SOCK_ADDR", "CGROUP_INET4_BIND", False),
    ("cgroup/bind6", "CGROUP_SOCK_ADDR", "CGROUP_INET6_BIND", False),
    ("cgroup/connect4", "CGROUP_SOCK_ADDR", "CGROUP_INET4_CONNECT", False),
    ("cgroup/connect6", "CGROUP_SOCK_ADDR", "CGROUP_INET6_CONNECT", False),
    ("cgroup/connect_unix", "CGROUP_SOCK_ADDR", "CGROUP_UNIX_CONNECT", False),
    ("cgroup/sendmsg4", "CGROUP_SOCK_ADDR", "CGROUP_UDP4_SENDMSG", False),
    ("cgroup/sendmsg6", "CGROUP_SOCK_ADDR", "CGROUP_UDP6_SENDMSG", False),
    ("cgroup/sendmsg_unix", "CGROUP_SOCK_ADDR", "CGROUP_UNIX_SENDMSG", False),
    ("cgroup/recvmsg4", "CGROUP_SOCK_ADDR", "CGROUP_UDP4_RECVMSG", False),
    ("cgroup/recvmsg6", "CGROUP_SOCK_ADDR", "CGROUP_UDP6_RECVMSG", False),
    ("cgroup/recvmsg_unix", "CGROUP_SOCK_ADDR", "CGROUP_UNIX_RECVMSG", False),
    ("cgroup/getpeername4", "CGROUP_SOCK_ADDR", "CGROUP_INET4_GETPEERNAME", False),
    ("cgroup/getpeername6", "CGROUP_SOCK_ADDR", "CGROUP_INET6_GETPEERNAME", False),
    ("cgroup/getpeername_unix", "CGROUP_SOCK_ADDR", "CGROUP_UNIX_GETPEERNAME", False),
    ("cgroup/getsockname4", "CGROUP_SOCK_ADDR", "CGROUP_INET4_GETSOCKNAME", False),
    ("cgroup/getsockname6", "CGROUP_SOCK_ADDR", "CGROUP_INET6_GETSOCKNAME", False),
    ("cgroup/getsockname_unix", "CGROUP_SOCK_ADDR", "CGROUP_UNIX_GETSOCKNAME", False),
    ("cgroup/sysctl", "CGROUP_SYSCTL", "CGROUP_SYSCTL", False),
    ("cgroup/getsockopt", "CGROUP_SOCKOPT", "CGROUP_GETSOCKOPT", False),
    ("cgroup/setsockopt", "CGROUP_SOCKOPT", "CGROUP_SETSOCKOPT", False),
    ("cgroup/dev", "CGROUP_DEVICE", "CGROUP_DEVICE", False),
    ("struct_ops+", "STRUCT_OPS", "", False),
    ("struct_ops.s+", "STRUCT_OPS", "", True),
    ("sk_lookup", "SK_LOOKUP", "SK_LOOKUP", False),
    ("netfilter", "NETFILTER", "NETFILTER", False),
)


@dataclass(frozen=True)
class SectionKind:
    """What libbpf would make of a program section (``prog_type`` without the ``BPF_PROG_TYPE_`` prefix)."""

    section: str
    pattern: str
    prog_type: str
    attach_type: str = ""
    attach_target: str = ""
    sleepable: bool = False


def _matches(pattern: str, name: str) -> Optional[str]:
    """The attach target ("" when none) if ``pattern`` matches ``name``, else None."""
    if pattern.endswith("/"):
        return name[len(pattern):] if name.startswith(pattern) else None
    if pattern.endswith("+"):
        stem = pattern[:-1]
        if name == stem:
            return ""
        if name.startswith(stem + "/"):
            return name[len(stem) + 1:]
        return None
    return "" if name == pattern else None


def classify(name: str) -> Optional[SectionKind]:
    """The libbpf program kind of section ``name``, or None when libbpf does not know the name.

    A leading ``?`` (a program libbpf does not load automatically, ``SEC("?kprobe/x")``) is ignored for the
    match, as libbpf does; ``SectionKind.section`` keeps the full name.
    """
    if not isinstance(name, str):
        raise TypeError("section names are strings")
    stripped = name[1:] if name.startswith("?") else name
    for pattern, prog_type, attach_type, sleepable in SEC_DEFS:
        target = _matches(pattern, stripped)
        if target is not None:
            return SectionKind(name, pattern, prog_type, attach_type, target, sleepable)
    return None


_UNSAFE = re.compile(r"[^A-Za-z0-9_.]+")


def function_name(section: str) -> str:
    """A function name for a program section that has no symbol: ``kprobe/do_sys_open`` -> ``kprobe_do_sys_open``."""
    cleaned = _UNSAFE.sub("_", section).strip("_.")
    return cleaned[:200] or "program"
