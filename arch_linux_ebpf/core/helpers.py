"""The kernel's eBPF helper functions: ID, name and C prototype, plus a small prototype parser.

The table lists every helper of the ``___BPF_FUNC_MAPPER`` list in the Linux
UAPI header ``include/uapi/linux/bpf.h`` (IDs 1 to 211, ``bpf_unspec`` 0 is
not a callable helper) with the prototype that the header documents for it.
These are interface facts (numbers, names and C signatures), restated here as
data; no text of the header is reproduced.  The table carries no per-kernel
version information: an ID that a given kernel does not know is still shown
with its name here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional, Tuple

from .errors import ParseError

__all__ = ["CType", "HELPER_PROTOTYPES", "Helper", "HelperProto", "MAX_HELPER_ID", "helper", "helper_name",
           "parse_prototype"]

#: ``(helper ID, C prototype)`` for every helper of include/uapi/linux/bpf.h.
HELPER_PROTOTYPES: Tuple[Tuple[int, str], ...] = (
    (1, 'void *bpf_map_lookup_elem(struct bpf_map *map, const void *key)'),
    (2, 'long bpf_map_update_elem(struct bpf_map *map, const void *key, const void *value, u64 flags)'),
    (3, 'long bpf_map_delete_elem(struct bpf_map *map, const void *key)'),
    (4, 'long bpf_probe_read(void *dst, u32 size, const void *unsafe_ptr)'),
    (5, 'u64 bpf_ktime_get_ns(void)'),
    (6, 'long bpf_trace_printk(const char *fmt, u32 fmt_size, ...)'),
    (7, 'u32 bpf_get_prandom_u32(void)'),
    (8, 'u32 bpf_get_smp_processor_id(void)'),
    (9, 'long bpf_skb_store_bytes(struct sk_buff *skb, u32 offset, const void *from, u32 len, u64 flags)'),
    (10, 'long bpf_l3_csum_replace(struct sk_buff *skb, u32 offset, u64 from, u64 to, u64 size)'),
    (11, 'long bpf_l4_csum_replace(struct sk_buff *skb, u32 offset, u64 from, u64 to, u64 flags)'),
    (12, 'long bpf_tail_call(void *ctx, struct bpf_map *prog_array_map, u32 index)'),
    (13, 'long bpf_clone_redirect(struct sk_buff *skb, u32 ifindex, u64 flags)'),
    (14, 'u64 bpf_get_current_pid_tgid(void)'),
    (15, 'u64 bpf_get_current_uid_gid(void)'),
    (16, 'long bpf_get_current_comm(void *buf, u32 size_of_buf)'),
    (17, 'u32 bpf_get_cgroup_classid(struct sk_buff *skb)'),
    (18, 'long bpf_skb_vlan_push(struct sk_buff *skb, __be16 vlan_proto, u16 vlan_tci)'),
    (19, 'long bpf_skb_vlan_pop(struct sk_buff *skb)'),
    (20, 'long bpf_skb_get_tunnel_key(struct sk_buff *skb, struct bpf_tunnel_key *key, u32 size, u64 flags)'),
    (21, 'long bpf_skb_set_tunnel_key(struct sk_buff *skb, struct bpf_tunnel_key *key, u32 size, u64 flags)'),
    (22, 'u64 bpf_perf_event_read(struct bpf_map *map, u64 flags)'),
    (23, 'long bpf_redirect(u32 ifindex, u64 flags)'),
    (24, 'u32 bpf_get_route_realm(struct sk_buff *skb)'),
    (25, 'long bpf_perf_event_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)'),
    (26, 'long bpf_skb_load_bytes(const void *skb, u32 offset, void *to, u32 len)'),
    (27, 'long bpf_get_stackid(void *ctx, struct bpf_map *map, u64 flags)'),
    (28, 's64 bpf_csum_diff(__be32 *from, u32 from_size, __be32 *to, u32 to_size, __wsum seed)'),
    (29, 'long bpf_skb_get_tunnel_opt(struct sk_buff *skb, void *opt, u32 size)'),
    (30, 'long bpf_skb_set_tunnel_opt(struct sk_buff *skb, void *opt, u32 size)'),
    (31, 'long bpf_skb_change_proto(struct sk_buff *skb, __be16 proto, u64 flags)'),
    (32, 'long bpf_skb_change_type(struct sk_buff *skb, u32 type)'),
    (33, 'long bpf_skb_under_cgroup(struct sk_buff *skb, struct bpf_map *map, u32 index)'),
    (34, 'u32 bpf_get_hash_recalc(struct sk_buff *skb)'),
    (35, 'u64 bpf_get_current_task(void)'),
    (36, 'long bpf_probe_write_user(void *dst, const void *src, u32 len)'),
    (37, 'long bpf_current_task_under_cgroup(struct bpf_map *map, u32 index)'),
    (38, 'long bpf_skb_change_tail(struct sk_buff *skb, u32 len, u64 flags)'),
    (39, 'long bpf_skb_pull_data(struct sk_buff *skb, u32 len)'),
    (40, 's64 bpf_csum_update(struct sk_buff *skb, __wsum csum)'),
    (41, 'void bpf_set_hash_invalid(struct sk_buff *skb)'),
    (42, 'long bpf_get_numa_node_id(void)'),
    (43, 'long bpf_skb_change_head(struct sk_buff *skb, u32 len, u64 flags)'),
    (44, 'long bpf_xdp_adjust_head(struct xdp_buff *xdp_md, int delta)'),
    (45, 'long bpf_probe_read_str(void *dst, u32 size, const void *unsafe_ptr)'),
    (46, 'u64 bpf_get_socket_cookie(struct sk_buff *skb)'),
    (47, 'u32 bpf_get_socket_uid(struct sk_buff *skb)'),
    (48, 'long bpf_set_hash(struct sk_buff *skb, u32 hash)'),
    (49, 'long bpf_setsockopt(void *bpf_socket, int level, int optname, void *optval, int optlen)'),
    (50, 'long bpf_skb_adjust_room(struct sk_buff *skb, s32 len_diff, u32 mode, u64 flags)'),
    (51, 'long bpf_redirect_map(struct bpf_map *map, u64 key, u64 flags)'),
    (52, 'long bpf_sk_redirect_map(struct sk_buff *skb, struct bpf_map *map, u32 key, u64 flags)'),
    (53, 'long bpf_sock_map_update(struct bpf_sock_ops *skops, struct bpf_map *map, void *key, u64 flags)'),
    (54, 'long bpf_xdp_adjust_meta(struct xdp_buff *xdp_md, int delta)'),
    (55, 'long bpf_perf_event_read_value(struct bpf_map *map, u64 flags, struct bpf_perf_event_value *buf, u32 buf_size)'),
    (56, 'long bpf_perf_prog_read_value(struct bpf_perf_event_data *ctx, struct bpf_perf_event_value *buf, u32 buf_size)'),
    (57, 'long bpf_getsockopt(void *bpf_socket, int level, int optname, void *optval, int optlen)'),
    (58, 'long bpf_override_return(struct pt_regs *regs, u64 rc)'),
    (59, 'long bpf_sock_ops_cb_flags_set(struct bpf_sock_ops *bpf_sock, int argval)'),
    (60, 'long bpf_msg_redirect_map(struct sk_msg_buff *msg, struct bpf_map *map, u32 key, u64 flags)'),
    (61, 'long bpf_msg_apply_bytes(struct sk_msg_buff *msg, u32 bytes)'),
    (62, 'long bpf_msg_cork_bytes(struct sk_msg_buff *msg, u32 bytes)'),
    (63, 'long bpf_msg_pull_data(struct sk_msg_buff *msg, u32 start, u32 end, u64 flags)'),
    (64, 'long bpf_bind(struct bpf_sock_addr *ctx, struct sockaddr *addr, int addr_len)'),
    (65, 'long bpf_xdp_adjust_tail(struct xdp_buff *xdp_md, int delta)'),
    (66, 'long bpf_skb_get_xfrm_state(struct sk_buff *skb, u32 index, struct bpf_xfrm_state *xfrm_state, u32 size, u64 flags)'),
    (67, 'long bpf_get_stack(void *ctx, void *buf, u32 size, u64 flags)'),
    (68, 'long bpf_skb_load_bytes_relative(const void *skb, u32 offset, void *to, u32 len, u32 start_header)'),
    (69, 'long bpf_fib_lookup(void *ctx, struct bpf_fib_lookup *params, int plen, u32 flags)'),
    (70, 'long bpf_sock_hash_update(struct bpf_sock_ops *skops, struct bpf_map *map, void *key, u64 flags)'),
    (71, 'long bpf_msg_redirect_hash(struct sk_msg_buff *msg, struct bpf_map *map, void *key, u64 flags)'),
    (72, 'long bpf_sk_redirect_hash(struct sk_buff *skb, struct bpf_map *map, void *key, u64 flags)'),
    (73, 'long bpf_lwt_push_encap(struct sk_buff *skb, u32 type, void *hdr, u32 len)'),
    (74, 'long bpf_lwt_seg6_store_bytes(struct sk_buff *skb, u32 offset, const void *from, u32 len)'),
    (75, 'long bpf_lwt_seg6_adjust_srh(struct sk_buff *skb, u32 offset, s32 delta)'),
    (76, 'long bpf_lwt_seg6_action(struct sk_buff *skb, u32 action, void *param, u32 param_len)'),
    (77, 'long bpf_rc_repeat(void *ctx)'),
    (78, 'long bpf_rc_keydown(void *ctx, u32 protocol, u64 scancode, u32 toggle)'),
    (79, 'u64 bpf_skb_cgroup_id(struct sk_buff *skb)'),
    (80, 'u64 bpf_get_current_cgroup_id(void)'),
    (81, 'void *bpf_get_local_storage(void *map, u64 flags)'),
    (82, 'long bpf_sk_select_reuseport(struct sk_reuseport_md *reuse, struct bpf_map *map, void *key, u64 flags)'),
    (83, 'u64 bpf_skb_ancestor_cgroup_id(struct sk_buff *skb, int ancestor_level)'),
    (84, 'struct bpf_sock *bpf_sk_lookup_tcp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)'),
    (85, 'struct bpf_sock *bpf_sk_lookup_udp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)'),
    (86, 'long bpf_sk_release(void *sock)'),
    (87, 'long bpf_map_push_elem(struct bpf_map *map, const void *value, u64 flags)'),
    (88, 'long bpf_map_pop_elem(struct bpf_map *map, void *value)'),
    (89, 'long bpf_map_peek_elem(struct bpf_map *map, void *value)'),
    (90, 'long bpf_msg_push_data(struct sk_msg_buff *msg, u32 start, u32 len, u64 flags)'),
    (91, 'long bpf_msg_pop_data(struct sk_msg_buff *msg, u32 start, u32 len, u64 flags)'),
    (92, 'long bpf_rc_pointer_rel(void *ctx, s32 rel_x, s32 rel_y)'),
    (93, 'long bpf_spin_lock(struct bpf_spin_lock *lock)'),
    (94, 'long bpf_spin_unlock(struct bpf_spin_lock *lock)'),
    (95, 'struct bpf_sock *bpf_sk_fullsock(struct bpf_sock *sk)'),
    (96, 'struct bpf_tcp_sock *bpf_tcp_sock(struct bpf_sock *sk)'),
    (97, 'long bpf_skb_ecn_set_ce(struct sk_buff *skb)'),
    (98, 'struct bpf_sock *bpf_get_listener_sock(struct bpf_sock *sk)'),
    (99, 'struct bpf_sock *bpf_skc_lookup_tcp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)'),
    (100, 'long bpf_tcp_check_syncookie(void *sk, void *iph, u32 iph_len, struct tcphdr *th, u32 th_len)'),
    (101, 'long bpf_sysctl_get_name(struct bpf_sysctl *ctx, char *buf, size_t buf_len, u64 flags)'),
    (102, 'long bpf_sysctl_get_current_value(struct bpf_sysctl *ctx, char *buf, size_t buf_len)'),
    (103, 'long bpf_sysctl_get_new_value(struct bpf_sysctl *ctx, char *buf, size_t buf_len)'),
    (104, 'long bpf_sysctl_set_new_value(struct bpf_sysctl *ctx, const char *buf, size_t buf_len)'),
    (105, 'long bpf_strtol(const char *buf, size_t buf_len, u64 flags, long *res)'),
    (106, 'long bpf_strtoul(const char *buf, size_t buf_len, u64 flags, unsigned long *res)'),
    (107, 'void *bpf_sk_storage_get(struct bpf_map *map, void *sk, void *value, u64 flags)'),
    (108, 'long bpf_sk_storage_delete(struct bpf_map *map, void *sk)'),
    (109, 'long bpf_send_signal(u32 sig)'),
    (110, 's64 bpf_tcp_gen_syncookie(void *sk, void *iph, u32 iph_len, struct tcphdr *th, u32 th_len)'),
    (111, 'long bpf_skb_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)'),
    (112, 'long bpf_probe_read_user(void *dst, u32 size, const void *unsafe_ptr)'),
    (113, 'long bpf_probe_read_kernel(void *dst, u32 size, const void *unsafe_ptr)'),
    (114, 'long bpf_probe_read_user_str(void *dst, u32 size, const void *unsafe_ptr)'),
    (115, 'long bpf_probe_read_kernel_str(void *dst, u32 size, const void *unsafe_ptr)'),
    (116, 'long bpf_tcp_send_ack(void *tp, u32 rcv_nxt)'),
    (117, 'long bpf_send_signal_thread(u32 sig)'),
    (118, 'u64 bpf_jiffies64(void)'),
    (119, 'long bpf_read_branch_records(struct bpf_perf_event_data *ctx, void *buf, u32 size, u64 flags)'),
    (120, 'long bpf_get_ns_current_pid_tgid(u64 dev, u64 ino, struct bpf_pidns_info *nsdata, u32 size)'),
    (121, 'long bpf_xdp_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)'),
    (122, 'u64 bpf_get_netns_cookie(void *ctx)'),
    (123, 'u64 bpf_get_current_ancestor_cgroup_id(int ancestor_level)'),
    (124, 'long bpf_sk_assign(struct sk_buff *skb, void *sk, u64 flags)'),
    (125, 'u64 bpf_ktime_get_boot_ns(void)'),
    (126, 'long bpf_seq_printf(struct seq_file *m, const char *fmt, u32 fmt_size, const void *data, u32 data_len)'),
    (127, 'long bpf_seq_write(struct seq_file *m, const void *data, u32 len)'),
    (128, 'u64 bpf_sk_cgroup_id(void *sk)'),
    (129, 'u64 bpf_sk_ancestor_cgroup_id(void *sk, int ancestor_level)'),
    (130, 'long bpf_ringbuf_output(void *ringbuf, void *data, u64 size, u64 flags)'),
    (131, 'void *bpf_ringbuf_reserve(void *ringbuf, u64 size, u64 flags)'),
    (132, 'void bpf_ringbuf_submit(void *data, u64 flags)'),
    (133, 'void bpf_ringbuf_discard(void *data, u64 flags)'),
    (134, 'u64 bpf_ringbuf_query(void *ringbuf, u64 flags)'),
    (135, 'long bpf_csum_level(struct sk_buff *skb, u64 level)'),
    (136, 'struct tcp6_sock *bpf_skc_to_tcp6_sock(void *sk)'),
    (137, 'struct tcp_sock *bpf_skc_to_tcp_sock(void *sk)'),
    (138, 'struct tcp_timewait_sock *bpf_skc_to_tcp_timewait_sock(void *sk)'),
    (139, 'struct tcp_request_sock *bpf_skc_to_tcp_request_sock(void *sk)'),
    (140, 'struct udp6_sock *bpf_skc_to_udp6_sock(void *sk)'),
    (141, 'long bpf_get_task_stack(struct task_struct *task, void *buf, u32 size, u64 flags)'),
    (142, 'long bpf_load_hdr_opt(void *ctx, void *searchby_res, u32 len, u64 flags)'),
    (143, 'long bpf_store_hdr_opt(void *ctx, const void *from, u32 len, u64 flags)'),
    (144, 'long bpf_reserve_hdr_opt(void *ctx, u32 len, u64 flags)'),
    (145, 'void *bpf_inode_storage_get(struct bpf_map *map, void *inode, void *value, u64 flags)'),
    (146, 'int bpf_inode_storage_delete(struct bpf_map *map, void *inode)'),
    (147, 'long bpf_d_path(const struct path *path, char *buf, u32 sz)'),
    (148, 'long bpf_copy_from_user(void *dst, u32 size, const void *user_ptr)'),
    (149, 'long bpf_snprintf_btf(char *str, u32 str_size, struct btf_ptr *ptr, u32 btf_ptr_size, u64 flags)'),
    (150, 'long bpf_seq_printf_btf(struct seq_file *m, struct btf_ptr *ptr, u32 ptr_size, u64 flags)'),
    (151, 'u64 bpf_skb_cgroup_classid(struct sk_buff *skb)'),
    (152, 'long bpf_redirect_neigh(u32 ifindex, struct bpf_redir_neigh *params, int plen, u64 flags)'),
    (153, 'void *bpf_per_cpu_ptr(const void *percpu_ptr, u32 cpu)'),
    (154, 'void *bpf_this_cpu_ptr(const void *percpu_ptr)'),
    (155, 'long bpf_redirect_peer(u32 ifindex, u64 flags)'),
    (156, 'void *bpf_task_storage_get(struct bpf_map *map, struct task_struct *task, void *value, u64 flags)'),
    (157, 'long bpf_task_storage_delete(struct bpf_map *map, struct task_struct *task)'),
    (158, 'struct task_struct *bpf_get_current_task_btf(void)'),
    (159, 'long bpf_bprm_opts_set(struct linux_binprm *bprm, u64 flags)'),
    (160, 'u64 bpf_ktime_get_coarse_ns(void)'),
    (161, 'long bpf_ima_inode_hash(struct inode *inode, void *dst, u32 size)'),
    (162, 'struct socket *bpf_sock_from_file(struct file *file)'),
    (163, 'long bpf_check_mtu(void *ctx, u32 ifindex, u32 *mtu_len, s32 len_diff, u64 flags)'),
    (164, 'long bpf_for_each_map_elem(struct bpf_map *map, void *callback_fn, void *callback_ctx, u64 flags)'),
    (165, 'long bpf_snprintf(char *str, u32 str_size, const char *fmt, u64 *data, u32 data_len)'),
    (166, 'long bpf_sys_bpf(u32 cmd, void *attr, u32 attr_size)'),
    (167, 'long bpf_btf_find_by_name_kind(char *name, int name_sz, u32 kind, int flags)'),
    (168, 'long bpf_sys_close(u32 fd)'),
    (169, 'long bpf_timer_init(struct bpf_timer *timer, struct bpf_map *map, u64 flags)'),
    (170, 'long bpf_timer_set_callback(struct bpf_timer *timer, void *callback_fn)'),
    (171, 'long bpf_timer_start(struct bpf_timer *timer, u64 nsecs, u64 flags)'),
    (172, 'long bpf_timer_cancel(struct bpf_timer *timer)'),
    (173, 'u64 bpf_get_func_ip(void *ctx)'),
    (174, 'u64 bpf_get_attach_cookie(void *ctx)'),
    (175, 'long bpf_task_pt_regs(struct task_struct *task)'),
    (176, 'long bpf_get_branch_snapshot(void *entries, u32 size, u64 flags)'),
    (177, 'long bpf_trace_vprintk(const char *fmt, u32 fmt_size, const void *data, u32 data_len)'),
    (178, 'struct unix_sock *bpf_skc_to_unix_sock(void *sk)'),
    (179, 'long bpf_kallsyms_lookup_name(const char *name, int name_sz, int flags, u64 *res)'),
    (180, 'long bpf_find_vma(struct task_struct *task, u64 addr, void *callback_fn, void *callback_ctx, u64 flags)'),
    (181, 'long bpf_loop(u32 nr_loops, void *callback_fn, void *callback_ctx, u64 flags)'),
    (182, 'long bpf_strncmp(const char *s1, u32 s1_sz, const char *s2)'),
    (183, 'long bpf_get_func_arg(void *ctx, u32 n, u64 *value)'),
    (184, 'long bpf_get_func_ret(void *ctx, u64 *value)'),
    (185, 'long bpf_get_func_arg_cnt(void *ctx)'),
    (186, 'int bpf_get_retval(void)'),
    (187, 'int bpf_set_retval(int retval)'),
    (188, 'u64 bpf_xdp_get_buff_len(struct xdp_buff *xdp_md)'),
    (189, 'long bpf_xdp_load_bytes(struct xdp_buff *xdp_md, u32 offset, void *buf, u32 len)'),
    (190, 'long bpf_xdp_store_bytes(struct xdp_buff *xdp_md, u32 offset, void *buf, u32 len)'),
    (191, 'long bpf_copy_from_user_task(void *dst, u32 size, const void *user_ptr, struct task_struct *tsk, u64 flags)'),
    (192, 'long bpf_skb_set_tstamp(struct sk_buff *skb, u64 tstamp, u32 tstamp_type)'),
    (193, 'long bpf_ima_file_hash(struct file *file, void *dst, u32 size)'),
    (194, 'void *bpf_kptr_xchg(void *dst, void *ptr)'),
    (195, 'void *bpf_map_lookup_percpu_elem(struct bpf_map *map, const void *key, u32 cpu)'),
    (196, 'struct mptcp_sock *bpf_skc_to_mptcp_sock(void *sk)'),
    (197, 'long bpf_dynptr_from_mem(void *data, u64 size, u64 flags, struct bpf_dynptr *ptr)'),
    (198, 'long bpf_ringbuf_reserve_dynptr(void *ringbuf, u32 size, u64 flags, struct bpf_dynptr *ptr)'),
    (199, 'void bpf_ringbuf_submit_dynptr(struct bpf_dynptr *ptr, u64 flags)'),
    (200, 'void bpf_ringbuf_discard_dynptr(struct bpf_dynptr *ptr, u64 flags)'),
    (201, 'long bpf_dynptr_read(void *dst, u64 len, const struct bpf_dynptr *src, u64 offset, u64 flags)'),
    (202, 'long bpf_dynptr_write(const struct bpf_dynptr *dst, u64 offset, void *src, u64 len, u64 flags)'),
    (203, 'void *bpf_dynptr_data(const struct bpf_dynptr *ptr, u64 offset, u64 len)'),
    (204, 's64 bpf_tcp_raw_gen_syncookie_ipv4(struct iphdr *iph, struct tcphdr *th, u32 th_len)'),
    (205, 's64 bpf_tcp_raw_gen_syncookie_ipv6(struct ipv6hdr *iph, struct tcphdr *th, u32 th_len)'),
    (206, 'long bpf_tcp_raw_check_syncookie_ipv4(struct iphdr *iph, struct tcphdr *th)'),
    (207, 'long bpf_tcp_raw_check_syncookie_ipv6(struct ipv6hdr *iph, struct tcphdr *th)'),
    (208, 'u64 bpf_ktime_get_tai_ns(void)'),
    (209, 'long bpf_user_ringbuf_drain(struct bpf_map *map, void *callback_fn, void *ctx, u64 flags)'),
    (210, 'void *bpf_cgrp_storage_get(struct bpf_map *map, struct cgroup *cgroup, void *value, u64 flags)'),
    (211, 'long bpf_cgrp_storage_delete(struct bpf_map *map, struct cgroup *cgroup)'),
)
MAX_HELPER_ID = max(helper_id for helper_id, _proto in HELPER_PROTOTYPES)

#: Integer type names to ``(width in bytes, signed)``.
INTEGER_TYPES = MappingProxyType({
    "char": (1, True), "s8": (1, True), "u8": (1, False), "__u8": (1, False), "short": (2, True), "s16": (2, True),
    "u16": (2, False), "__u16": (2, False), "__be16": (2, False), "__le16": (2, False), "int": (4, True),
    "s32": (4, True), "u32": (4, False), "__u32": (4, False), "__be32": (4, False), "__le32": (4, False),
    "__wsum": (4, False), "unsigned int": (4, False), "long": (8, True), "s64": (8, True), "u64": (8, False),
    "__u64": (8, False), "__be64": (8, False), "size_t": (8, False), "unsigned long": (8, False),
    "long long": (8, True), "unsigned long long": (8, False),
})

_PARAM = re.compile(r"^(const\s+)?(struct\s+(\w+)|unsigned long long|unsigned long|unsigned int|long long|\w+)"
                    r"\s*(\**)\s*(\w*)$")
_PROTO = re.compile(r"^(.*?)\b(bpf_\w+)\s*\((.*)\)$")
#: The longest prototype accepted (the table's longest is far shorter).
MAX_PROTOTYPE = 512


@dataclass(frozen=True)
class CType:
    """A parameter or return type: an integer, ``void`` or a (possibly const) pointer to one or to a struct."""

    base: str
    pointer: int = 0
    const: bool = False
    struct: str = ""

    @property
    def width(self) -> int:
        """Bytes the value occupies (pointers are 8 bytes, ``void`` 0)."""
        if self.pointer:
            return 8
        if self.base == "void":
            return 0
        return INTEGER_TYPES.get(self.base, (8, False))[0]

    @property
    def signed(self) -> bool:
        return not self.pointer and INTEGER_TYPES.get(self.base, (8, False))[1]

    @property
    def base_width(self) -> int:
        """Bytes of the pointed-to (or plain) integer type; 0 for ``void`` and structs."""
        if self.base in ("void", "struct"):
            return 0
        return INTEGER_TYPES.get(self.base, (8, False))[0]

    @property
    def base_signed(self) -> bool:
        return INTEGER_TYPES.get(self.base, (8, False))[1]

    def __str__(self) -> str:
        text = ("const " if self.const else "") + (f"struct {self.struct}" if self.struct else self.base)
        return text + (" " + "*" * self.pointer if self.pointer else "")


@dataclass(frozen=True)
class HelperProto:
    name: str
    ret: CType
    params: Tuple[Tuple[str, CType], ...]
    varargs: bool = False


@dataclass(frozen=True)
class Helper:
    id: int
    name: str
    prototype: str

    @property
    def arg_count(self) -> int:
        """Named parameters (a variadic helper takes up to five arguments in total)."""
        return len(parse_prototype(self.prototype).params)


_BY_ID = MappingProxyType({helper_id: proto for helper_id, proto in HELPER_PROTOTYPES})


def _ctype(text: str) -> Tuple[CType, str]:
    match = _PARAM.match(" ".join(text.split()))
    if not match:
        raise ParseError(f"unsupported C type in a helper prototype: {text!r}")
    const, base, struct, stars, name = match.groups()
    if base.startswith("struct"):
        base = "struct"
    elif base != "void" and base not in INTEGER_TYPES:
        raise ParseError(f"unknown C type {base!r} in a helper prototype")
    return CType(base, len(stars), bool(const), struct or ""), name


def parse_prototype(prototype: str) -> HelperProto:
    """Parse a helper prototype such as ``long bpf_map_delete_elem(struct bpf_map *map, const void *key)``."""
    if not isinstance(prototype, str):
        raise TypeError("prototype must be a string")
    if len(prototype) > MAX_PROTOTYPE:
        raise ParseError("helper prototype is too long")
    match = _PROTO.match(prototype.strip())
    if not match:
        raise ParseError(f"not a helper prototype: {prototype!r}")
    ret_text, name, args = match.groups()
    ret, _unused = _ctype(ret_text.strip() + " r")
    params = []
    varargs = False
    pieces = [piece.strip() for piece in args.split(",")] if args.strip() else []
    if pieces == ["void"]:
        pieces = []
    for index, piece in enumerate(pieces):
        if piece == "...":
            if index != len(pieces) - 1:
                raise ParseError("'...' must be the last parameter")
            varargs = True
            continue
        ctype, pname = _ctype(piece)
        if ctype.base == "void" and not ctype.pointer:
            raise ParseError("a parameter cannot be void")
        params.append((pname or f"arg{index + 1}", ctype))
    return HelperProto(name, ret, tuple(params), varargs)


def helper(helper_id: int) -> Optional[Helper]:
    """The helper with UAPI ID ``helper_id``, or None for an ID this table does not know."""
    proto = _BY_ID.get(helper_id)
    if proto is None:
        return None
    match = _PROTO.match(proto)
    name = match.group(2) if match else f"helper_{helper_id}"
    return Helper(helper_id, name, proto)


def helper_name(helper_id: int) -> str:
    """``bpf_map_lookup_elem`` for 1; ``unknown`` for an ID outside the table (as the kernel prints it)."""
    found = helper(helper_id)
    return found.name if found is not None else "unknown"
