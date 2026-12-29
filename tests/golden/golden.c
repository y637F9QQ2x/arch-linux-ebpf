typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef signed char s8;
typedef short s16;
typedef int s32;
typedef long long s64;

#define SEC(name) __attribute__((section(name), used))
#define __uint(name, val) int (*name)[val]
#define __type(name, val) typeof(val) *name
#define __noinline __attribute__((noinline))
#define __ksym __attribute__((section(".ksyms")))

static void *(*bpf_map_lookup_elem)(void *map, const void *key) = (void *)1;
static long (*bpf_map_update_elem)(void *map, const void *key, const void *value, u64 flags) = (void *)2;
static long (*bpf_probe_read_kernel)(void *dst, u32 size, const void *src) = (void *)113;
static u64 (*bpf_get_current_pid_tgid)(void) = (void *)14;
static long (*bpf_trace_printk)(const char *fmt, u32 fmt_size, ...) = (void *)6;

extern void bpf_rcu_read_lock(void) __ksym;
extern void bpf_rcu_read_unlock(void) __ksym;

struct {
	__uint(type, 1);
	__uint(max_entries, 64);
	__type(key, u32);
	__type(value, u64);
} counts SEC(".maps");

struct {
	__uint(type, 2);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, u64);
} totals SEC(".maps");

struct bpf_map_def {
	unsigned int type;
	unsigned int key_size;
	unsigned int value_size;
	unsigned int max_entries;
	unsigned int map_flags;
};

struct bpf_map_def legacy_map SEC("maps") = { 1, 4, 8, 128, 0 };

const volatile u32 filter_pid = 0;
u64 hits = 7;
u64 misses;
static const char fmt[] = "pid %d\n";

static __noinline u64 mix(u64 a, u64 b)
{
	return (a ^ (b << 7)) + (a >> 3);
}

__noinline u64 global_helper(u64 x)
{
	return x * 3 + 1;
}

SEC("kprobe/do_sys_open")
int trace_open(void *ctx)
{
	u32 key = 0;
	u64 init = 1, *val;
	u64 pid = bpf_get_current_pid_tgid();
	if (filter_pid && (u32)(pid >> 32) != filter_pid)
		return 0;
	val = bpf_map_lookup_elem(&counts, &key);
	if (val) {
		__sync_fetch_and_add(val, 1);
	} else {
		bpf_map_update_elem(&counts, &key, &init, 0);
	}
	hits += mix(pid, key);
	misses = global_helper(misses);
	bpf_trace_printk(fmt, sizeof(fmt), (u32)pid);
	return 0;
}

SEC("tracepoint/syscalls/sys_enter_execve")
int trace_exec(void *ctx)
{
	u64 v = 0;
	u32 k = 0;
	u64 *t;
	bpf_probe_read_kernel(&v, sizeof(v), ctx);
	t = bpf_map_lookup_elem(&totals, &k);
	if (!t)
		return 1;
#if __BPF_CPU_VERSION__ >= 3
	u64 old = __sync_fetch_and_add(t, v);
	__sync_fetch_and_or(t, 2);
	u64 prev = __sync_fetch_and_and(t, 0xff);
	__sync_fetch_and_xor(t, prev);
	u64 x = __sync_lock_test_and_set(t, old);
	u64 y = __sync_val_compare_and_swap(t, x, 5);
	u32 *t32 = (u32 *)t;
	u32 o32 = __sync_fetch_and_add(t32, 3);
	__sync_fetch_and_add(t32, 1);
	return (int)(y + o32);
#else
	__sync_fetch_and_add(t, v);
	return 0;
#endif
}

u64 sink64;
u32 sink32;

SEC("xdp")
int xdp_pass(void *ctx)
{
	s64 a = *(volatile s64 *)ctx;
	s8 b = *(volatile s8 *)ctx;
	s16 c = *(volatile s16 *)ctx;
	s32 d = *(volatile s32 *)ctx;
	u64 ua = (u64)a;
#if __BPF_CPU_VERSION__ >= 4
	s64 q = a / (s64)(d | 1);
	s64 r = a % 7;
	s32 q32 = d / (s32)(c | 1);
	*(volatile u64 *)&sink64 = __builtin_bswap64(ua + 3);
	*(volatile u32 *)&sink32 = __builtin_bswap32((u32)d + 5);
	*(volatile u64 *)&sink64 = (u64)(s64)(s8)(ua + 9);
	*(volatile u32 *)&sink32 = (u32)(s32)(s16)(d + 11);
#else
	s64 q = (s64)(ua / ((u64)d | 1));
	s64 r = (s64)(ua % 7);
	s32 q32 = (s32)((u32)d / ((u32)c | 1));
	*(volatile u64 *)&sink64 = __builtin_bswap64(ua + 3);
	*(volatile u32 *)&sink32 = __builtin_bswap32((u32)d + 5);
	*(volatile u32 *)&sink32 = __builtin_bswap16((u16)d + 7);
#endif
	*(volatile u64 *)&sink64 = ua << (d & 31);
	*(volatile u32 *)&sink32 = (u32)d >> (c & 15);
	*(volatile s64 *)&sink64 = a >> (b & 7);
	if (ua < 10 || a <= -3)
		return 2;
	return (int)(q + r + q32 + b) & 3;
}

SEC("xdp")
int xdp_drop(void *ctx)
{
	return 1;
}

SEC("lsm/file_open")
int lsm_open(void *ctx)
{
	bpf_rcu_read_lock();
	bpf_rcu_read_unlock();
	return global_helper(2) > 5 ? -1 : 0;
}

SEC("socket")
int sock_filter(void *ctx)
{
	u32 v = *(volatile u32 *)ctx;
	if ((s32)v < -5)
		return 0;
	if (v & 0x10)
		return 2;
	return v > 100 ? 1 : 3;
}

SEC("fentry/tcp_connect")
int fentry_connect(void *ctx)
{
	return (int)(mix(1, 2) & 1);
}

char _license[] SEC("license") = "GPL";
