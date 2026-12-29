# Linux eBPF Architecture

A Binary Ninja architecture plugin for Linux kernel eBPF bytecode. It disassembles and lifts the kernel's
instruction set, and annotates relocatable eBPF objects (the `.o` files clang builds with `-target bpf`) so
that every program becomes a named function and every map, global variable, sub-program and
kernel-function reference points where it should (or, where its relocation cannot be used, is shown as
unresolved rather than as its encoded bytes).

- Two architectures, `ebpf` (little endian) and `ebpf_be` (big endian), registered for ELF `e_machine` 247
  (EM_BPF), so Binary Ninja picks them for eBPF objects. A calling convention `ebpf` (arguments in R1 to R5,
  return value in R0, R6 to R9 preserved) and the platforms `linux-ebpf` and `linux-ebpf_be` come with them.
- The whole instruction set of the kernel's instruction-set document (RFC 9669 and its later additions):
  32- and 64-bit ALU and jumps (JMP32), the 16-byte `LD_IMM64` with every pseudo source (map fd, map value,
  BTF ID, function, map index), signed division and modulo, sign-extending moves and loads, `be`/`le`/`bswap`
  byte swaps, atomics (add, or, and, xor with and without fetch, xchg, cmpxchg, load-acquire,
  store-release), `gotol`, the indirect `gotox`, `may_goto`, legacy packet loads and `addr_space_cast`.
- Disassembly text in the style of the kernel verifier's log: `r0 = *(u32 *)(r1 +8)`, `w1 += 5`,
  `if r1 > 0x5 goto pc+3`, `call bpf_map_lookup_elem#1`, `r2 = atomic64_fetch_add((u64 *)(r1 +0), r2)`.
- Low Level IL with the kernel's semantics: 32-bit results zero-extend, division by zero gives 0, modulo by
  zero keeps the destination, the most negative value divided by -1 wraps, shift amounts are masked, atomics
  read, modify and write memory and return the old value. R10 is the frame pointer, so stack slots become
  stack variables.
- Helper calls (`call imm`) named from the 211 helpers of the Linux UAPI header `include/uapi/linux/bpf.h`;
  the annotation pass maps a typed stub per helper so that calls carry the helper's name and prototype.
  BPF-to-BPF calls lift as calls to their target, also before any annotation: in a relocatable object a
  relocated call's immediate is relative to its relocation's symbol (as libbpf reads it), so the lifter takes
  the target from the relocation; a call without a relocation is PC-relative. kfunc calls point to named stubs.
  In the same way a relocated `LD_IMM64` lifts as the address of its map, global variable or function before
  the annotation (its encoded immediate is only the offset inside the target, as libbpf reads it; this
  includes the function references in the `BPF_PSEUDO_FUNC` form that clang emits for `bpf_loop`,
  `bpf_for_each_map_elem` and timer callbacks, whose encoded immediate is not the kernel's PC-relative form
  yet). One against an extern variable, or whose relocation cannot be used (an absolute or missing symbol, an
  instruction that cannot be read, a target section that is not mapped), lifts as unimplemented, and such a
  local call as a call to an unresolved address.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`), or clone this repository into Binary
Ninja's user plugins folder. It needs Binary Ninja 6.0 (build 10601) or later and no Python packages.

## Usage

Open an eBPF object; Binary Ninja chooses the `ebpf` or `ebpf_be` architecture from its ELF header. A raw
instruction dump (for example `bpftool prog dump xlated ... file`) can be opened as a raw file with the
architecture chosen by hand; it disassembles and lifts, but the commands below need an ELF object.

- `Plugins > Linux eBPF Architecture > Annotate eBPF Object`: reads the object behind the view and, as one
  undo step,
  - creates a function for every program (one per function address of each executable section, so aliases,
    several function symbols at one address, share one function; or one per section without symbols) and
    every sub-program in `.text`, names it, and tags each program `eBPF program` with the program type,
    section and attach target libbpf derives from the section name, labelled as defaults (`KPROBE
    kprobe/do_sys_open do_sys_open (section-name defaults; user space may change them before load)`);
  - applies the code relocations (setting `applyRelocations`): `LD_IMM64` references to maps (`.maps` and the
    legacy `maps` section), global data (`.data`, `.rodata`, `.bss`, ...) and functions get the target's
    address in the view (a function reference in the `BPF_PSEUDO_FUNC` form gets, as libbpf writes it, the
    instruction offset that reaches its target, so that the patched instruction still means that address),
    sub-program calls the offset that reaches their target, and calls to extern kernel functions the kfunc
    form with the slot of a stub named after the extern;
  - comments every relocation site and adds a data reference from each `LD_IMM64` to its target;
  - types each read-only global an `LD_IMM64` points at (`.rodata`, the `const volatile` configuration that
    user space may set before load) as a `volatile` user data variable, so that Binary Ninja does not fold
    its compiled default into the IL (a NUL-terminated string such as a `bpf_trace_printk` format becomes a
    `volatile char` array, a 1, 2, 4 or 8 byte scalar an unsigned integer, anything else a byte array; a 1, 2,
    4 or 8 byte global is a string only when its characters fill it up to one final NUL, so a small integer
    such as 12345, whose bytes read "90" and NUL padding, stays an integer). Those guessed types are used only
    where no data variable exists: a variable from debug info, the ELF loader or analysis keeps its own type
    (a `struct config`, a signed `int`) and only gains the `volatile` qualifier, except that an automatic
    plain integer exactly as wide as a global whose bytes are such an exact string (the `uint64_t` the ELF
    loader gives an 8-byte `"cls=%d\n"` format from its symbol size) becomes the `volatile char` array; one
    that is already volatile
    is kept as it is, a type the user set is kept (a note counts those), and a global that lies inside a
    data variable starting before it (a user struct over several globals, say) leaves that variable whole
    rather than splitting it (a note counts those too);
  - maps the helper and kfunc stubs (setting `createStubs`);
  - records the relocation patches it writes (`bv.query_metadata("arch_linux_ebpf.patches")`: file offset,
    original and patched bytes), so that the lifter, a later run and the report read the relocations from the
    file's original bytes even where Binary Ninja keeps the patches in the file data; the record is stored
    before any patch is written (and stored again if a patch was skipped), and if it cannot be stored,
    the run writes its patches back and its report says so;
  - stores the report in the view's metadata (`bv.query_metadata("arch_linux_ebpf.state")`) and shows it.

  A single change that Binary Ninja refuses (one comment, symbol, tag, stub or data reference) is skipped and
  listed under "Failed changes" in the report, in the stored report (`changes.failed`) and in the log; the
  rest of the annotation is still applied.

  Running it again adds only what is missing: a name, a stub type or a program tag that is already there
  (set by the user or by an earlier run) is kept as it is; only the ELF loader's automatic symbols are
  renamed (and not when the loader named the function after another of its symbols at that address, an
  alias), and no existing data variable type is replaced (read-only globals only gain `volatile`). A name the
  object does not provide (a function symbol whose name cannot be read, or a section without function
  symbols, which gets a name made of the section's) is a placeholder: it is applied only to an address that has no
  symbol, and the stored report marks it (`name_placeholder`). The report's change counts
  include only what the run actually added.
- `Plugins > Linux eBPF Architecture > Show eBPF Report (No Changes)`: the same report, leaving the
  view unchanged: programs with their program type and attach target (labelled as section-name defaults: libbpf lets
  user space change the program type, expected attach type, attach target and sleepable flag before load,
  so the report and its stored JSON (`section_name_defaults`, `programs_note`) never present them as
  run-time values), sub-programs, maps (with the decoded fields of
  legacy `bpf_map_def` maps, labelled as compiled defaults: libbpf lets user space change the type, key and
  value sizes, max entries and flags before load, so the report and its stored JSON (`compiled_defaults`,
  `maps_note`) label them the same way), global variables, helpers used with their prototypes, kernel functions and
  externs, relocations, and the instructions that could not be decoded (all are counted, up to 1000 are
  listed).

Both commands run as cancellable background tasks; cancelling the annotation undoes what it did, and the
report (setting `showReport`) then says so. While Binary Ninja lifts a relocatable object, the relocations are
read once per view, by one analysis thread (whichever needs them earliest); the other threads lifting the view
wait for that read (linear in the file: at most 256 MiB and 2,000,000 relocations). Aborting the analysis stops that read
(the restore of the recorded patches included), and local calls and `LD_IMM64` loads then lift as unresolved
until the analysis runs again. If the file or its relocations cannot be read, or the view cannot say where
an executable section is mapped, they lift as unresolved as well (never as a PC-relative target or an encoded
constant), and the read is tried again on later lifts, up to 3 times per view. Instructions lifted without a
function (bytes a script or another plugin lifts on its own) cannot be tied to a view's relocations, so
their local calls and relocatable `LD_IMM64` loads lift as unresolved too.
The results of at most 32 views (and 4,000,000 relocated sites in all) are kept, per view address range (a
rebased view reads them again). A problem met during that read (a relocation table that is ignored, a cap
reached, a section that is not mapped) is logged at warning level once per view; the calls and loads it may
affect lift as unresolved: every one in a section whose relocation table was ignored or cut by a cap, and
every relocated one whose target section is not mapped. When an eBPF object is opened, a cancellable
background task types the read-only globals its relocated `LD_IMM64` loads point at as `volatile` analysis
variables (not user edits; a variable the user typed is kept, and an existing automatic one only gains
`volatile`), so that their compiled defaults are not folded into the IL before any annotation. That task
follows the commands' one-task-per-view rule, so while a command runs on the view it is skipped (a warning says
so, and the annotation marks the globals itself). The key, value and type of
BTF-defined maps live in the object's BTF: the
[BTF Type Import](https://github.com/y637F9QQ2x/btf-import) plugin applies those types, and the report
points to it when the object carries BTF.

## Settings

All settings are in the group `Linux eBPF Architecture`.

| Key | Title | Default | Meaning |
|---|---|---|---|
| `arch_linux_ebpf.applyRelocations` | Apply relocations | on | Write the relocated values into the view (the file is not changed). |
| `arch_linux_ebpf.createStubs` | Create helper and kfunc stubs | on | Map an external section with a named, typed stub per helper and extern kernel function called. |
| `arch_linux_ebpf.showReport` | Show report | on | Show the Markdown report after annotating. |

## Limitations

- Calls point at stubs in two external sections the annotation creates: helpers at `0x1000000000` plus 8 times
  the helper ID, kfuncs at `0x2000000000` plus 8 times the BTF ID (or, in a relocated object, the extern's
  slot). Before the annotation those addresses are unmapped and calls show only the helper's name.
- Global data in `.rodata` (for example `const volatile` configuration globals) is a map that user space
  may set before the program is loaded; the object holds only the compiled default. `.rodata` is mapped
  read-only, so Binary Ninja would fold that default into the IL as if it were the run-time value. The
  referenced read-only globals are therefore typed `volatile` (when the object is opened, and again by the
  annotation); a global the user typed without `volatile` keeps its type and may still be folded (a note
  says how many), and an automatic type narrower than the global gains `volatile` but is not widened (a note
  says how many). Each such reference is also commented ("read-only data the loader may set before load"),
  and the report notes how many there are. A read-only reference that no symbol covers (a stripped or
  `ld -r` object) is marked from its target up to the next symbol or the end of the section, so that a
  struct or array read past the loaded base is not folded either. Existing data variables inside such a
  range are never covered or displaced: an automatic one only gains `volatile`, a user's keeps its type
  (counted in the note above), and the bytes between them are marked (a note counts the variables found).
  At most 4096 variables and gaps are walked per range; past that, or after a step Binary Ninja refuses, the
  rest of the range is not marked and a note says so ("at least N"). Such a range longer than 4096 bytes is
  typed as volatile bytes, never as a string.
- Applying relocations rewrites instruction bytes in the view: an object's kfunc calls (encoded as
  `call -1` with a relocation) become kfunc calls whose immediate is a stub slot, not a kernel BTF ID.
  Relocations outside code (`.BTF`, `.BTF.ext`, `.maps` initializers) are counted in the report and left unapplied.
- `LD_IMM64` pseudo forms that name kernel objects (map fd, map value, BTF ID, map index), legacy packet
  loads and `addr_space_cast` have no static value and lift as unimplemented; so does the condition of
  `may_goto`, which depends on the kernel's loop budget at run time. `gotox` lifts as a jump through its
  register, whose targets are not resolved.
- A BPF-to-BPF call reports no call destination to Binary Ninja's instruction-level analysis (that callback
  cannot see the object's relocations, and the encoded immediate of a relocated call is not PC-relative);
  the lifted call carries the target. The disassembly shows the encoded `call pc+N`, without an address link,
  and so does a function reference (`func(pc+N)`), for the same reason. In the same way the plain
  `LD_IMM64` form (`r1 = 0x10`) shows its encoded immediate as a plain integer, never as an address or a
  symbol link: in a relocatable object it is only the offset inside the relocation's target, and the lifted
  load carries the target's address.
- Input limits: files above 256 MiB, or declaring more than 65536 sections, are refused with an error by
  both commands. At most 1,000,000 symbols and 2,000,000 relocations are read; past that a warning says
  "at least N" and the rest is ignored. Relocation tables are read only up to as many table bytes as the
  file holds, over all tables: tables whose headers share or overlap one file range past that budget are not
  read. Whenever relocations or symbols are left unread (by a cap, that budget, or a table that is ignored for
  its entry size or its range), the report prints their counts, and the per-kind relocation counts, as "at
  least N", and the stored report says so (`elf.symbols_complete`, `elf.relocations_complete`,
  `relocations_at_least`); local calls and relocatable loads in the affected sections lift as unresolved. A
  relocation repeating an instruction that already has one with the same effect (the same kind and target, or
  the same extern) is ignored (a warning counts them); one that disagrees leaves that instruction unresolved,
  because the loader would apply both (a warning counts those too). In a file with more than one symbol
  table only the earliest one is read, and a relocation table linked to another one is ignored (its symbol indexes
  would name the wrong symbols). Relocation tables of a form this plugin does not read (`SHT_CREL`,
  `SHT_RELR`, the Android packed forms) are ignored with a warning. An ignored table's target section lifts
  as unresolved, and when the target is not known (an invalid `sh_info`) every executable section does.
  The programs, sub-programs, maps, global data and externs come from the symbols: when not every symbol was
  read, their tables say "at least N" (or "among those read" when empty) and the stored report flags each
  list (`<list>_at_least`, beside `<list>_total`). The code scan decodes at most as many bytes as the file holds, over all executable
  sections: sections whose headers repeat one file range are decoded once (a warning counts them), and
  sections past that budget are not scanned, nor is a section whose range lies outside the file; a warning,
  the report ("at least N instructions", and "at least N" for every helper and kfunc call count) and the
  stored report (`code_complete`, `unscanned_sections`, `unreadable_sections`, `calls_at_least`) then say
  so. The license is read up to 256 bytes (a longer one is cut, with a warning); map, global data and extern
  symbols without a name are not listed (a warning counts each kind).
- A kfunc call with a nonzero offset field calls into a module's BTF (an `fd_array` index), so its immediate
  does not name a vmlinux kfunc: it is shown as `call kfunc#N (module BTF M)` without an address, lifts as a
  call to an unresolved address, gets no stub, and is counted apart from vmlinux kfuncs (`module_kfuncs`).
- A relocation whose target lies outside its section (a map, global data, function address or call past
  the section's end, which the loader would reject) is not applied, referenced or lifted as an address: it
  lifts as unresolved, its relocation comment says why, and a warning counts such relocations. A symbol in
  a reserved section index (absolute, common) names no section and is treated the same way.
- When the stored record of applied relocation patches (`arch_linux_ebpf.patches`) cannot be read (another
  version, a corrupt shape, a failed read), Annotate eBPF Object keeps it as it is and applies no
  relocation patches in that pass (a warning and the report say so); malformed entries of a readable record
  are kept in it unchanged. Whenever the record cannot vouch that the bytes read are the file's own (it
  cannot be read, it keeps malformed entries, a recorded site changed since it was patched, patches past its
  cap of 2,000,000 entries or a failed write-back left patches it does not hold), the bytes may still hold an
  earlier pass's patches: every relocated value computed from instruction bytes (a local call's target, a
  REL addend) then lifts as unresolved and is reported and commented as unresolved, never as a target read
  from patched bytes, and is not patched again (a warning counts them).
- kfunc stubs are created only when the kfunc IDs and extern slots used span at most 65536 slots; otherwise
  a note says that no kfunc stubs were created. Extern slots skip the kfunc IDs the code calls directly, so
  the two never share a stub.
- The report lists up to 1000 instructions that could not be decoded (all are counted) and at most 500
  rows per Markdown table, including the relocations outside code by type and section (the footer gives the
  total).
- Names are read up to 4096 bytes each, and at most 16777216 characters of distinct names are decoded per
  string table (symbols that share a string share one decoded name); names past that budget are left empty
  and a warning says how many ("at least N").
- Warnings about the input are kept up to 1000 per list (the rest are counted, and the report and its
  metadata say how many); the log shows 20 of them one by one and then the count of the others.
- The report stored in the view's metadata lists at most 10000 entries per list (programs, maps, global data,
  externs, relocations, skipped changes, ...); each list has a `<list>_total` count beside it, and a list that
  was cut is named in `truncated`, in the notes and in the log.
- `callx`, the kernel's internal instruction forms and any opcode the kernel rejects decode as invalid and
  are listed in the report.
- The helper table has no per-kernel version information: a helper is named even if a given kernel lacks it.
- If another plugin already registered an architecture named `ebpf` or `ebpf_be`, that one is kept; the
  `e_machine` 247 registration of the plugin loaded last wins.
- Struct types in helper prototypes (`struct bpf_map`, `struct sk_buff`, ...) are named references; their
  layout comes from BTF or a type library.

## Prior art

- [binaryninja-ebpf](https://github.com/riptl/binaryninja-ebpf) by riptl, Apache-2.0: a
  Binary Ninja eBPF and Solana plugin (disassembly and LLIL); the repository has been archived since 2022.
- [bn-ebpf-solana](https://github.com/otter-sec/bn-ebpf-solana) by OtterSec, MIT license: a Binary Ninja
  plugin for Solana's eBPF variant (sBPF), with Solana's syscall model.
- The eBPF processor of [Ghidra](https://github.com/NationalSecurityAgency/ghidra)
  (National Security Agency, Apache-2.0) and the IDA Pro
  [eBPF processor module](https://github.com/cylance/eBPF_processor) by Cylance (BlackBerry), published
  without a license file.
- LLVM's `llvm-objdump` (Apache-2.0 with LLVM exception) and the kernel's
  [bpftool](https://github.com/libbpf/bpftool) (GPL-2.0-only OR BSD-2-Clause) disassemble eBPF;
  `llvm-objdump` is the oracle of this plugin's golden tests.
- [libbpf](https://github.com/libbpf/libbpf) (LGPL-2.1-only OR BSD-2-Clause): its section-name table
  (`section_defs`) and relocation rules are what the program types and relocation handling here follow.

No code from these projects is used; this implementation follows the public specification of the kernel's
`Documentation/bpf/standardization/instruction-set.rst` (RFC 9669), the helper list of
`include/uapi/linux/bpf.h` (whose IDs, names and prototypes are restated as data) and the ELF specification.
This plugin is not affiliated with or endorsed by any of these projects, with thanks to their authors.

## Development

The core (`arch_linux_ebpf/core/`) is pure Python and runs without Binary Ninja; the tests use a stand-in of
the Binary Ninja API (`tests/fake_binaryninja/`). The golden tests decode objects compiled by clang from
`tests/golden/golden.c` and compare the text with `llvm-objdump`'s listing (`tests/golden/build.sh`
regenerates both into `tests/golden_objects.py`).

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

| Variable | Effect |
|---|---|
| `BN_PYTHON_API` | Directory holding Binary Ninja's `binaryninja` Python package; `tests/test_api_conformance.py` compares the stand-in with it (it is skipped when no installation is found). |
| `ARCH_LINUX_EBPF_PERF` | Set to `1` to also check the fuzz tests' time budget. |

## License

Third-party notices: `.github/PROVENANCE.md` (the release workflow, from Vector 35's sample plugin, MIT),
`tests/fake_binaryninja/PROVENANCE.md` (interface facts of the Binary Ninja API, MIT) and
`tests/golden/PROVENANCE.md` (how the golden objects were built).

MIT, see [LICENSE](LICENSE).
