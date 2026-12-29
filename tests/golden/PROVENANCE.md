# Provenance: the golden eBPF objects

`golden.c` in this directory is a test program written for this repository (MIT, see `LICENSE` at the
repository root). It declares the helpers it calls itself and includes no header. Its `license` section holds
the string `GPL` only because the kernel requires that for some helpers; that string is data of the test
program, not a license of any file here.

`build.sh` compiles it with clang for the BPF target at CPU levels v1 to v4, little endian (`el_v1` to
`el_v4`) and big endian (`eb_v2`, `eb_v4`), strips the DWARF debug sections (the BTF sections stay) and
lists each object with `llvm-objdump -dr`. The objects and listings were produced with Ubuntu clang and
LLVM 21.1.8. `tests/golden_objects.py` holds them, zlib-compressed and base64-encoded, so that the repository
contains text files only; the tests decode the objects and use the listings as the oracle.

The objects are the compiler's translation of `golden.c` and contain no third-party code; they are covered by
this repository's MIT license like the source they were built from.
