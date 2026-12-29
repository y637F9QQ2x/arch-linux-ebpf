#!/bin/sh
# Rebuild the golden eBPF objects and their llvm-objdump listings, then pack them into ../golden_objects.py.
# Needs clang with the BPF target, llvm-strip-21, llvm-objdump-21 and python3.
set -e
cd "$(dirname "$0")"
build() { # name target cpu
  clang -O2 -g -target "$2" -mcpu="$3" -fdebug-prefix-map="$PWD"=. -c golden.c -o "$1.full.o"
  llvm-strip-21 --strip-debug "$1.full.o" -o "$1.o"
  llvm-objdump-21 -dr "$1.o" > "$1.dis"
  rm "$1.full.o"
}
build el_v1 bpfel v1
build el_v2 bpfel v2
build el_v3 bpfel v3
build el_v4 bpfel v4
build eb_v2 bpfeb v2
build eb_v4 bpfeb v4
python3 pack.py
rm -f ./*.o ./*.dis
