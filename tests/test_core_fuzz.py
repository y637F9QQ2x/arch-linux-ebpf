"""Seeded mutation fuzzing of every parser: only the core's own errors, bounded output, never a hang.

Assertions are functional only.  The timing check at the end runs only with
``ARCH_LINUX_EBPF_PERF=1`` (shared CI runners are too slow for fixed budgets).
"""

from __future__ import annotations

import os
import random
import time

import pytest

from arch_linux_ebpf.core import elf_records, helpers, isa, lift_plan, objfile, relocs, report, sections, text
from arch_linux_ebpf.core.errors import ParseError
from elfgen import ElfBuilder
from golden_objects import object_bytes

SEED = 20261228
ITERATIONS = 2000
INTERESTING = (0, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0xFFFF, 0x7FFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF)
_STARTED = time.perf_counter()


def mutate(rng: random.Random, data: bytes, fields=(), big: bool = False) -> bytes:
    buf = bytearray(data)
    for _round in range(rng.randint(1, 4)):
        choice = rng.randrange(6)
        if choice == 0 and buf:
            for _flip in range(rng.randint(1, 8)):
                buf[rng.randrange(len(buf))] ^= 1 << rng.randrange(8)
        elif choice == 1 and buf:
            del buf[rng.randrange(len(buf)):]
        elif choice == 2 and fields:
            at, width = rng.choice(fields)
            if at + width <= len(buf):
                value = rng.choice(INTERESTING + (rng.getrandbits(8 * width),)) & ((1 << (8 * width)) - 1)
                buf[at:at + width] = value.to_bytes(width, "big" if big else "little")
        elif choice == 3 and buf:
            at = rng.randrange(len(buf))
            buf[at:at + 8] = bytes(rng.randrange(256) for _ in range(8))
        elif choice == 4:
            buf += bytes(rng.randrange(256) for _ in range(rng.randint(1, 64)))
        elif buf:
            start = rng.randrange(len(buf))
            buf[start:start + 4] = (0xFFFF_FFFF).to_bytes(4, "little")
    return bytes(buf)


def _check_elf(elf: elf_records.ElfFile, data: bytes) -> None:
    assert len(elf.sections) <= elf_records.MAX_SECTIONS
    assert len(elf.symbols) <= elf_records.MAX_SYMBOLS and len(elf.relocations) <= elf_records.MAX_RELOCATIONS
    for section in elf.sections:
        assert len(section.name) <= elf_records.MAX_NAME
    for relocation in elf.relocations:
        assert 0 < relocation.section < len(elf.sections)


def _whole_pipeline(data: bytes) -> None:
    try:
        elf = elf_records.parse_elf(data)
    except ParseError:
        return
    _check_elf(elf, data)
    info = objfile.analyze(data, elf)
    total = sum(s.instructions for _i, s in info.code)
    assert total <= len(data) // 8 + len(info.code)
    for program in info.programs:
        section = elf.section(program.section_index)
        assert 0 <= program.offset <= section.size and program.size >= 0
    sites, _others, _warnings = relocs.join(data, elf)
    slots = relocs.extern_slots(sites)
    patches, _skipped = relocs.plan_patches(data, elf, sites, lambda index: 0x1000 * (index + 1), slots)
    for patch in patches:
        assert len(patch.patched) == len(patch.original) in (8, 16)
    summary = report.ApplySummary()
    text_report = report.markdown_report("t", "s", info, sites, _others, summary)
    assert isinstance(text_report, str)
    report.json_report("s", info, sites, _others, summary)


def _golden_fields(data: bytes) -> list:
    elf = elf_records.parse_elf(data)
    fields = [(0x28, 8), (0x3A, 2), (0x3C, 2), (0x3E, 2)]
    shoff = int.from_bytes(data[0x28:0x30], "big" if elf.big_endian else "little")
    for index in range(len(elf.sections)):
        base = shoff + index * 64
        fields += [(base, 4), (base + 4, 4), (base + 24, 8), (base + 32, 8), (base + 40, 4), (base + 44, 4),
                   (base + 56, 8)]
    for section in elf.sections:
        if section.type in (2, 9):
            for entry in range(0, min(section.size, 24 * 40), 16):
                fields.append((section.offset + entry, 8))
                fields.append((section.offset + entry + 8, 8))
    return fields


@pytest.mark.parametrize("name", ["el_v4", "eb_v4"])
def test_mutated_golden_objects(name):
    rng = random.Random(f"{SEED}{name}")
    data = object_bytes(name)
    fields = _golden_fields(data)
    for _ in range(ITERATIONS):
        _whole_pipeline(mutate(rng, data, fields, name.startswith("eb")))


@pytest.mark.parametrize("wide", [False, True], ids=["elf32", "elf64"])
def test_mutated_synthetic_objects(wide):
    rng = random.Random(SEED + wide)
    builder = ElfBuilder(wide=wide, big_endian=wide)
    builder.section("xdp", bytes.fromhex("18010000000000000000000000000000" "85100000ffffffff" "9500000000000000")
                    if not wide else bytes.fromhex("18100000000000000000000000000000" "85010000ffffffff"
                                                   "9500000000000000"))
    builder.section(".maps", bytes(32), flags=3)
    builder.section(".text", bytes.fromhex("9500000000000000"))
    symbol = builder.symbol("m", ".maps", 0, 32, type=1)
    fn = builder.symbol("f", ".text", 0, 8)
    builder.rel("xdp", 0, 1, symbol)
    builder.rel("xdp", 16, 10, fn)
    built = builder.build()
    for _ in range(ITERATIONS):
        _whole_pipeline(mutate(rng, built.data, built.header_fields, wide))


def test_random_bytes_are_refused_cleanly():
    rng = random.Random(SEED + 7)
    for _ in range(ITERATIONS):
        blob = b"\x7fELF" + bytes([rng.choice((1, 2)), rng.choice((1, 2))]) + \
            bytes(rng.randrange(256) for _ in range(rng.randint(0, 300)))
        _whole_pipeline(blob)
        _whole_pipeline(bytes(rng.randrange(256) for _ in range(rng.randint(0, 64))))


def test_decode_text_and_plan_never_raise_on_any_bytes():
    rng = random.Random(SEED + 11)
    for _ in range(ITERATIONS * 5):
        length = rng.randint(0, 32)
        data = bytes(rng.randrange(256) for _ in range(length))
        big = rng.random() < 0.5
        addr = rng.choice((0, 8, 0x1000, (1 << 64) - 16))
        decoded = isa.decode(data, addr, big)
        assert 0 <= decoded.length <= min(16, length) and decoded.length in (0, 8, 16)
        assert decoded.valid or decoded.reason
        for token in text.tokens(decoded):
            assert 0 <= token.value < 1 << 64
        for statement in lift_plan.plan(decoded, big):
            assert isinstance(statement, tuple)


def test_mutated_prototypes_and_section_names():
    rng = random.Random(SEED + 13)
    prototypes = [proto for _id, proto in helpers.HELPER_PROTOTYPES]
    alphabet = "abcdefghijklmnopqrstuvwxyz_*(),. /+0123456789"
    for _ in range(ITERATIONS):
        proto = list(rng.choice(prototypes))
        for _edit in range(rng.randint(1, 4)):
            at = rng.randrange(len(proto) + 1)
            if rng.random() < 0.5 and proto:
                del proto[min(at, len(proto) - 1)]
            else:
                proto.insert(at, rng.choice(alphabet))
        try:
            parsed = helpers.parse_prototype("".join(proto))
        except ParseError:
            continue
        assert len(parsed.params) < 64
    for _ in range(ITERATIONS):
        name = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        found = sections.classify(name)
        assert found is None or found.section == name
        assert sections.function_name(name)


def test_the_whole_module_stays_fast():
    elapsed = time.perf_counter() - _STARTED
    if os.environ.get("ARCH_LINUX_EBPF_PERF"):
        assert elapsed < 120, elapsed
