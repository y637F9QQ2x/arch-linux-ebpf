"""Fake Binary Ninja views of eBPF objects, laid out the way an ELF view maps a relocatable object."""

from __future__ import annotations

import binaryninja as bn

from arch_linux_ebpf.core import elf_records

#: Where the first mapped section starts, and the alignment between sections.
BASE = 0x1000
ALIGN = 0x100


def object_view(data: bytes, arch=None, filename: str = "sample.o", skip=(), base: int = BASE,
                platform=None, write_through: bool = False) -> bn.BinaryView:
    """A view of ``data`` with every SHF_ALLOC section (except the names in ``skip``) mapped from ``base`` up.

    With ``write_through`` the raw parent shares the view's bytes, so the
    view's writes (relocation patches) show in the file bytes the plugin
    reads; whether Binary Ninja behaves so is not settled, so the annotation
    tests run under both models.
    """
    elf = elf_records.parse_elf(data)
    sections = []
    mapping = []
    cursor = base
    for section in elf.sections:
        if not section.flags & elf_records.SHF_ALLOC or section.name in skip or not section.size:
            continue
        cursor = (cursor + ALIGN - 1) // ALIGN * ALIGN
        sections.append(bn.Section(section.name, cursor, section.size))
        if section.has_file_data:
            mapping.append((cursor, section.offset, section.size))
        cursor += section.size
    raw = bn.BinaryView(data, view_type="Raw", filename=filename)
    view = bn.BinaryView(data, arch=arch, platform=platform, sections=sections, mapping=mapping, filename=filename,
                         parent_view=raw)
    if write_through:
        raw.share_bytes(view)
    for section in sections:
        if not any(start == section.start for start, _o, _l in mapping):
            view.add_user_segment(section.start, section.length, 0, 0, bn.SegmentFlag.SegmentReadable)
    return view


def section_start(view, name: str) -> int:
    return view.get_section_by_name(name).start
