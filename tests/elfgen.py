"""Builds small ELF objects (ELF32 or ELF64, either byte order) for the tests, with offsets recorded for fuzzing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_RELA, SHT_NOBITS, SHT_REL = 1, 2, 3, 4, 8, 9
SHF_WRITE, SHF_ALLOC, SHF_EXEC = 1, 2, 4
EXEC = SHF_ALLOC | SHF_EXEC


@dataclass
class _Section:
    name: str
    type: int
    flags: int
    data: bytes
    size: int
    link: int = 0
    info: int = 0
    entsize: int = 0


@dataclass
class Built:
    data: bytes
    shoff: int
    section_offsets: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # name -> (offset, size)
    header_fields: List[Tuple[int, int]] = field(default_factory=list)  # (offset, width) of header integers


class ElfBuilder:
    def __init__(self, wide: bool = True, big_endian: bool = False, machine: int = 247, etype: int = 1) -> None:
        self.wide = wide
        self.big_endian = big_endian
        self.machine = machine
        self.etype = etype
        self.sections: List[_Section] = [_Section("", 0, 0, b"", 0)]
        self.symbols: List[tuple] = [("", 0, 0, 0, 0, 0)]  # (name, shndx, value, size, type, bind)
        self.relocs: Dict[str, List[tuple]] = {}

    def _order(self) -> str:
        return "big" if self.big_endian else "little"

    def section(self, name: str, data: bytes = b"", type: int = SHT_PROGBITS, flags: int = EXEC,
                size: Optional[int] = None) -> int:
        self.sections.append(_Section(name, type, flags, bytes(data), len(data) if size is None else size))
        return len(self.sections) - 1

    def index(self, name: str) -> int:
        return next(i for i, s in enumerate(self.sections) if s.name == name)

    def symbol(self, name: str, section, value: int = 0, size: int = 0, type: int = 2, bind: int = 1) -> int:
        shndx = self.index(section) if isinstance(section, str) else section
        self.symbols.append((name, shndx, value, size, type, bind))
        return len(self.symbols) - 1

    def rel(self, target: str, offset: int, rtype: int, symbol: int, addend: Optional[int] = None) -> None:
        self.relocs.setdefault(target, []).append((offset, rtype, symbol, addend))

    def _u(self, value: int, width: int) -> bytes:
        return (value & ((1 << (8 * width)) - 1)).to_bytes(width, self._order())

    def build(self) -> Built:
        wide = self.wide
        sections = list(self.sections)
        strtab = bytearray(b"\0")
        name_offsets = []
        for name, *_rest in self.symbols:
            if name:
                name_offsets.append(len(strtab))
                strtab += name.encode() + b"\0"
            else:
                name_offsets.append(0)
        symtab = bytearray()
        for (name, shndx, value, size, stype, bind), name_off in zip(self.symbols, name_offsets):
            info = (bind << 4) | stype
            if wide:
                symtab += self._u(name_off, 4) + bytes([info, 0]) + self._u(shndx, 2) + self._u(value, 8) + \
                    self._u(size, 8)
            else:
                symtab += self._u(name_off, 4) + self._u(value, 4) + self._u(size, 4) + bytes([info, 0]) + \
                    self._u(shndx, 2)
        symtab_index = len(sections)
        strtab_index = symtab_index + 1
        sections.append(_Section(".symtab", SHT_SYMTAB, 0, bytes(symtab), len(symtab), strtab_index, 1,
                                 24 if wide else 16))
        sections.append(_Section(".strtab", SHT_STRTAB, 0, bytes(strtab), len(strtab)))
        for target, entries in self.relocs.items():
            rela = any(e[3] is not None for e in entries)
            body = bytearray()
            for offset, rtype, symbol, addend in entries:
                if wide:
                    body += self._u(offset, 8) + self._u((symbol << 32) | rtype, 8)
                    if rela:
                        body += self._u(addend or 0, 8)
                else:
                    body += self._u(offset, 4) + self._u((symbol << 8) | (rtype & 0xFF), 4)
                    if rela:
                        body += self._u(addend or 0, 4)
            entry = (24 if rela else 16) if wide else (12 if rela else 8)
            sections.append(_Section((".rela" if rela else ".rel") + target, SHT_RELA if rela else SHT_REL, 0x40,
                                     bytes(body), len(body), symtab_index, self.index(target), entry))
        shstrtab = bytearray(b"\0")
        sh_names = []
        for section in sections:
            if section.name:
                sh_names.append(len(shstrtab))
                shstrtab += section.name.encode() + b"\0"
            else:
                sh_names.append(0)
        shstr_name = len(shstrtab)
        shstrtab += b".shstrtab\0"
        sections.append(_Section(".shstrtab", SHT_STRTAB, 0, bytes(shstrtab), len(shstrtab)))
        sh_names.append(shstr_name)
        header_size = 64 if wide else 52
        out = bytearray(header_size)
        offsets = {}
        placed = []
        for section in sections:
            while len(out) % 8:
                out.append(0)
            offset = len(out)
            if section.type != SHT_NOBITS:
                out += section.data
            placed.append(offset)
            offsets[section.name] = (offset, section.size)
        while len(out) % 8:
            out.append(0)
        shoff = len(out)
        entsize = 64 if wide else 40
        for section, offset, name in zip(sections, placed, sh_names):
            if wide:
                out += (self._u(name, 4) + self._u(section.type, 4) + self._u(section.flags, 8) + self._u(0, 8) +
                        self._u(offset if section.type else 0, 8) + self._u(section.size, 8) +
                        self._u(section.link, 4) + self._u(section.info, 4) + self._u(8, 8) +
                        self._u(section.entsize, 8))
            else:
                out += (self._u(name, 4) + self._u(section.type, 4) + self._u(section.flags, 4) + self._u(0, 4) +
                        self._u(offset if section.type else 0, 4) + self._u(section.size, 4) +
                        self._u(section.link, 4) + self._u(section.info, 4) + self._u(8, 4) +
                        self._u(section.entsize, 4))
        ident = b"\x7fELF" + bytes([2 if wide else 1, 2 if self.big_endian else 1, 1, 0]) + bytes(8)
        out[0:16] = ident
        fields = []
        if wide:
            layout = [(16, 2, self.etype), (18, 2, self.machine), (20, 4, 1), (0x28, 8, shoff), (0x34, 2, 64),
                      (0x3A, 2, entsize), (0x3C, 2, len(sections)), (0x3E, 2, len(sections) - 1)]
        else:
            layout = [(16, 2, self.etype), (18, 2, self.machine), (20, 4, 1), (0x20, 4, shoff), (0x28, 2, 52),
                      (0x2E, 2, entsize), (0x30, 2, len(sections)), (0x32, 2, len(sections) - 1)]
        for at, width, value in layout:
            out[at:at + width] = self._u(value, width)
            fields.append((at, width))
        for index in range(len(sections)):
            base = shoff + index * entsize
            step = 8 if wide else 4
            fields += [(base + (24 if wide else 16), step), (base + (32 if wide else 20), step),
                       (base + (40 if wide else 24), 4), (base + (44 if wide else 28), 4)]
        return Built(bytes(out), shoff, offsets, fields)
