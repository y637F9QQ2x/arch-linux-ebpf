"""The bounds-checked byte reader."""

from __future__ import annotations

import pytest

from arch_linux_ebpf.core.errors import ParseError
from arch_linux_ebpf.core.reader import ByteReader


def test_integers_in_both_byte_orders():
    data = bytes(range(16))
    little, big = ByteReader(data), ByteReader(data, big_endian=True)
    assert little.u16(0) == 0x0100 and big.u16(0) == 0x0001
    assert little.u32(4) == 0x07060504 and big.u32(4) == 0x04050607
    assert little.u64(8) == 0x0F0E0D0C0B0A0908 and len(little) == 16
    assert little.u8(15) == 15 and ByteReader(b"\xff\xff").sint(0, 2) == -1
    assert little.bytes_at(2, 3) == b"\x02\x03\x04"
    assert ByteReader(memoryview(data)).u8(1) == 1 and ByteReader(bytearray(data)).u8(2) == 2


@pytest.mark.parametrize("call", [lambda r: r.u32(14), lambda r: r.u8(16), lambda r: r.u8(-1),
                                  lambda r: r.bytes_at(0, 17), lambda r: r.bytes_at(4, -1),
                                  lambda r: r.cstring(16, 4), lambda r: r.cstring(-2, 4)])
def test_reads_past_the_end_raise_parse_error(call):
    with pytest.raises(ParseError):
        call(ByteReader(bytes(16)))


def test_strings():
    reader = ByteReader(b"abc\0def")
    assert reader.cstring(0, 100) == ("abc", True)
    assert reader.cstring(4, 100) == ("def", False)
    assert reader.cstring(0, 2) == ("ab", False)
    assert ByteReader(b"\xff\0").cstring(0, 4) == ("\ufffd", True)


def test_needs_bytes():
    with pytest.raises(TypeError):
        ByteReader("text")
