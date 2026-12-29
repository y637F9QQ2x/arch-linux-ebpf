"""Bounds-checked reads over caller-supplied bytes.

Every read checks its range first and raises :class:`ParseError` when the data
is too short, so no ``IndexError`` or ``struct.error`` can escape.
"""

from __future__ import annotations

from .errors import ParseError

__all__ = ["ByteReader"]


class ByteReader:
    """Random-access integer and string reads over a ``memoryview`` of the input."""

    __slots__ = ("_data", "_order", "big_endian")

    def __init__(self, data, big_endian: bool = False) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("ByteReader needs bytes, bytearray or memoryview")
        self._data = memoryview(data).cast("B") if isinstance(data, memoryview) else memoryview(data)
        self.big_endian = bool(big_endian)
        self._order = "big" if big_endian else "little"

    def __len__(self) -> int:
        return len(self._data)

    def check(self, offset: int, length: int, what: str = "data") -> None:
        """Raise ParseError unless ``offset .. offset + length`` lies inside the input."""
        if offset < 0 or length < 0 or offset + length > len(self._data):
            raise ParseError(f"{what} at offset {offset:#x} (+{length:#x}) runs past the end of the input "
                             f"({len(self._data):#x} bytes)")

    def bytes_at(self, offset: int, length: int, what: str = "data") -> bytes:
        self.check(offset, length, what)
        return bytes(self._data[offset:offset + length])

    def uint(self, offset: int, width: int, what: str = "integer") -> int:
        self.check(offset, width, what)
        return int.from_bytes(self._data[offset:offset + width], self._order)

    def sint(self, offset: int, width: int, what: str = "integer") -> int:
        self.check(offset, width, what)
        return int.from_bytes(self._data[offset:offset + width], self._order, signed=True)

    def u8(self, offset: int, what: str = "byte") -> int:
        return self.uint(offset, 1, what)

    def u16(self, offset: int, what: str = "u16") -> int:
        return self.uint(offset, 2, what)

    def u32(self, offset: int, what: str = "u32") -> int:
        return self.uint(offset, 4, what)

    def u64(self, offset: int, what: str = "u64") -> int:
        return self.uint(offset, 8, what)

    def cstring(self, offset: int, limit: int, what: str = "string") -> tuple:
        """``(text, complete)``: the NUL-terminated string at ``offset``, at most ``limit`` bytes long.

        ``complete`` is False when no NUL was found within ``limit`` bytes or
        before the end of the input; the text is then cut there.
        """
        if offset < 0 or offset >= len(self._data):
            raise ParseError(f"{what} at offset {offset:#x} is outside the input")
        end = min(len(self._data), offset + max(0, limit))
        chunk = bytes(self._data[offset:end])
        nul = chunk.find(b"\0")
        complete = nul >= 0
        if complete:
            chunk = chunk[:nul]
        return chunk.decode("utf-8", "replace"), complete
