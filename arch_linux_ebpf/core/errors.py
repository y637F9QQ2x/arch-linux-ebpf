"""The only exceptions the core raises for bad input, exceeded limits or cancellation, and the bounded warning list."""

from __future__ import annotations

from typing import Callable, Iterable, Iterator, List, Optional, Tuple, TypeVar

#: The exceptions (``BoundedNotes`` and ``MAX_NOTES`` are imported by name).
__all__ = ["AnalysisCancelled", "LimitError", "ParseError"]

T = TypeVar("T")

#: Warnings kept by one :class:`BoundedNotes` list; the ones after that are only counted.
MAX_NOTES = 1000
#: Items between two polls of a cancellation callback in every core pass over input-sized data (see :func:`poll`).
POLL_EVERY = 4096


class ParseError(Exception):
    """The input is not what it claims to be (truncated, inconsistent or of the wrong format)."""


class LimitError(ParseError):
    """The input asks for more work or memory than the documented limits allow."""


class AnalysisCancelled(Exception):
    """The caller's cancellation callback asked the work to stop."""


def poll(cancelled: Optional[Callable[[], bool]], count: int, where: str, every: int = POLL_EVERY) -> None:
    """The one cancellation check of the core: every pass over input-sized data (relocations, symbols, sites,
    record entries, code) calls this with its running item count, so the callback runs once every ``every``
    items (O(1) work in between) and :class:`AnalysisCancelled` names the pass that stopped."""
    if cancelled is not None and count % every == 0 and cancelled():
        raise AnalysisCancelled(f"cancelled while {where}")


def polled(items: Iterable[T], cancelled: Optional[Callable[[], bool]], where: str,
           every: int = POLL_EVERY) -> Iterator[T]:
    """``items`` one by one, polling ``cancelled`` (through :func:`poll`) before the first and then every
    ``every`` items: the one wrapper every loop over input-sized data (symbols, sections, sites, record entries)
    iterates through, so that no such loop runs without a cancellation check."""
    for count, item in enumerate(items):
        poll(cancelled, count, where, every)
        yield item


class _Overflow(str):
    """The closing line of a frozen :class:`BoundedNotes` list: the text says, and ``count`` holds, how many
    warnings were dropped, so that a later list built from it keeps counting them."""

    count: int = 0


class BoundedNotes:
    """A warning list that keeps the first ``limit`` texts and counts the rest.

    Every list of warnings derived from the input goes through this class, so
    that no input (a million bad symbol names, say) can make the warnings, the
    report or the stored metadata grow without bound.  :meth:`freeze` returns
    the kept texts and, when some were dropped, one closing line saying how
    many; extending another list with that tuple carries the count over.
    """

    def __init__(self, limit: int = MAX_NOTES, initial: Iterable[str] = ()) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("the limit must be a positive int")
        self.limit = limit
        self._items: List[str] = []
        self.dropped = 0
        self.extend(initial)

    def append(self, text: str) -> None:
        if isinstance(text, _Overflow):
            self.dropped += text.count
        elif len(self._items) < self.limit:
            self._items.append(str(text))
        else:
            self.dropped += 1

    def extend(self, texts: Iterable[str]) -> None:
        for text in texts:
            self.append(text)

    @property
    def items(self) -> Tuple[str, ...]:
        """The kept texts (without the closing line)."""
        return tuple(self._items)

    @property
    def total(self) -> int:
        """How many warnings were added in all, kept or dropped."""
        return len(self._items) + self.dropped

    def __len__(self) -> int:
        return len(self._items)

    def freeze(self) -> Tuple[str, ...]:
        if not self.dropped:
            return tuple(self._items)
        closing = _Overflow(f"{self.dropped} more warnings are not listed (only the first {self.limit} are kept)")
        closing.count = self.dropped
        return tuple(self._items) + (closing,)
