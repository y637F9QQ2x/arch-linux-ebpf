"""The core's exception hierarchy."""

from __future__ import annotations

import random

import pytest

from arch_linux_ebpf.core import errors


def test_hierarchy():
    assert issubclass(errors.LimitError, errors.ParseError)
    assert not issubclass(errors.AnalysisCancelled, errors.ParseError)
    assert set(errors.__all__) == {"AnalysisCancelled", "LimitError", "ParseError"}


def test_bounded_notes_keep_the_first_and_count_the_rest():
    notes = errors.BoundedNotes(3)
    notes.extend(f"w{i}" for i in range(10))
    assert notes.items == ("w0", "w1", "w2") and len(notes) == 3 and notes.dropped == 7 and notes.total == 10
    frozen = notes.freeze()
    assert frozen[:3] == ("w0", "w1", "w2") and len(frozen) == 4
    assert frozen[-1] == "7 more warnings are not listed (only the first 3 are kept)" and isinstance(frozen[-1], str)
    # a list built from a frozen one keeps counting what the first dropped (its closing line is not a warning)
    carried = errors.BoundedNotes(5, initial=frozen)
    carried.append("later")
    assert carried.items == ("w0", "w1", "w2", "later") and carried.total == 11
    assert carried.freeze()[-1].startswith("7 more warnings")
    tight = errors.BoundedNotes(2, initial=frozen)
    assert tight.items == ("w0", "w1") and tight.total == 10 and tight.freeze()[-1].startswith("8 more")
    assert errors.BoundedNotes(initial=["a"]).freeze() == ("a",) and errors.BoundedNotes().limit == errors.MAX_NOTES


def test_bounded_notes_property_any_input_stays_bounded():
    """Property: whatever is appended, the frozen list holds at most limit + 1 texts and the counts add up."""
    rng = random.Random(5)
    for _round in range(200):
        limit = rng.randint(1, 20)
        notes = errors.BoundedNotes(limit)
        added = 0
        for _step in range(rng.randint(0, 60)):
            if rng.random() < 0.1:
                inner = errors.BoundedNotes(rng.randint(1, 5), initial=[str(i) for i in range(rng.randint(0, 9))])
                notes.extend(inner.freeze())
                added += inner.total
            else:
                notes.append(str(rng.random()))
                added += 1
        frozen = notes.freeze()
        assert len(frozen) <= limit + 1 and notes.total == added
        assert errors.BoundedNotes(limit, initial=frozen).total == added


def test_bounded_notes_reject_a_bad_limit():
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            errors.BoundedNotes(limit)
