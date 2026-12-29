"""Pack the objects and listings that build.sh produced into ../golden_objects.py (zlib + base64, text only)."""

from __future__ import annotations

import base64
import textwrap
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ("el_v1", "el_v2", "el_v3", "el_v4", "eb_v2", "eb_v4")
HEADER = '''"""Golden eBPF objects compiled by clang from tests/golden/golden.c, with llvm-objdump's text as the oracle.

Each entry holds an object file and its ``llvm-objdump -dr`` listing, both
zlib-compressed and base64-encoded so the repository keeps text files only.
``tests/golden/build.sh`` regenerates them (see ``tests/golden/PROVENANCE.md``).
Names: ``el``/``eb`` = little/big endian, ``v1`` to ``v4`` = ``-mcpu`` level.
"""

from __future__ import annotations

import base64
import zlib

NAMES = ("el_v1", "el_v2", "el_v3", "el_v4", "eb_v2", "eb_v4")


def _blob(text: str) -> bytes:
    return zlib.decompress(base64.b64decode("".join(text.split())))


def object_bytes(name: str) -> bytes:
    return _blob(_OBJECTS[name][0])


def objdump_text(name: str) -> str:
    return _blob(_OBJECTS[name][1]).decode("utf-8")


def big_endian(name: str) -> bool:
    return name.startswith("eb")


_OBJECTS = {'''


def main() -> None:
    lines = [HEADER]
    for name in NAMES:
        lines.append(f'    "{name}": (')
        for suffix in (".o", ".dis"):
            blob = base64.b64encode(zlib.compress((HERE / (name + suffix)).read_bytes(), 9)).decode()
            wrapped = textwrap.wrap(blob, 100)
            lines.append("        (" + "\n         ".join(f'"{line}"' for line in wrapped) + "),")
        lines.append("    ),")
    lines.append("}\n")
    (HERE.parent / "golden_objects.py").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
