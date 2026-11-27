"""Write a build-only copy of Resin's manifest for the serving image.

The pinned repository is a uv workspace whose members (`models/*`) are not part
of this engine. The image installs `resin` alone with `--no-deps`, so the copy
keeps `[build-system]`, `[project]` and `[tool.maturin]` and drops the
workspace, dependency-group and lint tables that reference absent members.
No Resin source code is modified.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

KEEP = ("build-system", "project", "tool.maturin")
DROP = ("dependency-groups", "tool.uv", "tool.ruff", "tool.pytest", "tool.ty")


def trim(text: str) -> str:
    out: list[str] = []
    keeping = True
    for line in text.splitlines(keepends=True):
        header = re.fullmatch(r"\[\[?([A-Za-z0-9_.-]+)]]?\s*", line.strip() or " ")
        if header:
            name = header.group(1)
            keeping = any(
                name == k or name.startswith(f"{k}.") for k in KEEP
            ) and not any(name == d or name.startswith(f"{d}.") for d in DROP)
        if keeping:
            out.append(line)
    return "".join(out)


def main() -> int:
    source, destination = (Path(value) for value in sys.argv[1:3])
    text = trim(source.read_text())
    for required in ("[build-system]", "[project]", "[tool.maturin]"):
        if required not in text:
            raise SystemExit(f"trimmed manifest lost {required}")
    destination.write_text(text)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
