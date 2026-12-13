"""Mechanical, behavior-preserving repairs applied to a generated script before it is judged.

A small local model can spend dozens of iterations on a finding that needs a one-character
edit (it re-types the whole file and re-writes the same line). Where the fix is purely
mechanical and only ever makes the script *safer*, the forge applies it itself.
"""

from __future__ import annotations

import re

# ruff S103 / bandit B103: a mask is "too permissive" when it gives the group execute or
# write permission, or others execute or write permission (0o033).
_RISKY_BITS = 0o033

# The last literal octal mask in a chmod(...) call on one line (os.chmod or Path.chmod).
_CHMOD = re.compile(r"(\bchmod\s*\(.*)(0o[0-7]{3,4})(?=\s*[,)])")


def narrow_chmod_masks(source: str) -> tuple[str, list[str]]:
    """Clear the group/other write and execute bits of literal `chmod` masks.

    `os.chmod(path, 0o755)` becomes `os.chmod(path, 0o744)` (owner keeps everything, so a
    generated script stays executable for its owner). Only literal octal masks are touched and
    a mask can only get stricter. Returns the new source and a `"0o755 -> 0o744"` line for each
    change.
    """
    changes: list[str] = []

    def narrow(match: re.Match[str]) -> str:
        literal = match.group(2)
        mode = int(literal, 8)
        if not mode & _RISKY_BITS:
            return match.group(0)
        new = f"0o{mode & ~_RISKY_BITS:o}"
        changes.append(f"{literal} -> {new}")
        return match.group(1) + new

    out = "\n".join(
        _CHMOD.sub(narrow, line) if "chmod" in line else line
        for line in source.split("\n")
    )
    return out, changes
