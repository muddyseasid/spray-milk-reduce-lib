"""Package module entrypoint supporting `python3 -m spray_milk_reduce`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from spray_milk_reduce.cli import main as cli_main


def _resolve_argv(argv: Sequence[str] | None = None) -> list[str]:
    """Normalize CLI arguments and default to demo when invoked without args."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        default_cmd = os.environ.get("SPRAY_MILK_DEFAULT_CMD", "demo").strip()
        return [default_cmd or "demo"]
    return args


def entrypoint(argv: Sequence[str] | None = None) -> int:
    """Execute the normalized CLI command and return a process exit code."""
    normalized = _resolve_argv(argv)
    try:
        return cli_main(normalized)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        sys.stderr.write(f"spray_milk_reduce fatal error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(entrypoint())
