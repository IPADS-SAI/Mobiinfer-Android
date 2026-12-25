#!/usr/bin/env python3
"""Compatibility entry point delegating full-release APK checks to scripts/ci/check-apk-packaging.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Optional, Sequence

_UNIFIED_PATH = Path(__file__).resolve().parents[2] / "scripts/ci/check-apk-packaging.py"
_SPEC = importlib.util.spec_from_file_location("_mobi_check_apk_packaging", _UNIFIED_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_UNIFIED = importlib.util.module_from_spec(_SPEC)
sys.modules["_mobi_check_apk_packaging"] = _UNIFIED
_SPEC.loader.exec_module(_UNIFIED)

ABI_PREFIX = _UNIFIED.ABI_PREFIX
RELEASE_HOST_LIBS = _UNIFIED.RELEASE_HOST_LIBS
SKEL_ISA = _UNIFIED.SKEL_ISA


def check_release_apk(path: Path) -> list[str]:
    """Validate full release APK (all 15 host libs, 10 skel e_flags, and 16 KB PT_LOAD alignment)."""
    errors, _ = _UNIFIED.validate_apk_packaging(path, full_release=True)
    return errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli_args = list(sys.argv[1:] if argv is None else argv)
    return int(_UNIFIED.main(["--full-release", *cli_args]))


if __name__ == "__main__":
    raise SystemExit(main())
