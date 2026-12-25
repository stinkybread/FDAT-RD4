"""Install FDAT-RD4 into a Spandrel package (chaiNNer, traiNNer-redux venv, or any Python env).

Usage (run with the Python whose Spandrel you want to patch):
    python install_spandrel.py                 # uses `import spandrel` from this interpreter
    python install_spandrel.py <path\\to\\spandrel>   # explicit spandrel package folder

chaiNNer example:
    "%APPDATA%\\chaiNNer\\python\\python\\python.exe" install_spandrel.py

Re-running is safe (idempotent). A backup of main_registry.py is written once as main_registry.py.bak.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "FDATRD4"


def find_spandrel() -> Path:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1]).resolve()
        if (p / "spandrel").is_dir() and not (p / "architectures").is_dir():
            p = p / "spandrel"
        return p
    import spandrel  # noqa: PLC0415

    return Path(spandrel.__file__).resolve().parent


def patch_registry(reg: Path) -> str:
    text = reg.read_text(encoding="utf-8")
    if "auto_register_arches" in text:
        return "auto-registry detected (no patch needed)"
    if "FDATRD4" in text:
        return "already registered"
    anchor = "from ..architectures import ("
    if anchor not in text or "MAIN_REGISTRY.add(" not in text:
        raise SystemExit(f"Unrecognised main_registry.py layout: {reg}\nRegister FDATRD4 manually.")
    bak = reg.with_suffix(".py.bak")
    if not bak.exists():
        shutil.copy2(reg, bak)
    text = text.replace(anchor, anchor + "\n    FDATRD4,", 1)
    add_start = text.index("MAIN_REGISTRY.add(")
    close = text.rindex(")")
    if close < add_start:
        raise SystemExit("Could not locate end of MAIN_REGISTRY.add(...); register FDATRD4 manually.")
    head = text[:close].rstrip()
    if not head.endswith(","):
        head += ","
    text = head + "\n    ArchSupport.from_architecture(FDATRD4.FDATRD4Arch()),\n" + text[close:]
    reg.write_text(text, encoding="utf-8")
    return "registered in MAIN_REGISTRY"


def main() -> None:
    sp = find_spandrel()
    arch_dir = sp / "architectures"
    reg = sp / "__helpers" / "main_registry.py"
    if not arch_dir.is_dir() or not reg.is_file():
        raise SystemExit(f"Not a Spandrel package: {sp}")
    dst = arch_dir / "FDATRD4"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("__pycache__"))
    status = patch_registry(reg)
    print(f"Copied FDATRD4 -> {dst}")
    print(f"main_registry.py: {status}")

    try:
        import importlib

        for mod in [m for m in list(sys.modules) if m == "spandrel" or m.startswith("spandrel.")]:
            del sys.modules[mod]
        sys.path.insert(0, str(sp.parent))
        importlib.import_module("spandrel")
        from spandrel import MAIN_REGISTRY  # noqa: PLC0415

        ok = any(a.architecture.id == "FDAT-RD4" for a in MAIN_REGISTRY.architectures())
        print("Verification:", "FDAT-RD4 is registered in Spandrel." if ok else "FDAT-RD4 NOT found - check the log above.")
    except Exception as e:  # verification is best-effort (e.g. torch missing in this interpreter)
        print(f"Verification skipped ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
