"""Creates a clean submission ZIP (no installed libraries, caches, test output, secrets or derived split files).
Usage: .venv\\Scripts\\python.exe scripts\\make_submission_zip.py [output.zip]   (default: ..\\FairMed-AI-submission.zip)
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "FairMed-AI-submission.zip"
SKIP_DIRS = {".venv", "node_modules", ".next", "test-results", "playwright-report", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git", ".vscode", ".idea"}
SKIP_SUFFIX = {".pyc", ".log", ".tsbuildinfo"}


def keep(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if any(part in SKIP_DIRS for part in rel.parts) or p.suffix in SKIP_SUFFIX or p.name.startswith(".scratch"):
        return False
    if p.name.startswith(".env") and p.name != ".env.example" and not p.name.endswith(".env.example"):
        return False
    if rel.parts[:2] == ("data", "processed") and p.name != ".gitkeep":
        return False
    return True


files = sorted(p for p in ROOT.rglob("*") if p.is_file() and keep(p))
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, Path("FairMed-AI") / p.relative_to(ROOT))
print(f"{len(files)} files -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
