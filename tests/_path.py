"""Make the packages in src/ importable when the tests run with ``python3 -I`` (no cwd on sys.path)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
