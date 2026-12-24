"""state_spending lives at the repo root, outside every workspace package, so the repo root goes on the path here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
