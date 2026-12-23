"""Gemeinsames für alle Tests: Demo-Ordner und `tools/` im Importpfad."""

import sys
from pathlib import Path

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))
sys.path.insert(0, str(ORDNER / "tools"))
