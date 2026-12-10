"""Rutas de los recursos distribuidos con Deslinde."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CLASIFICADOR = RAIZ / "models" / "classifier"
RECUPERACION = RAIZ / "models" / "retrieval"
OCR = RAIZ / "models" / "ocr"
