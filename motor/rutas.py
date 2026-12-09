"""Rutas de los recursos distribuidos con Deslinde."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CLASIFICADOR = RAIZ / "modelos" / "clasificador"
RECUPERACION = RAIZ / "modelos" / "recuperacion"
OCR = RAIZ / "modelos" / "ocr"
