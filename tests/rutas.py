"""Ubicación del código y de las colecciones opcionales de integración."""
import os
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_data_override = os.environ.get("DESLINDE_TEST_DATA")
DATA_ROOT = Path(_data_override).expanduser() if _data_override else PROJECT_ROOT.parent / "Data"
if _data_override and not DATA_ROOT.is_dir():
    raise FileNotFoundError(f"DESLINDE_TEST_DATA apunta a una carpeta inexistente: {DATA_ROOT}")


def requiere_datos(folder):
    """Una ruta configurada explícitamente exige los datos de la prueba."""
    if _data_override and not folder.is_dir():
        raise FileNotFoundError(f"Falta la colección de prueba en {folder}")
    return unittest.skipUnless(folder.is_dir(), f"Faltan los datos de prueba en {folder}")
