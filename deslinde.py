#!/usr/bin/env python3
"""Interfaz de línea de comandos de Deslinde."""
import sys

from engine.revision import execution_provenance, main, run_collection_audit

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Error en Deslinde Final: {exc}")
