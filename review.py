#!/usr/bin/env python3
"""English public entry point for a reproducible scientific review."""
import sys
from ejecutar_jurado import main

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Deslinde error: {exc}")
