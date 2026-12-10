#!/usr/bin/env python3
"""Advanced command-line interface for Deslinde."""
import sys

from engine.revision import execution_provenance, main, run_collection_audit

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Deslinde error: {exc}")
