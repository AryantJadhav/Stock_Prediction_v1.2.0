#!/usr/bin/env python3
"""Root executable runner for Branch C."""
import sys
from pathlib import Path

# Add package root to python path
pkg_root = Path(__file__).resolve().parent
if str(pkg_root) not in sys.path:
    sys.path.insert(0, str(pkg_root))

from branch_c.cli import main

if __name__ == "__main__":
    main()
