#!/usr/bin/env python3
"""Report the local Python environment without importing third-party packages."""

import importlib.util
import platform
import sys


def main():
    """Print interpreter details and optional package availability."""
    in_virtual_environment = (
        sys.prefix != sys.base_prefix or hasattr(sys, "real_prefix")
    )

    print(f"Python: {platform.python_version()}")
    print(f"Interpreter: {sys.executable}")
    print(f"Virtual environment: {'active' if in_virtual_environment else 'inactive'}")
    print("Optional packages:")
    for package in ("torch", "ultralytics"):
        available = importlib.util.find_spec(package) is not None
        print(f"  {package}: {'found' if available else 'not found'}")


if __name__ == "__main__":
    main()
