#!/usr/bin/env python3
"""Compatibility launcher; the installed CLI also supports one-shot commands."""

import sys

from gpuctl.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--gpu" in argv and argv[-1] == "--gpu":
        raise SystemExit("--gpu requires an index or PCI-slot substring")
    main(argv)
