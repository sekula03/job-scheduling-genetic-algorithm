#!/usr/bin/env python3
"""Shared loader for job-duration input files.

Single source of truth (Python side) for the input format: whitespace-separated
positive integers, where spaces, tabs and newlines are all equivalent separators
so the layout across lines carries no meaning. The native C++ parser in
genalg.cpp follows the same contract.
"""

import sys


def load_jobs(path):
    """Return the file's positive integers as a flat list.

    Rejects the whole file (exits with a stderr message and code 1) on any
    non-integer token, any value <= 0, or a file with no values.
    """
    vals = []
    with open(path) as f:
        for tok in f.read().split():
            try:
                v = int(tok)
            except ValueError:
                sys.exit(f"error: {path}: invalid (non-integer) value {tok!r}")
            if v <= 0:
                sys.exit(f"error: {path}: job times must be positive integers (got {tok!r})")
            vals.append(v)
    if not vals:
        sys.exit(f"error: {path}: no job times found")
    return vals
