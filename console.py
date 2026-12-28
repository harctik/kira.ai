"""
console.py - Let the command line tools print any text.
Windows uses a legacy code page when output is redirected or piped, so printing
emoji or non-Latin text raises UnicodeEncodeError there.
"""

import sys


def use_utf8():
    """Switch the standard streams to UTF-8, replacing what cannot be encoded."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass  # stream already in use or closed
