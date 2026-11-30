"""Compatibility entry point for :mod:`projects.docsync_retrieval.review`."""

import sys

from projects.docsync_retrieval import review as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
