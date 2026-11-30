"""Compatibility entry point for :mod:`projects.docsync_retrieval.benchmark`."""

import sys

from projects.docsync_retrieval import benchmark as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
