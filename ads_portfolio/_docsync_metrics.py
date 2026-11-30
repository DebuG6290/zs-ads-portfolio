"""Compatibility entry point for :mod:`projects.docsync_retrieval._docsync_metrics`."""

import sys

from projects.docsync_retrieval import _docsync_metrics as _implementation

sys.modules[__name__] = _implementation
