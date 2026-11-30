"""Compatibility entry point for :mod:`projects.docsync_retrieval._markdown_sections`."""

import sys

from projects.docsync_retrieval import _markdown_sections as _implementation

sys.modules[__name__] = _implementation
