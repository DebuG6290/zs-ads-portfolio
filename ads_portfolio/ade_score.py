"""Compatibility entry point for :mod:`projects.adverse_event_triage.score`."""

import sys

from projects.adverse_event_triage import score as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
