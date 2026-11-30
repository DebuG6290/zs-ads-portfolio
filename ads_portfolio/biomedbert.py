"""Compatibility entry point for :mod:`projects.adverse_event_triage.biomedbert`."""

import sys

from projects.adverse_event_triage import biomedbert as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
