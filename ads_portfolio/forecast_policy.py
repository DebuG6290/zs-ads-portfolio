"""Compatibility entry point for :mod:`projects.nhs_prescription_forecasting.policy`."""

import sys

from projects.nhs_prescription_forecasting import policy as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
