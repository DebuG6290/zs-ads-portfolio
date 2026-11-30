"""Compatibility entry point for :mod:`projects.nhs_prescription_forecasting.backtest`."""

import sys
from importlib import import_module
from pathlib import Path

if not __package__:
    # Support running the original file directly from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_implementation = import_module("projects.nhs_prescription_forecasting.backtest")

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
