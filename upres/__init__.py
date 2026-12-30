"""Upres: local AI video upscaling and restoration."""

import os

# Many small sums run faster without threads of their own, as the work around them already uses all cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "2.10.1"
