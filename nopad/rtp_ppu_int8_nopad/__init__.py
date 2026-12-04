"""The optional Sail PPU INT8 no-pad GEMM provider."""

import os
from pathlib import Path

import torch  # load libtorch before importing the native extension

from . import _native

NOPAD_API_VERSION = 1

_sdk = os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or "/usr/local/PPU_SDK"
_native.init(str(Path(__file__).resolve().parent), _sdk)
grouped_int8_nopad = _native.grouped_int8_nopad

__all__ = ["NOPAD_API_VERSION", "grouped_int8_nopad"]
