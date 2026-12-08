import importlib.util

__all__ = ["get_relative_response", "get_relative_response_led"]

from ._cond import _force_missing
from .response import get_relative_response, get_relative_response_led

"""Conditional import of the ice fitting code."""

if importlib.util.find_spec("numba") and importlib.util.find_spec("psfsim") and not _force_missing[0]:
    from .build_trend_file import MnemonicTable, _dlcommand, build_trend_file_main
    from .icefit import icefit_main

    __all__.append("icefit_main")
    __all__.append("build_trend_file_main")
    __all__.append("_dlcommand")
    __all__.append("MnemonicTable")

else:

    def icefit_main(*args, **kwargs):
        """Give a warning."""
        raise ImportError("Run 'pip install solid_waffle[psf]' to use the PSF features.")

    def build_trend_file_main(*args, **kwargs):
        """Give a warning."""
        raise ImportError("Run 'pip install solid_waffle[psf]' to use the PSF features.")

    def _dlcommand(*args, **kwargs):
        """Give a warning."""
        raise ImportError("Run 'pip install solid_waffle[psf]' to use the PSF features.")

    class MnemonicTable:
        """Give a warning."""

        def __init__(*args, **kwargs):
            raise ImportError("Run 'pip install solid_waffle[psf]' to use the PSF features.")
