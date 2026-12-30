# -*- coding: utf-8 -*-

"""
The former name of :mod:`~discopy.feedback.closed.copydiscard`: every name of
this module is a deprecated alias of the one there, kept for one release.
"""

import discopy.feedback.closed.copydiscard as new
from discopy.utils import deprecated_alias

ALIASES = {
    name: f"discopy.feedback.closed.copydiscard.{name}"
    for name in dir(new) if not name.startswith("_")}

# pylint: disable-next=undefined-all-variable
__all__ = tuple(ALIASES)  # noqa: F822
__getattr__ = deprecated_alias(__name__, ALIASES)
