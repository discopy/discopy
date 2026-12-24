# -*- coding: utf-8 -*-

"""
Categories with delayed feedback, one module per level of the hierarchy.
The wires of a feedback diagram carry a time step. A trace is a feedback
whose memory is not delayed, see :mod:`~discopy.traced`.

.. autosummary::
    :template: module.rst
    :toctree: ../_api

    cat
    monoidal
    spacial
    balanced
    symmetric
    copydiscard
    comarkov
    biproduct
    closed

The ordinary modules are not feedback categories, except
:mod:`~discopy.pivotal` and the levels below it, whose wires still carry a
time step. See :mod:`~discopy.stream` for the interpretation of streams,
the main example of a feedback category.
"""

from discopy.feedback import (  # noqa: F401
    monoidal, cat, spacial, balanced, symmetric, copydiscard, markov,
    comarkov, biproduct, closed)
