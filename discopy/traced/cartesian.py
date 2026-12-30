# -*- coding: utf-8 -*-

"""
Conway fixed points and traces in cartesian categories, see
:mod:`~discopy.traced` for the laws.

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    fix
    trace_from_fix
"""

from discopy.abc import CartesianCategory
from discopy.traced.symmetric import _trace
from discopy.utils import assert_isinstance, assert_istraceable


def fix(f, trace=_trace):
    """
    The fixed point ``A -> X`` of ``f : A @ X -> X``. Copy the result,
    returning one copy and feeding the other back.

    >>> from discopy.python.multiplicative import Function
    >>> f = Function(lambda a, x: min(a, x + 1), (int, int), int)
    >>> assert fix(f)(3) == 3
    """
    assert_isinstance(f, CartesianCategory)
    n = len(f.cod)
    assert_istraceable(f, n)
    return trace(f >> f.ar.copy(f.cod), n)


def trace_from_fix(f, fix, n=1):
    """
    Trace ``f : A @ X -> B @ X`` over the last ``n`` wires ``X``.
    Solve the second component with ``fix`` and substitute in the first.

    >>> from discopy.python.multiplicative import Function
    >>> f = Function(lambda a, x: (2 * x, a), (int, int), (int, int))
    >>> assert trace_from_fix(f, fix)(3) == 6
    """
    assert_isinstance(f, CartesianCategory)
    assert_istraceable(f, n)
    if not n:
        return f
    C, A, B, X = f.ar, f.dom[:-n], f.cod[:-n], f.dom[-n:]
    x = fix(f >> C.discard(B) @ C.id(X))
    return C.copy(A) >> C.id(A) @ x >> f >> C.id(B) @ C.discard(X)
