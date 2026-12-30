# -*- coding: utf-8 -*-

"""
Iteration and traces in cocartesian categories, see
:mod:`~discopy.traced` for the laws.

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    iterate
    trace_from_iteration
"""

from discopy.abc import CocartesianCategory
from discopy.traced.symmetric import _trace
from discopy.utils import assert_isinstance, assert_istraceable


def iterate(f, trace=_trace):
    """
    The iteration ``X -> B`` of ``f : X -> B @ X``. Merge the initial
    input with the summand that asks for another step.

    >>> from discopy.python.additive import Function
    >>> f = Function(lambda x: (x - 1, 1) if x else (42, 0), int, (int, int))
    >>> assert iterate(f)(3) == 42
    """
    assert_isinstance(f, CocartesianCategory)
    n = len(f.dom)
    assert_istraceable(f, n)
    return trace(f.ar.merge(f.dom) >> f, n)


def trace_from_iteration(f, iterate, n=1):
    """
    Trace ``f : A @ X -> B @ X`` over the last ``n`` summands ``X``.
    Start in ``A``, then iterate the restriction to ``X`` until reaching ``B``.

    >>> from discopy.python.additive import Function, Ty
    >>> X = Ty(int)
    >>> assert trace_from_iteration(Function.swap(X, X), iterate)(3) == 3
    """
    assert_isinstance(f, CocartesianCategory)
    assert_istraceable(f, n)
    if not n:
        return f
    C, A, B, X = f.ar, f.dom[:-n], f.cod[:-n], f.dom[-n:]
    x = iterate(C.noise(A) @ C.id(X) >> f)
    return C.id(A) @ C.noise(X) >> f >> C.id(B) @ x >> C.merge(B)
