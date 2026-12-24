# -*- coding: utf-8 -*-

"""
The Lambek calculus with a relevant modality ``!L*``, i.e. the free
biclosed category of :mod:`~discopy.lambek.categorial` with the bang of
:mod:`linear.monoidal <discopy.linear.monoidal>`: a banged type ``!x`` may be
copied by contraction, read once by dereliction and moved past any type by
exchange, see McPheat, Wijnholds, Sadrzadeh, Correia and Toumi
(`arXiv:2110.10641 <https://arxiv.org/abs/2110.10641>`_).

A term is a kappa term of :mod:`linear.monoidal <discopy.linear.monoidal>`
whose functions are words of exponential type, applied by :class:`Eval`: a
banged variable used twice is copied by :class:`Contraction`, brought where it
is read by :class:`Exchange`, and every other variable is used once and in
order.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Diagram
    Box
    Eval
    Curry
    Bang
    Dereliction
    Digging
    Contraction
    Weakening
    Exchange
    Laxator
    Functor
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let

Example
-------
*John sleeps. He snores.*: the subject ``John : !N`` is copied, one copy
read by dereliction for ``sleeps : N\\S``, the other passed to the anaphor
``He : !N\\N``, and the full stop puts the two sentences side by side.

>>> N, S = Ty("N"), Ty("S")
>>> John = Box("John", Ty(), N.bang())
>>> sleeps, snores = Box("sleeps", Ty(), N >> S), Box("snores", Ty(), N >> S)
>>> He, stop = Box("He", Ty(), N.bang() >> N), Box(".", S @ S, S @ S)
>>> from discopy.monoidal import let
>>> term = let(John(), lambda john: stop(
...     Eval(N >> S)(Dereliction(N)(john), sleeps()),
...     Eval(N >> S)(Eval(N.bang() >> N)(john, He()), snores())))
>>> diagram = term.eval()
>>> assert diagram.dom == Ty() and diagram.cod == S @ S
>>> assert Contraction(N) in diagram.boxes
"""

from __future__ import annotations

from discopy.linear import monoidal as bang
from discopy.abc import ClosedMonoidalCategory
from discopy.cat import category
from discopy.lambek import categorial
from discopy.utils import export


@category
class Diagram(bang.Diagram, categorial.Diagram):
    """
    A diagram of ``!L*``, i.e. both linear and biclosed.

    Parameters:
        inside (Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """


@Diagram.extend
class Functor(bang.Functor, categorial.Functor):
    """
    A functor from ``!L*`` into a closed monoidal category: the
    exponentials, evaluation and currying go through the closed structure of
    the codomain, and the bang and the structural boxes through its bang when
    it is linear. Into a category that is not closed, e.g. a monoidal one, send
    the underlying monoidal diagram with a :class:`~discopy.monoidal.Functor`,
    which takes them through ``ob_map`` and ``ar_map`` like generators.

    Example
    -------
    Into tensors, which are compact hence closed, ``N >> S`` is the internal
    hom ``N* @ S`` and its evaluation a cup.

    >>> from discopy import tensor
    >>> N, S = Ty("N"), Ty("S")
    >>> F = Functor(
    ...     ob_map={N: tensor.Dim(2), S: tensor.Dim(3)}, ar_map={},
    ...     cod=tensor.Diagram)
    >>> assert F(N >> S) == tensor.Dim(2, 3)
    >>> assert F(Eval(N >> S)).dom == tensor.Dim(2, 2, 3)
    >>> assert F(Eval(N >> S)).cod == tensor.Dim(3)

    >>> from discopy import monoidal
    >>> Functor(ob_map={}, ar_map={}, cod=monoidal.Diagram)
    Traceback (most recent call last):
    ...
    TypeError: lambek.modality.Functor requires a codomain of \
abc.ClosedMonoidalCategory, got monoidal.Diagram.
    """
    dom = cod = Diagram
    requires = ClosedMonoidalCategory


class TermBase(bang.TermBase):
    """
    A kappa term of ``!L*``, see :class:`~discopy.linear.monoidal.TermBase`.

    >>> from discopy.monoidal import let
    >>> N = Ty("N")
    >>> john = Box("John", Ty(), N.bang())
    >>> term = let(john(), lambda j: Dereliction(N)(j))
    >>> assert isinstance(term, TermBase.Let)
    >>> assert term.eval() == john >> Dereliction(N)
    """
    arrow = Diagram


Diagram.TermBase = Diagram.ob.TermBase = TermBase

export(__name__)
