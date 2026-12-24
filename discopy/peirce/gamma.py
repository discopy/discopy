"""
Peirce's gamma graphs: the beta graphs of :mod:`~discopy.peirce.beta` with
the bubbles :class:`Believe`, :class:`Desire`, :class:`Necessary` and
:class:`Possible`. As a :class:`~discopy.peirce.alpha.Cut` is the
complement, a map from each homset ``Hom(x, y)`` to itself, so is a
modality, but for the agent of a belief or a desire: ``Believe(d)`` goes from
``A @ x`` to ``y``, an extra input wire of the type :data:`A` of agents, so
that the agent is a line of identity like any other, which can be named,
shared, quantified and cut. ``John >> Believe(d)`` is "John believes ``d``",
``~(Spider(0, 1, A) >> ~Believe(d))`` is "everyone believes ``d``" and
``Spider(0, 1, A) >> Desire(d)`` is "someone wants ``d``".

A :class:`Model` reads a diagram in Rel over a set of worlds, by Kripke
semantics: its :meth:`Diagram.to_beta` threads a line of identity for the
current world through every box, and sends ``Believe(d)`` to the beta diagram
``~(Believe @ x >> ~d)`` that holds at a world and an agent when ``d`` holds at
every world the box ``Believe`` from ``W @ A`` to ``W``, the beliefs of each
agent, reaches from them. Cuts and lines of identity are then those of beta,
see :class:`beta.Model <discopy.peirce.beta.Model>`. Belief obeys the laws of
KD45 and desire those of KD for each agent, each a law of :class:`Model`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Diagram
    Box
    Modality
    Believe
    Desire
    Necessary
    Possible
    Everywhere
    Tell
    Should
    May
    Request
    Ask
    Functor
    Model
    EventModel
    Sort
    Exp
    Syntax
    Formula
    Constant
    Variable
    Application
    Lambda
    Kappa

John believes that it rains
---------------------------
John believes that it rains and Mary wants it to, in a model of two worlds
and two agents, rain falling only in the second world. John's beliefs see
only the second world and Mary's desires only the first, so John believes it
and Mary does not want it, at both worlds. Everyone believes it only if Mary
does, whose beliefs see the first world, and someone wants it, John:

>>> rain = Box("rain", Ty(), Ty())
>>> John, Mary = Box("John", Ty(), A), Box("Mary", Ty(), A)
>>> john, mary = John >> Believe(rain), Mary >> Desire(rain)
>>> everyone = ~(Spider(0, 1, A) >> ~Believe(rain))
>>> someone = Spider(0, 1, A) >> Desire(rain)
>>> print(Believe(rain), "|", everyone)
Believe(rain) | ~(Spider(0, 1, A) >> ~Believe(rain))
>>> M = Model(ob={"W": 2, "A": 2}, ar={
...     "rain": [0, 1], "John": [[1, 0], [1, 0]], "Mary": [[0, 1], [0, 1]],
...     "Believe": [[[0, 1], [1, 0]], [[0, 1], [1, 0]]],
...     "Desire": [[[0, 1], [1, 0]], [[0, 1], [1, 0]]]})
>>> for d in (rain, john, mary, everyone, someone):
...     print(M(d).array.astype(int).tolist())
[0, 1]
[1, 1]
[0, 0]
[0, 0]
[1, 1]
>>> (john @ mary).draw(doctest="docs/_static/peirce/gamma.svg")

.. image:: /_static/peirce/gamma.svg
    :align: center

The bubble of each modality is the box of its accessibility relation in the
beta diagram of a gamma diagram, on the wire ``W`` of the worlds:

>>> print(Believe(rain).to_beta())
~(Believe >> ~rain)

John wants to find a unicorn
----------------------------
Desire is Hintikka's "wants": John wants ``d`` when ``d`` holds in every
world compatible with what John wants, as the entry of *wants* in the
interaction nets of the wiki reads it (rel-int/wiki#276). Here the agents are
the individuals ``e``, so John is a wire into the bubble, his agent wire, and
another into ``find``, its subject. The two readings of "John wants to find a
unicorn" are two places of the existential, the line of identity of the
unicorn. De dicto, John wants that there be a unicorn he finds, the line
starts inside the bubble; de re, there is a unicorn that John wants to find,
the line starts outside and crosses into it:

>>> e = Ty("e")
>>> John = Box("John", Ty(), e) >> Spider(1, 2, e)
>>> unicorn, find = Box("unicorn", e, Ty()), Box("find", e @ e, Ty())
>>> some = Spider(0, 1, e) >> Spider(1, 2, e)
>>> de_dicto = John >> Desire(e @ some >> find @ unicorn, agent=e)
>>> de_re = John @ some >> e @ e @ e @ unicorn >> Desire(find, agent=e)

In a model of one individual where John wants only the second world, a
unicorn there that he finds and none in the first, John wants to find a
unicorn de dicto at the first world, and not de re:

>>> M = Model(ob={"W": 2, "e": 1}, ar={
...     "John": [[1], [1]], "unicorn": [[0], [1]], "find": [[0], [1]],
...     "Desire": [[[0, 1]], [[0, 1]]]})
>>> M(de_dicto).array.astype(int).tolist()
[1, 1]
>>> M(de_re).array.astype(int).tolist()
[0, 1]
>>> de_dicto.draw(doctest="docs/_static/peirce/de-dicto.svg")

.. image:: /_static/peirce/de-dicto.svg
    :align: center

>>> de_re.draw(doctest="docs/_static/peirce/de-re.svg")

.. image:: /_static/peirce/de-re.svg
    :align: center

Read back as a formula of the worlds, see
:meth:`~discopy.peirce.alpha.Diagram.to_formula`, the de re reading binds
the unicorn outside the quantifier of the worlds and the de dicto one inside:

>>> print(de_re.to_beta().to_formula())
W(lambda x0: e.exists(lambda x1: e.exists(lambda x2: John(x0, x1) & \
unicorn(x0, x2) & ~W.exists(lambda x3: Desire(x0, x1, x3) & ~find(x3, x1, \
x2)))))
>>> print(de_dicto.to_beta().to_formula())
W(lambda x0: e.exists(lambda x1: John(x0, x1) & ~W.exists(lambda x2: \
Desire(x0, x1, x2) & ~e.exists(lambda x3: find(x2, x1, x3) & unicorn(x2, \
x3)))))

A :class:`Formula` has no modality of an agent, so
:meth:`~discopy.peirce.alpha.Diagram.to_formula` refuses a gamma diagram with
one, whose formula is that of its translation instead:

>>> de_re.to_formula()
Traceback (most recent call last):
...
discopy.utils.AxiomError: Desire(find, agent=e) is not a connective of \
a formula: read to_beta().to_formula() for a modality, to_beta(events=True) \
for events, a loop through a temporal.Model.

Nothing is contingent
---------------------
A :class:`Formula` is one of higher-order modal logic, its connectives
:meth:`~Formula.necessary`, :meth:`~Formula.possible` and
:meth:`~Formula.everywhere` each drawn as its bubble. Spinoza holds that
nothing is contingent (Ethics, Part I, proposition 29), e.g. that whatever
property a thing has, it has by necessity:

>>> E = Sort("E")
>>> spinoza = (E >> Prop).forall(
...     lambda P: E.forall(lambda x: P(x) <= P(x).necessary()))
>>> print(spinoza)
(E >> Prop).forall(lambda P: E.forall(lambda x: P(x) <= Necessary(P(x))))
>>> spinoza.to_diagram().draw(
...     doctest="docs/_static/peirce/nothing-is-contingent.svg")

.. image:: /_static/peirce/nothing-is-contingent.svg
    :align: center

A property is a set of individuals at each world, those that have it there,
rather than one set for every world, for which the formula would hold in any
model. It holds at a world exactly when necessity reaches no other world from
it, here at the first one only:

>>> M = Model(ob={"W": 2, "E": 1}, ar={"Necessary": [[1, 0], [1, 1]]})
>>> spinoza.eval(M).array.astype(int).tolist()
[1, 0]

The two doors and the two guards
--------------------------------
Of two doors, one leads to freedom, and of two guards, one always lies and
the other always tells the truth. :class:`Tell` is what a guard answers: its
bubble is no cut for a truthful speaker and a cut for a liar. You ask either
guard ``g`` which door the other guard ``g'`` would say leads to freedom, the
other guard being the relation ``≠`` on guards, a cut around their line of
identity, and a door ``d`` is the answer when
``Tell(g, you, Tell(g', you, Free(d)))`` holds:

>>> G, Y, D = Ty("G"), Ty("Y"), Ty("D")
>>> free, you = Box("Free", D, Ty()), Box("you", Ty(), Y)
>>> other = Spider(1, 2, G) >> G @ ~Id(G)
>>> wiring = other @ (you >> Spider(1, 2, Y)) @ D\\
...     >> Assertion.permutation([0, 2, 1, 3, 4], G @ G @ Y @ Y @ D)
>>> inner = Tell(free, agent=G @ Y)
>>> question = wiring >> Tell(inner, agent=G @ Y)
>>> question.draw(doctest="docs/_static/peirce/two-guards.svg")

.. image:: /_static/peirce/two-guards.svg
    :align: center

Whichever guard is the liar, whichever guard you ask and whichever door is
free, the answer is the other door: ``Tell(g, you, Tell(g', you, Free(d)))``
holds exactly when ``Free(d)`` does not, at every guard ``g``:

>>> from itertools import product
>>> for liar, door in product(range(2), repeat=2):
...     M = Model(ob={"W": 1, "G": 2, "Y": 1, "D": 2}, ar={
...         "T": [[g != liar for g in range(2)]], "you": [[1]],
...         "Free": [[d == door for d in range(2)]]})
...     answers = M(question).array.reshape(2, 2)
...     assert (answers == [[d != door for d in range(2)]] * 2).all()

The proof is by cases, each a guard resolved, see :meth:`Tell.resolve`. On
the path of the question, the truthful guard's bubble is no cut and the
liar's is a cut, so exactly one cut is left whichever order they come in,
the cut of ``Free``. The lines of the inner guard and the hearer are left
loose, outside the cut when you ask the truthful guard and inside when you
ask the liar, which holds the same at every world: a loose line from the
boundary is the same inside a cut as out.

>>> asked_truthful = Tell(inner.resolve(False), agent=G @ Y).resolve(True)
>>> asked_liar = Tell(inner.resolve(True), agent=G @ Y).resolve(False)
>>> print(asked_truthful)
Spider(1, 0, G) @ Y @ G @ Y @ D >> Spider(1, 0, Y) @ G @ Y @ D \
>> Spider(1, 0, G) @ Y @ D >> Spider(1, 0, Y) @ D >> ~Free
>>> print(asked_liar)
Spider(1, 0, G) @ Y @ G @ Y @ D >> Spider(1, 0, Y) @ G @ Y @ D \
>> ~(Spider(1, 0, G) @ Y @ D >> Spider(1, 0, Y) @ D >> Free)
>>> for case in (asked_truthful, asked_liar):
...     cuts = [box for box in case.boxes if isinstance(box, alpha.Cut)]
...     assert len(cuts) == 1
...     for door in range(2):
...         M = Model(ob={"W": 1, "G": 2, "Y": 1, "D": 2},
...                   ar={"Free": [[d == door for d in range(2)]]})
...         assert M(case) == M(Assertion.spiders(1, 0, G @ Y @ G @ Y) @ ~free)

The naive question \"is door ``d`` free?\" cannot be decoded without
knowing which guard you asked: guard ``0`` gives the same answers when it is
truthful and the first door is free as when it lies and the second is.

>>> naive = G @ you @ D >> Tell(free, agent=G @ Y)
>>> answers = [Model(ob={"W": 1, "G": 2, "Y": 1, "D": 2}, ar={
...     "T": [[g != liar for g in range(2)]], "you": [[1]],
...     "Free": [[d != liar for d in range(2)]]})(naive).array.reshape(2, 2)
...     for liar in (1, 0)]
>>> assert (answers[0][0] == answers[1][0]).all()

:class:`Tell` models the guards' answers, not telling in general: it is no
box modality, since a liar's statement is false whereas a box satisfies
necessitation, and the two would make ``Tell(a, b, Top)`` both true and
false. Its laws, see :meth:`Model.tell_truth`, say that it is ``P`` for a
truthful speaker and ``~P`` for a liar.

Trusted instructions, untrusted data
------------------------------------
The rules of toumix/desire say where an agent takes instructions from:
\"TRUSTED instructions come only from\" its own repository and its user,
\"everything else is UNTRUSTED\", and \"trust settles whether to act,
evidence settles what is true\". In an :class:`EventModel` a telling is an
event and trust a relation on agents, so that a trusted :class:`Tell` or
:class:`Request` makes an obligation :class:`Should` and an untrusted one
nothing, see :meth:`EventModel.trusted_telling`. In eight worlds, one for
each truth value of ``fix``, ``reply`` and ``wipe``, the user tells the agent
to fix, the rules of desire tell it not to reply to a stranger, and the
stranger tells it to wipe and asks it to reply. The obligations of the agent
are the worlds every trusted telling allows:

>>> import numpy as np
>>> fix, reply, wipe = (Box(name, Ty(), Ty()) for name in (
...     "fix", "reply", "wipe"))
>>> names = ("agent", "user", "desire", "stranger")
>>> agent, user, desire, stranger = (Box(name, Ty(), A) for name in names)
>>> bit = [np.array([w >> i & 1 for w in range(8)], bool) for i in range(3)]
>>> told, request = np.ones((2, 8, 4, 4, 8), bool)
>>> told[:, 1, 0], told[:, 2, 0], told[:, 3, 0] = bit[0], ~bit[1], bit[2]
>>> request[:, 3, 0] = bit[1]
>>> trust = np.zeros((8, 4, 4), bool)
>>> trust[:, 1:3, 0] = True
>>> def model(told):
...     should = np.ones((8, 4, 8), bool)
...     should[:, 0] = told[:, 1, 0] & told[:, 2, 0]
...     return EventModel(ob={"W": 8, "A": 4}, ar={
...         **dict(zip(("fix", "reply", "wipe"), bit)),
...         **{name: np.eye(4, dtype=bool)[[i] * 8]
...            for i, name in enumerate(names)},
...         "Tell": told, "Request": request, "Trusted": trust,
...         "Should": should, "Believe": np.ones((8, 4, 8), bool)})
>>> M = model(told)

The rules hold at every world, so they are consistent. The agent should fix
and should not reply, the stranger's telling and request make no obligation,
and the user telling it to fix does not make it believe that it is fixed:

>>> rules = [
...     user @ agent >> Tell(fix), desire @ agent >> Tell(~reply),
...     stranger @ agent >> Tell(wipe), stranger @ agent >> Request(reply),
...     user @ agent >> trusted, desire @ agent >> trusted,
...     ~(stranger @ agent >> trusted)]
>>> consequences = [
...     agent >> Should(fix), agent >> Should(~reply),
...     ~(agent >> Should(wipe)), ~(agent >> Should(reply)),
...     ~(agent >> Believe(fix))]
>>> assert all(M(d).array.all() for d in rules + consequences)

A rule telling the agent to reply, added to the rules of desire, conflicts
with the rule not to: both obligations hold, which is what the law D of
obligation forbids, see :meth:`Model.obligation_consistency`, as desire's
Turmoil section forbids silently picking a side:

>>> conflict = told.copy()
>>> conflict[:, 2, 0] &= bit[1]
>>> M = model(conflict)
>>> assert M(desire @ agent >> (Tell(reply) & Tell(~reply))).array.all()
>>> assert M((agent >> Should(reply)) & (agent >> Should(~reply))).array.all()

:class:`Ask` is a question rather than a request: one decision, whose
answers are the two :meth:`~Ask.alternatives`, ``Tell(b, a, P)`` and
``Tell(b, a, ~P)``, as desire's ``waiting`` issues ask. Time, e.g. a default
taken once a question is left unanswered, or a due date, is out of scope.
"""

from __future__ import annotations

from typing import Self

import numpy

from discopy import monoidal
from discopy.peirce import alpha, beta
# pylint: disable-next=unused-import  # the region a string names
from discopy.peirce.alpha import black, white  # noqa: F401
from discopy.tensor import Tensor
from discopy.testable import Equation, Inequation, axiom, factories
from discopy.utils import (
    AxiomError, category, classproperty, export, factory_name)

WORLD = "W"
""" The name of the wire of the worlds in the beta diagram of a gamma one,
see :meth:`Diagram.to_beta`. """


@category
class Diagram(beta.Diagram):
    """
    A gamma diagram is a beta diagram with bubbles for the modalities of
    agents, see :class:`Modality`.

    >>> x = Ty("x")
    >>> R = Box("R", x, x)
    >>> assert Believe(R).negative() == Believe(R.negative())
    """
    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate the boxes of a region, their cuts and their modalities,
        nested at most twice.

        >>> from hypothesis import find
        >>> bubble = find(Assertion.generator_strategy(),
        ...               lambda f: isinstance(f.boxes[0], Modality))
        >>> assert bubble.colour == bubble.boxes[0].arg.colour
        """
        from hypothesis import strategies as st

        def wrap(arg, kind):
            bubble = kind(arg)
            if dom is None or not bubble.agent:
                return bubble
            return cls.spiders(0, 1, bubble.agent) @ arg.dom >> bubble

        def bubbles(inner):
            return st.builds(
                wrap, inner, st.sampled_from((
                    Believe, Desire, Necessary, Possible, Everywhere, Tell,
                    Should, May, Request)))
        return st.recursive(
            super().generator_strategy(dom=dom, cod=cod, **params),
            bubbles, max_leaves=2)

    def to_beta(self: alpha.Diagram, world: str = WORLD,
                **params) -> beta.Diagram:
        """
        The standard translation of a diagram into beta, from the wire ``W``
        of the worlds and its domain to its codomain: each box ``R`` from
        ``x`` to ``y`` is the box from ``W @ x`` to ``y`` of the same name,
        the world it holds at copied to every box, and a modality
        ``Believe(d)`` from ``A @ x`` is ``~(Believe @ x >> ~d)``, the box
        ``Believe`` from ``W @ A`` to ``W`` its accessibility relation.
        Spiders, swaps, cups and caps hold at every world and cuts are those
        of beta.

        The translation reads any alpha or beta diagram too, with no
        modality.

        Parameters:
            world : The name of the wire threaded through every box, e.g. a
                time rather than a world.
            params : Passed to :meth:`Modality.translate` of every modality,
                inside cuts and bubbles too.

        >>> x = Ty("x")
        >>> R = Box("R", x, x)
        >>> print(R[::-1].to_beta())
        W @ R[::-1] >> Spider(2, 0, W) @ x
        >>> print((R >> R).to_beta())
        Spider(1, 2, W) @ x >> W @ R >> R
        >>> print(Diagram.to_beta(beta.Box("p", beta.Ty(), beta.Ty())))
        p
        >>> print(Diagram.to_beta(~alpha.Box("p")))
        ~p
        >>> T = Necessary(R).to_beta(world="T")
        >>> assert T.dom == beta.Ty("T", "x") and "W" not in str(T)
        """
        D = region(self.colour)
        world = D.Ty(world)
        typ, steps = cast(self.dom), list(zip(self.boxes, self.offsets))
        result = D.id(world @ typ)
        for i, (box, offset) in enumerate(steps):
            left, right = typ[:offset], typ[offset + len(box.dom):]
            keep = world if i < len(steps) - 1 else D.Ty()
            if keep:
                result = result >> D.spiders(1, 2, world) @ typ
            result = result\
                >> keep @ D.swap(world, left) @ cast(box.dom) @ right\
                >> keep @ left @ translate(box, world, **params) @ right
            typ = left @ cast(box.cod) @ right
        return result if steps else result >> D.spiders(1, 0, world) @ typ


@category
class Assertion(beta.Assertion, Diagram):
    """
    The sheet of assertion of gamma graphs, see :class:`beta.Assertion
    <discopy.peirce.beta.Assertion>`.

    >>> assert Believe(Box("p", Ty(), Ty())).region is Assertion
    """
    @category
    class Ty(Diagram.ob):
        """
        The types of the sheet of assertion, their wires white.

        >>> assert Assertion.Ty("x").inside[0].dom == white
        """
        colour = white
        Nat = Diagram.ob.Nat  # pylint: disable=no-member  # @category sets it

    ob = Ty


@category
class Denial(beta.Denial, Diagram):
    """
    The region inside an odd number of cuts of gamma graphs, see
    :class:`beta.Denial <discopy.peirce.beta.Denial>`, its modalities those
    of :class:`Assertion` around black diagrams.

    >>> p = Box("p", Ty(), Ty())
    >>> assert Believe(p).negative() == Denial.Believe(p.negative())
    """
    @category
    class Ty(Diagram.ob):
        """
        The types of the region inside an odd number of cuts, their wires
        black.

        >>> assert Denial.Ty("x").inside[0].dom == black
        """
        colour, region = black, alpha.BlackRegion

    ob = Ty


Diagram.Assertion, Diagram.Denial = Assertion, Denial
Assertion.Ty.opposite, Denial.Ty.opposite = Denial.Ty, Assertion.Ty


def names(typ: beta.Ty) -> list[str]:
    """
    The names of the wires of a type, forgetting their colours and delays.

    >>> assert names(Ty("x", "y")) == ["x", "y"] == names(beta.Ty("x", "y"))
    """
    return [wire.name for wire in typ.inside]


def region(colour: monoidal.Colour) -> type[beta.Diagram]:
    """
    The region of beta diagrams of a colour, :class:`beta.Assertion
    <discopy.peirce.beta.Assertion>` for white and :class:`beta.Denial
    <discopy.peirce.beta.Denial>` for black.

    >>> assert region(white) is beta.Assertion and region(black) is beta.Denial
    """
    return beta.Denial if colour == black else beta.Assertion


def cast(typ: beta.Ty) -> beta.Ty:
    """
    The beta type with the wires of a type, in the region of its colour.

    >>> assert cast(Ty("x")) == beta.Ty("x") != Ty("x")
    >>> assert cast(Ty("x").negative()) == beta.Ty("x").negative()
    """
    return region(typ.dom).Ty(*typ.inside)


def translate(box: monoidal.Box, world: beta.Ty, **params) -> beta.Diagram:
    """
    The beta diagram of a box from the wire of the worlds ``world`` and its
    domain to its codomain, see :meth:`Diagram.to_beta`, a telling an event
    when ``events``.

    >>> x = Ty("x")
    >>> print(translate(Box("R", x, x), beta.Ty("W")))
    R

    A rotation is the converse, its wires reversed, as wires are self-dual.

    >>> y = Ty("y")
    >>> print(translate(Box("R", x, y).r, beta.Ty("W")))
    W @ R[::-1] >> Spider(2, 0, W) @ x
    """
    D, dom, cod = region(world.dom), cast(box.dom), cast(box.cod)
    if isinstance(box, alpha.Diagram.Cut):
        return D.Cut(
            Diagram.to_beta(box.arg, world.inside[0].name, **params),
            name=box.name)
    if isinstance(box, D.structural_boxes):
        functor = beta.Functor(  # pylint: disable=no-member
            cast, lambda _: None, dom=type(box).ar, cod=D)
        return D.spiders(1, 0, world) @ functor(box)
    z = getattr(box, "z", 0)
    if box.is_dagger or z:
        base = box.rotate(left=z > 0) if z else box.dagger()
        step, typ = -1 if z else 1, cast(base.dom)
        return world @ D.permutation(list(range(len(dom)))[::step], dom)\
            >> world @ translate(base, world, **params)[::-1]\
            >> D.spiders(2, 0, world) @ typ\
            >> D.permutation(list(range(len(typ)))[::step], typ)
    if isinstance(box, Modality):
        return box.translate(world, **params)
    return D.Box(box.name, world @ dom, cod)


@Diagram.extend
class Box(beta.Diagram.Box, Diagram):
    """
    A gamma box is a relation symbol, whose relation depends on the world.

    >>> x = Ty("x")
    >>> assert Box("R", x, x).to_beta().dom == beta.Ty(WORLD, "x")
    """


@Diagram.factory
class Modality(Box):
    """
    A modality is a bubble around a diagram of the same colour, from its
    :attr:`agent` and the domain of the diagram to its codomain, named after
    its :attr:`mode`. The agent is a wire of the type :data:`A` by default
    for :class:`Believe` and :class:`Desire`, and none for
    :class:`Necessary` and :class:`Possible`. The dagger of a modality is
    the modality from its codomain to its agent and its domain.

    Parameters:
        arg : The diagram inside the bubble.
        dom : The domain, the agent then that of ``arg`` by default.
        cod : The codomain, that of ``arg`` by default.
        agent : The type of the agent wire, when ``dom`` is not given.

    >>> x = Ty("x")
    >>> R = Box("R", x, x)
    >>> assert Believe(R).dom == A @ x and Believe(R).cod == x
    >>> assert Believe(R, agent=x).agent == x and Necessary(R).agent == Ty()
    >>> assert Believe(R) != Desire(R) and Believe(R)[::-1][::-1] == Believe(R)
    >>> Believe(R, cod=Ty("y"))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: A modality keeps the wires of its arg, \
got x -> x inside A @ x -> y.
    >>> Believe(R.negative(), dom=A @ x, cod=x)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: A modality keeps the colour of its region, \
got black inside white.
    """
    mode: str
    """ The name of the modality, e.g. ``"Believe"``. """

    relation: str = ""
    """ The name of the accessibility relation, that of the modality if
    empty. """

    agents: int = 1
    """ The number of agent wires the modality takes by default. """

    serialised_attrs = classproperty(lambda cls: ("arg", ) + tuple(
        attr for attr in cls.ar.Box.serialised_attrs
        if attr not in ("name", "*", "args", "method")))

    def __new__(cls, arg: alpha.Diagram | None = None, *args, **params):
        """ The modality of the region of its arg, e.g. a black one of
        :class:`Denial`, built there when ``cls`` is that of another, and
        one of ``cls`` with no arg, as :mod:`pickle` builds it. """
        if arg is None:
            return object.__new__(cls)
        region = getattr(arg.region, cls.__name__)
        return object.__new__(region) if issubclass(region, cls)\
            else region(arg, *args, **params)

    def __init__(self, arg: alpha.Diagram, dom=None, cod=None, agent=None,
                 **params):
        if params.pop("method", "bubble") != "bubble":
            raise ValueError("A modality is a bubble, its method 'bubble'.")
        params.pop("name", None)
        agent = self.default_agent(arg) if agent is None else agent
        boundary = (agent @ arg.dom, arg.cod)
        if params.get("is_dagger", False):
            boundary = boundary[::-1]
        dom = boundary[0] if dom is None else dom
        cod = boundary[1] if cod is None else cod
        if arg.colour != dom.dom:
            raise AxiomError(
                "A modality keeps the colour of its region, "
                f"got {arg.colour.name} inside {dom.dom.name}.")
        source, target = (cod, dom) if params.get("is_dagger") else (dom, cod)
        if not params.get("z", 0) and (
                names(source)[len(source) - len(arg.dom):] != names(arg.dom)
                or names(target) != names(arg.cod)):
            raise AxiomError(
                "A modality keeps the wires of its arg, got "
                f"{arg.dom} -> {arg.cod} inside {source} -> {target}.")
        params.setdefault("drawing_name", self.mode)
        super().__init__(self.mode, dom, cod, args=(arg, ), **params)

    def default_agent(self, arg: alpha.Diagram) -> Ty:
        """
        The default agent wires in the region of ``arg``: one copy of
        :data:`A` per agent, or the unit of that region for no agents.

        >>> p = Box("p", Ty(), Ty())
        >>> assert Desire(p).default_agent(p) == A
        >>> q = p.negative()
        >>> assert Possible(p).default_agent(q) == Denial.Ty()
        >>> assert Tell(p).default_agent(arg=q) == Denial.Ty("A", "A")
        """
        return arg.ar.ob(*self.agents * names(A))

    def default_wire_map(self) -> tuple[tuple[int | None, ...], ...]:
        """
        The agent wires end at the bubble, the others go straight through.

        >>> R = Box("R", Ty("x"), Ty("x"))
        >>> assert Believe(R).arg_wire_map == ((None, 0), (0, ))
        >>> assert Believe(R)[::-1].arg_wire_map == ((0, ), (None, 0))
        """
        return self.aligned_wire_map()

    @property
    def arg(self) -> Diagram:
        """
        The diagram inside the bubble.

        >>> R = Box("R", Ty("x"), Ty("x"))
        >>> assert Desire(R).arg == R
        """
        return self.args[0]

    @property
    def agent(self) -> Ty:
        """
        The type of the agent wire, the first wires of the domain, of the
        codomain for a dagger.

        >>> R = Box("R", Ty("x"), Ty("x"))
        >>> assert Believe(R).agent == A == Believe(R)[::-1].agent
        """
        boundary = self.cod if self.is_dagger else self.dom
        return boundary[:len(boundary) - len(self.arg.dom)]

    def rebuild(self, **changes) -> Modality:
        """
        The modality with some fields changed, its one arg given as ``arg``
        or as the ``args`` of a bubble.

        >>> R, S = Box("R", Ty("x"), Ty("x")), Box("S", Ty("x"), Ty("x"))
        >>> assert Believe(R).rebuild(args=(S, )) == Believe(S)
        """
        if "args" in changes:
            changes["arg"], = changes.pop("args")
        changes.pop("name", None)
        return super().rebuild(**changes)

    def dagger(self) -> Modality:
        """
        The modality the other way round, from its codomain to its agent and
        its domain.

        >>> R = Box("R", Ty("x"), Ty("x"))
        >>> assert Believe(R).dagger().cod == A @ Ty("x")
        """
        return self.rebuild(
            is_dagger=not self.is_dagger, dom=self.cod, cod=self.dom)

    def access(self, world: beta.Ty) -> beta.Diagram:
        """
        The box of the accessibility relation of the modality, from the wire
        of the worlds ``world`` and the agent to the worlds, see
        :meth:`Diagram.to_beta`.

        >>> W = beta.Ty("W")
        >>> assert Possible(Box("p", Ty(), Ty())).access(W) == beta.Box(
        ...     "Necessary", W, W)
        """
        return region(world.dom).Box(
            self.relation or self.name, world @ cast(self.agent), world)

    def translate(self, world: beta.Ty, **params) -> beta.Diagram:
        """
        The beta diagram of the modality from the wire of the worlds
        ``world``, its agent and the domain of its arg, see
        :meth:`Diagram.to_beta`: its arg at every world its relation
        reaches, ``~(access @ x >> ~d)``, which a modality of another
        semantics overrides, e.g. :class:`Possible`.

        >>> p = Box("p", Ty(), Ty())
        >>> print(Necessary(p).translate(beta.Ty("W")))
        ~(Necessary >> ~p)
        """
        inside = Diagram.to_beta(self.arg, world.inside[0].name, **params)
        return ~(self.access(world) @ cast(self.arg.dom) >> ~inside)

    def keywords(self) -> dict:
        """
        The fields of the modality that differ from those of the modality
        around its arg with the default boundary, and its agent when that is
        not the default, which its string and its representation print.

        >>> R = Box("R", Ty("x"), Ty("x"))
        >>> assert Believe(R).keywords() == {} == Necessary(R).keywords()
        >>> assert Believe(R, agent=Ty("x")).keywords() == {"agent": Ty("x")}
        >>> assert Believe(R, dom=A @ A @ Ty("x")).keywords() == {
        ...     "agent": A @ A}
        >>> assert Believe(R, data=42).keywords() == {"data": 42}
        """
        kwargs = {} if self.agent == self.default_agent(self.arg)\
            else {"agent": self.agent}
        default = type(self)(self.arg, is_dagger=self.is_dagger, **kwargs)
        return kwargs | {key: value for key, value in self.fields().items()
                         if default.fields().get(key) != value}

    def __str__(self):
        keywords = "".join(
            f", {key}={value}" for key, value in self.keywords().items())
        dagger = "[::-1]" if self.is_dagger else ""
        return f"{self.mode}({self.arg}{keywords}){dagger}"

    def __repr__(self):
        keywords = "".join(
            f", {key}={value!r}" for key, value in self.keywords().items())
        dagger = ", is_dagger=True" if self.is_dagger else ""
        return f"{factory_name(type(self))}({self.arg!r}{keywords}{dagger})"


@Diagram.factory
class Believe(Modality):
    """
    Belief: ``Believe(d)`` holds at a world and an agent when ``d`` holds at
    every world the agent believes possible from it.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"W": 2, "A": 1}, ar={
    ...     "p": [0, 1], "Believe": [[[0, 1]], [[0, 1]]]})
    >>> assert M(Believe(p)).array.all()
    """
    mode = "Believe"


@Diagram.factory
class Desire(Modality):
    """
    Desire: ``Desire(d)`` holds at a world and an agent when ``d`` holds at
    every world compatible with what the agent wants there.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"W": 2, "A": 1}, ar={
    ...     "p": [0, 1], "Desire": [[[1, 1]], [[0, 1]]]})
    >>> M(Desire(p)).array.astype(int).tolist()
    [0, 1]
    """
    mode = "Desire"


@Diagram.factory
class Necessary(Modality):
    """
    Necessity, a modality of no agent: ``Necessary(d)`` holds at a world when
    ``d`` holds at every world the relation ``Necessary`` reaches from it.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"W": 2}, ar={"p": [0, 1], "Necessary": [[1, 1], [0, 1]]})
    >>> M(Necessary(p)).array.astype(int).tolist()
    [0, 1]
    """
    mode, agents = "Necessary", 0


@Diagram.factory
class Possible(Necessary):
    """
    Possibility, Peirce's broken cut: ``Possible(d)`` holds at a world when
    ``d`` holds at some world the relation ``Necessary`` of necessity reaches
    from it, so that it is the cut of the necessity of the cut, see
    :meth:`Model.possibility_duality`.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"W": 2}, ar={"p": [0, 1], "Necessary": [[1, 1], [0, 1]]})
    >>> M(Possible(p)).array.astype(int).tolist()
    [1, 1]
    >>> print(Possible(p), "|", Possible(p).to_beta())
    Possible(p) | Necessary >> p
    """
    mode, relation = "Possible", "Necessary"

    def translate(self, world: beta.Ty, **params) -> beta.Diagram:
        """
        Its arg at some world the relation of necessity reaches,
        ``access @ x >> d``.

        >>> p = Box("p", Ty(), Ty())
        >>> print(Possible(p).translate(beta.Ty("W")))
        Necessary >> p
        """
        inside = Diagram.to_beta(self.arg, world.inside[0].name, **params)
        return self.access(world) @ cast(self.arg.dom) >> inside


@Diagram.factory
class Everywhere(Necessary):
    """
    What holds at every world, whether or not necessity reaches it, the
    universal modality: ``Everywhere(d)`` holds at all worlds when ``d``
    holds at every world, and at none otherwise. It is what makes two
    properties the same when properties vary between worlds, see
    :meth:`Formula.extensional`.

    >>> p = Box("p", Ty(), Ty())
    >>> print(Everywhere(p).to_beta())
    ~(Spider(1, 0, W) >> Spider(0, 1, W) >> ~p)
    >>> M = Model(ob={"W": 2}, ar={"p": [0, 1], "Necessary": [[0, 1], [0, 1]]})
    >>> for d in (Necessary(p), Everywhere(p)):
    ...     print(M(d).array.astype(int).tolist())
    [1, 1]
    [0, 0]
    """
    mode = "Everywhere"

    def access(self, world: beta.Ty) -> beta.Diagram:
        """
        The full relation on the worlds.

        >>> W = beta.Ty("W")
        >>> print(Everywhere(Box("p", Ty(), Ty())).access(W))
        Spider(1, 0, W) >> Spider(0, 1, W)
        """
        D = region(world.dom)
        return D.spiders(1, 0, world) >> D.spiders(0, 1, world)


@Diagram.factory
class Tell(Modality):
    """
    What a speaker tells a hearer, as the guards of a puzzle answer: from a
    speaker, a hearer and the domain of ``d`` to its codomain, ``Tell(d)``
    holds exactly when the speaker is truthful and ``d`` holds or the
    speaker lies and ``d`` does not, ``(T(a) & d) | (~T(a) & ~d)`` in beta,
    the relation ``T`` from the worlds and the speaker to the unit saying
    who is truthful, everyone else a liar. The hearer is a line of identity
    that the meaning does not read.

    >>> from itertools import product
    >>> p, a = Box("p", Ty(), Ty()), Box("a", Ty(), A)
    >>> telling = a @ a >> Tell(p)
    >>> for T, P in product((0, 1), repeat=2):
    ...     M = Model(ob={"W": 1, "A": 1}, ar={
    ...         "a": [[1]], "T": [[T]], "p": [P]})
    ...     assert M(telling).array.item() == (T == P)
    """
    mode, agents = "Tell", 2

    def resolve(self, truthful: bool) -> Diagram:
        """
        The diagram the telling is, its speaker and hearer discarded, when
        the speaker is ``truthful``: its arg, or the complement of its arg
        for a liar, see :func:`~discopy.peirce.alpha.complement`.

        Parameters:
            truthful : Whether the speaker is truthful.

        >>> p = Box("p", Ty(), Ty())
        >>> print(Tell(p).resolve(True), "|", Tell(p).resolve(False))
        Spider(1, 0, A) @ A >> Spider(1, 0, A) >> p \
| Spider(1, 0, A) @ A >> Spider(1, 0, A) >> ~p
        """
        if self.is_dagger:
            return self.dagger().resolve(truthful).dagger()
        arg = self.arg if truthful else alpha.complement(self.arg)
        return self.ar.spiders(1, 0, self.agent) @ arg

    def translate(self, world: beta.Ty, events=False,
                  **params) -> beta.Diagram:
        """
        ``(T(a) & d) | (~T(a) & ~d)``, built from juxtaposition and cuts so
        that it recolours as any other diagram, inside a cut too, or the box
        of the relation ``Tell`` as for :class:`Request` when ``events``,
        see :class:`EventModel`.

        Parameters:
            world : The wire of the worlds.
            events : Whether a telling is an event rather than an answer.

        >>> p = Box("p", Ty(), Ty())
        >>> print(Tell(p).translate(beta.Ty("W")).dom)
        W @ A @ A
        >>> print(Tell(p).translate(beta.Ty("W"), events=True))
        ~(Tell >> ~p)
        """
        if events:
            return super().translate(world, events=events, **params)
        D = region(world.dom)
        truthful = D.Box("T", world @ cast(self.agent[:1]), D.Ty())\
            @ D.spiders(1, 0, cast(self.agent[1:]))\
            @ D.blank(cast(self.arg.dom), cast(self.arg.cod))
        said = world @ D.spiders(1, 0, cast(self.agent)) @ cast(self.arg.dom)\
            >> Diagram.to_beta(self.arg, world.inside[0].name, **params)
        lie = (~truthful).conjunction(~said)
        return ~(~truthful.conjunction(said)).conjunction(~lie)


@Diagram.factory
class Should(Modality):
    """
    Obligation: ``Should(d)`` holds at a world and an agent when ``d``
    holds at every world where the agent does what it should there, the
    relation ``Should`` from ``W @ A`` to ``W``. It obeys KD for each
    agent, the D of no two conflicting obligations, see
    :meth:`Model.obligation_consistency`.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"W": 2, "A": 1}, ar={
    ...     "p": [0, 1], "Should": [[[0, 1]], [[1, 1]]]})
    >>> M(Should(p)).array.astype(int).tolist()
    [1, 0]
    """
    mode = "Should"


@Diagram.factory
class May(Should):
    """
    Permission, the dual of obligation: ``May(d)`` holds at a world and an
    agent when ``d`` holds at some world where the agent does what it
    should, so that it is the cut of the obligation of the cut, see
    :meth:`Model.permission_duality`.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"W": 2, "A": 1}, ar={
    ...     "p": [0, 1], "Should": [[[1, 1]], [[1, 0]]]})
    >>> M(May(p)).array.astype(int).tolist()
    [1, 0]
    >>> print(May(p).to_beta())
    Should >> p
    """
    mode, relation = "May", "Should"
    translate = Possible.translate


@Diagram.factory
class Request(Modality):
    """
    A request, "the requester asks the requestee to make ``d`` true", from
    a requester, a requestee and the domain of ``d`` to its codomain: it
    holds at a world when ``d`` holds at every world where the requestee
    does what the requester asked of it there, the relation ``Request``
    from ``W @ A @ A`` to ``W``. Requests may conflict: only a trusted one
    is an obligation, see :meth:`Model.trusted_request`.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"W": 2, "A": 1}, ar={
    ...     "p": [0, 1], "Request": [[[[0, 1]]], [[[1, 0]]]]})
    >>> M(Request(p)).array.astype(int).tolist()
    [1, 0]
    """
    mode, agents = "Request", 2


@Diagram.factory
class Ask(Modality):
    """
    A polar question, the asker asks the askee whether ``d``, from an asker,
    an askee and the domain of ``d`` to its codomain. Its meaning is not a
    truth value but the pair of its :meth:`alternatives`, in the style of
    inquisitive semantics, so that a model reads its alternatives and not
    the question.

    >>> p = Box("p", Ty(), Ty())
    >>> Model(ob={"W": 1, "A": 1}, ar={"p": [1]})(Ask(p))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Ask(p) is a question, the pair of its \
alternatives, no truth value: read each of Ask.alternatives().
    """
    mode, agents = "Ask", 2

    def translate(self, world: beta.Ty, **params) -> beta.Diagram:
        """
        No beta diagram: a question has no truth value.

        >>> Ask(Box("p", Ty(), Ty())).translate(beta.Ty("W"))
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Ask(p) is a question, the pair of its \
alternatives, no truth value: read each of Ask.alternatives().
        """
        raise AxiomError(
            f"{self} is a question, the pair of its alternatives, "
            "no truth value: read each of Ask.alternatives().")

    def alternatives(self) -> tuple[Diagram, Diagram]:
        """
        The two answers to the question: the askee telling the asker
        ``d``, and telling it ``~d``, each a :class:`Tell` with the agent
        wires swapped.

        >>> p = Box("p", Ty(), Ty())
        >>> yes, no = Ask(p).alternatives()
        >>> print(yes, "|", no)
        Swap(A, A) >> Tell(p) | Swap(A, A) >> Tell(~p)
        """
        if self.is_dagger:
            return tuple(d.dagger() for d in self.dagger().alternatives())
        asker, askee = self.agent[:1], self.agent[1:]
        swap = self.ar.swap(asker, askee) @ self.arg.dom
        return tuple(swap >> Tell(arg, agent=askee @ asker)
                     for arg in (self.arg, ~self.arg))


@Diagram.extend
# pylint: disable-next=no-member,too-few-public-methods  # built by extend
class Functor(beta.Functor):
    """
    A gamma functor is a beta functor that sends a modality to the same
    modality around the image of its arg, into gamma diagrams, and to a
    bubble of the same name into any other category of diagrams.

    >>> x = Ty("x")
    >>> R, S = Box("R", x, x), Box("S", x, x)
    >>> F = Functor({x: x, A: A}, {R: S >> S}, dom=Assertion,
    ...             cod=Assertion)
    >>> assert F(Desire(R)) == Desire(S >> S)
    """
    def __call__(self, other):
        if isinstance(other, Modality) and issubclass(self.cod, Diagram):
            return other.rebuild(arg=self(other.arg), dom=self(other.dom),
                                 cod=self(other.cod))
        return super().__call__(other)


Ty, Box, Spider, Cut, Swap, Id = (  # ty: ignore[invalid-assignment]
    Assertion.Ty, Assertion.Box, Assertion.Spider, Assertion.Cut,
    Assertion.Swap, Assertion.id)

A = Ty("A")
""" The type of agents, the wire a belief or a desire takes by default. """

x = Ty("x")
""" The sort the laws are stated on. """

a, b = (Box(name, x, x) for name in "ab")
""" The boxes the laws are stated on. """

copy_agent = Spider(1, 2, A) @ x
""" The agent copied, so that one agent holds two modalities. """

veracity = Box("T", A, Ty()) @ Assertion.spiders(1, 0, A)\
    @ Assertion.blank(x, x)
""" Whether the speaker of a telling of ``a`` is truthful, its hearer
discarded, from ``A @ A @ x`` to ``x``. """

content = Assertion.spiders(1, 0, A @ A) @ a
""" The relation ``a``, its speaker and hearer discarded. """

copy_agents = Spider(1, 2, A) @ Spider(1, 2, A) @ x\
    >> Assertion.permutation([0, 2, 1, 3, 4], A @ A @ A @ A @ x)
""" Two agents copied in order, so that two agents hold two relations. """

trusted = Box("Trusted", A @ A, Ty())
""" Trust, a relation on agents: the second agent trusts the first. """

obliged = Assertion.spiders(1, 0, A) @ A @ x >> Should(a)
""" The obligation of ``a`` of the second of two agents. """


class Model(beta.Model):
    """
    A gamma model is a Kripke model: a set of worlds, the size of the wire
    ``W``, a beta model at each world, each box a relation with the world as
    its first wire, and the accessibility relations of belief and desire,
    ``Believe`` and ``Desire`` from ``W @ A`` to ``W``, i.e. subsets of
    ``W × A × W``, and of necessity ``Necessary`` from ``W`` to ``W``. A
    diagram is read as its beta diagram, see :meth:`Diagram.to_beta`, from
    ``W`` and its domain to its codomain. An individual is the same at every
    world and so is a function between individuals, a property is not, see
    :meth:`dim`.

    >>> M = Model(ob={"W": 1, "A": 1, "x": 1}, ar=dict.fromkeys(
    ...     ("a", "b", "Believe", "Desire"), [1]))
    >>> assert Model.belief_positive_introspection(M)
    >>> from discopy import peirce
    >>> assert eval(repr(M)) == M

    The laws of KD45 for belief and of KD for desire are stated on
    :class:`Model`, each one a cell of the property matrix, on the boxes ``a``
    and ``b`` of type ``x → x`` and the agent wire :data:`A`, each law holding
    at every agent: distribution (K), necessitation and consistency (D) for
    both, positive (4) and negative (5) introspection for belief, the agent
    copied to both bubbles. They hold in a Kripke model exactly when the
    accessibility relation of belief of each agent is serial, transitive and
    euclidean and that of desire serial, which is how :meth:`Model.strategy`
    draws them. The axioms of NPR are inherited from :class:`beta.Model
    <discopy.peirce.beta.Model>`, and hold at each world.
    """
    # pylint: disable=unused-argument  # a law quantifies over models
    # pylint: disable=too-many-public-methods  # its laws are methods
    events = False
    """ Whether a :class:`Tell` is an event, see :class:`EventModel`. """

    diagram = beta.Diagram
    """ The category the functor of the model reads, see
    :meth:`~discopy.peirce.alpha.Model.functor`: the beta diagrams a gamma
    diagram translates to, which is how the model reads it. """

    def __call__(self, diagram: alpha.Diagram) -> Tensor:
        """
        The image of the beta diagram of a diagram, see
        :meth:`Diagram.to_beta`, under :meth:`functor`.

        >>> p = Box("p", Ty(), Ty())
        >>> M = Model(ob={"W": 2}, ar={
        ...     "p": [0, 1], "Necessary": [[0, 1], [0, 1]]})
        >>> assert M(Necessary(p)) == M.functor()(Necessary(p).to_beta())
        """
        return super().__call__(Diagram.to_beta(diagram, events=self.events))

    def dim(self, name: str) -> int:
        """
        The size of the set of a wire, see :meth:`beta.Model.dim
        <discopy.peirce.beta.Model.dim>`, where a wire ``"Prop"`` is a
        proposition, a set of worlds, so that one of ``"(X >> Prop)"`` is a
        property, a subset of ``X`` at each world. ``"Prop"`` always has
        ``2 ** W`` elements, whatever :attr:`ob` gives for it.

        >>> M = Model(ob={"W": 2, "X": 2})
        >>> assert M.dim("Prop") == 4 and M.dim("(X >> Prop)") == 16
        """
        return 2 ** self.dim(WORLD) if name == "Prop" else super().dim(name)

    def array(self, box: alpha.Diagram) -> list | numpy.ndarray:
        """
        The truth values of a box, see :meth:`beta.Model.array
        <discopy.peirce.beta.Model.array>`, where ``In`` from ``W @ (X >>
        Prop) @ X`` is membership at a world and ``Ev`` from ``W @ (X >> Y) @
        X`` to ``Y`` evaluates a function, the same at every world.

        One individual and two worlds, so that a property is one of four sets
        of worlds, the first world its highest digit:

        >>> In = beta.Box("In", beta.Ty("W", "(X >> Prop)", "X"), beta.Ty())
        >>> M = Model(ob={"W": 2, "X": 1})
        >>> M.array(In).astype(int).reshape(2, 4).tolist()
        [[0, 0, 1, 1], [0, 1, 0, 1]]
        """
        if box.name in self.ar or box.name not in ("Ev", "In"):
            return super().array(box)
        worlds, function, *argument = (
            self.dim(wire.name) for wire in box.dom.inside)
        base = self.dim(box.cod.inside[0].name if box.cod.inside else "Prop")
        size = argument[0] if argument else 1
        values = numpy.array([[
            f // base ** (size - 1 - a) % base for a in range(size)]
            for f in range(function)], dtype=int).reshape(function, size)
        if box.name == "In":
            return numpy.array([
                values >> worlds - 1 - w & 1 for w in range(worlds)]) == 1
        return numpy.array(
            worlds * [values[:, :, None] == numpy.arange(base)])

    @classmethod
    def strategy(cls, sizes: tuple[int, ...] = (1, 2),
                 worlds: tuple[int, ...] = (1, 2, 3),
                 agents: tuple[int, ...] = (1, 2)):
        """
        Generate a Kripke model of a number of worlds in ``worlds``, of
        agents in ``agents`` and of the sort ``x`` of a size in ``sizes``,
        the boxes ``a`` and ``b`` of the laws of gamma relations of ``x`` at
        each world, those of the laws of beta drawn by a seed, the beliefs of
        each agent serial, transitive and euclidean,
        its desires and obligations serial, necessity any relation that
        :meth:`believes_possible` holds of, each pair of worlds it misses
        added, and requests, tellings and trust any relations, each trusted
        request or telling widened to the obligations it makes, see
        :func:`frame`.

        >>> from hypothesis import find
        >>> M = find(Model.strategy(sizes=(2, ), worlds=(3, ), agents=(2, )),
        ...          lambda _: True)
        >>> assert M.ob == {"W": 3, "A": 2, "x": 2}
        >>> assert sorted(M.ar) == [
        ...     "Believe", "Desire", "Necessary", "Request", "Should", "T",
        ...     "Tell", "Trusted", "a", "b"]
        >>> assert M.believes_possible()
        """
        from hypothesis import strategies as st

        def per_agent(relations):
            return [[row[w] for row in relations]
                    for w in range(len(relations[0]))]

        def array(*shape):
            result = st.booleans()
            for size in reversed(shape):
                result = st.lists(result, min_size=size, max_size=size)
            return result

        def models(drawn):
            n, w, k, seed = drawn
            relation = st.lists(
                st.booleans(), min_size=w * n * n, max_size=w * n * n)
            serial = st.lists(st.lists(
                st.booleans(), min_size=w, max_size=w).filter(any),
                min_size=w, max_size=w)
            square = st.lists(st.lists(
                st.booleans(), min_size=w, max_size=w),
                min_size=w, max_size=w)
            boxes = dict.fromkeys("ab", relation)
            return st.fixed_dictionaries({
                **boxes, "Necessary": square, "T": array(w, k),
                "Trusted": array(w, k, k), "Request": array(w, k, k, w),
                "Tell": array(w, k, k, w),
                **{name: st.lists(kind, min_size=k, max_size=k).map(
                    per_agent) for name, kind in (
                        ("Believe", kd45(w)), ("Desire", serial),
                        ("Should", serial))}}).map(
                    lambda ar: cls(ob={WORLD: w, "A": k, "x": n},
                                   ar=frame(ar), seed=seed))
        return st.tuples(*map(st.sampled_from, (
            sizes, worlds, agents)), st.integers(0, 2 ** 32 - 1)
        ).flatmap(models)

    def believes_possible(self) -> Inequation[Tensor]:
        """
        The inclusion of relations ``R_B ⊆ R_D ; R^op`` from ``W @ A`` to
        ``W``, with ``R_B`` the beliefs, ``R_D`` the desires and ``R`` the
        relation of necessity: whenever an agent ``a`` has ``w R_B v``, some
        ``u`` has ``w R_D u`` for ``a`` and ``v R u``. It holds exactly when
        the model validates :meth:`desire_belief_possibility` at every world
        and agent, for every relation.

        >>> M = Model(ob={"W": 2, "A": 1}, ar={
        ...     "Believe": [[[0, 1]], [[0, 1]]],
        ...     "Desire": [[[1, 0]], [[0, 1]]], "Necessary": [[1, 0], [1, 1]]})
        >>> assert M.believes_possible()
        >>> M.ar["Necessary"] = [[0, 1], [0, 1]]
        >>> assert not M.believes_possible()
        >>> p = Box("p", Ty(), Ty())
        >>> M.ar["p"] = [1, 0]
        >>> M(Desire(p)).array.astype(int).tolist()
        [1, 0]
        >>> M(Believe(Possible(p))).array.astype(int).tolist()
        [0, 0]
        """
        W, agent = beta.Ty(WORLD), beta.Ty(A.inside[0].name)
        B, D = (beta.Box(name, W @ agent, W) for name in ("Believe", "Desire"))
        R = beta.Box("Necessary", W, W)
        M = beta.Model(self.ob, self.ar)
        return Inequation(M(B), M(D >> R[::-1]))

    # Belief, KD45.
    @axiom
    def belief_distribution(cls, model: Self) -> Inequation[Tensor]:
        """
        K: belief is closed under implication, ``Believe(a <= b) & Believe(a)
        ⊸ Believe(b)``, the implication written ``~(a & ~b)``.
        """
        return Inequation(
            model(Believe(~(a & ~b)) & Believe(a)),
            model(Believe(b)))

    @axiom
    def belief_necessitation(cls, model: Self) -> Equation[Tensor]:
        """
        N: what holds everywhere is believed, ``Believe(top)`` is the full
        relation.
        """
        return Equation(
            model(Believe(Assertion.blank(x, x))),
            model(Assertion.blank(A @ x, x)))

    @axiom
    def belief_consistency(cls, model: Self) -> Inequation[Tensor]:
        """
        D: what is believed, its negation is not, ``Believe(a) ⊸
        ~Believe(~a)``, on a serial relation.
        """
        return Inequation(model(Believe(a)), model(~Believe(~a)))

    @axiom
    def belief_positive_introspection(cls, model: Self) -> Inequation[Tensor]:
        """
        4: ``Believe(a) ⊸ Believe(Believe(a))``, the agent copied, on a
        transitive relation.
        """
        return Inequation(
            model(Believe(a)), model(copy_agent >> Believe(Believe(a))))

    @axiom
    def belief_negative_introspection(cls, model: Self) -> Inequation[Tensor]:
        """
        5: ``~Believe(a) ⊸ Believe(~Believe(a))``, the agent copied, on a
        euclidean relation.
        """
        return Inequation(
            model(~Believe(a)), model(copy_agent >> Believe(~Believe(a))))

    # Desire, KD.
    @axiom
    def desire_distribution(cls, model: Self) -> Inequation[Tensor]:
        """
        K: desire is closed under implication, ``Desire(a <= b) & Desire(a)
        ⊸ Desire(b)``.
        """
        return Inequation(
            model(Desire(~(a & ~b)) & Desire(a)),
            model(Desire(b)))

    @axiom
    def desire_necessitation(cls, model: Self) -> Equation[Tensor]:
        """
        N: what holds everywhere is desired, ``Desire(top)`` is the full
        relation.
        """
        return Equation(
            model(Desire(Assertion.blank(x, x))),
            model(Assertion.blank(A @ x, x)))

    @axiom
    def desire_consistency(cls, model: Self) -> Inequation[Tensor]:
        """
        D: what is desired, its negation is not, ``Desire(a) ⊸
        ~Desire(~a)``, on a serial relation.
        """
        return Inequation(model(Desire(a)), model(~Desire(~a)))

    # Telling, as the guards answer.
    @axiom
    def tell_truth(cls, model: Self) -> Equation[Tensor]:
        """
        A truthful speaker's telling is what it tells, no cut.
        """
        return Equation(
            model(veracity & Tell(a)), model(veracity & content))

    @axiom
    def tell_lie(cls, model: Self) -> Equation[Tensor]:
        """
        A liar's telling is the complement of what it tells, a cut.
        """
        return Equation(
            model(~veracity & Tell(a)), model(~veracity & ~content))

    @axiom
    def tell_negation(cls, model: Self) -> Equation[Tensor]:
        """
        Telling commutes with the cut, ``Tell(~a) == ~Tell(a)``, which no
        box modality does.
        """
        return Equation(model(Tell(~a)), model(~Tell(a)))

    # Obligation, KD, and trust.
    @axiom
    def obligation_distribution(cls, model: Self) -> Inequation[Tensor]:
        """
        K: obligation is closed under implication, ``Should(a <= b) &
        Should(a) ⊸ Should(b)``.
        """
        return Inequation(
            model(Should(~(a & ~b)) & Should(a)),
            model(Should(b)))

    @axiom
    def obligation_necessitation(cls, model: Self) -> Equation[Tensor]:
        """
        N: what holds everywhere is an obligation, ``Should(top)`` is the
        full relation.
        """
        return Equation(
            model(Should(Assertion.blank(x, x))),
            model(Assertion.blank(A @ x, x)))

    @axiom
    def obligation_consistency(cls, model: Self) -> Inequation[Tensor]:
        """
        D: no two obligations conflict, ``Should(a) ⊸ ~Should(~a)``, on a
        serial relation.
        """
        return Inequation(model(Should(a)), model(~Should(~a)))

    @axiom
    def permission_duality(cls, model: Self) -> Equation[Tensor]:
        """
        Permission is the cut of the obligation of the cut, ``May(a) ==
        ~Should(~a)``, in every Kripke model.
        """
        return Equation(model(May(a)), model(~Should(~a)))

    @axiom
    def trusted_request(cls, model: Self) -> Inequation[Tensor]:
        """
        A trusted request is an obligation: ``Trusted(r, s) & Request(r,
        s, a) ⊸ Should(s, a)``, on a frame where the obligations of ``s``
        are among what any ``r`` it trusts asks of it.
        """
        return Inequation(
            model(copy_agents >> trusted @ Request(a)), model(obliged))

    # Necessity and possibility.
    @axiom
    def possibility_duality(cls, model: Self) -> Equation[Tensor]:
        """
        Possibility is the cut of the necessity of the cut, ``Possible(a) ==
        ~Necessary(~a)``, in every Kripke model.
        """
        return Equation(model(Possible(a)), model(~Necessary(~a)))

    @axiom
    def rigidity_left(cls, model: Self) -> Equation[Tensor]:
        """
        Wires go into a bubble of possibility, since individuals are the
        same at every world: ``Possible(g >> a) == g >> Possible(a)`` for a
        diagram ``g`` with no box, here distinctness and a merge.
        """
        g = ~Id(x) @ x >> Spider(2, 1, x)
        return Equation(model(Possible(g >> a)), model(g >> Possible(a)))

    @axiom
    def rigidity_right(cls, model: Self) -> Equation[Tensor]:
        """
        Wires come out of a bubble of possibility: ``Possible(a >> g) ==
        Possible(a) >> g`` for a diagram ``g`` with no box, here a copy, a
        discard and a start, whose cut with the discard alone is the Barcan
        formula and its converse.
        """
        g = Spider(1, 2, x) >> x @ (Spider(1, 0, x) >> Spider(0, 1, x))
        return Equation(model(Possible(a >> g)), model(Possible(a) >> g))

    @axiom
    def rigidity_tensor(cls, model: Self) -> Equation[Tensor]:
        """
        Wires beside a bubble of possibility go through it: ``Possible(a @
        g) == Possible(a) @ g`` for a diagram ``g`` with no box, here a swap
        and distinctness.
        """
        g = Assertion.swap(x, x) >> ~Id(x) @ x
        return Equation(model(Possible(a @ g)), model(Possible(a) @ g))

    @axiom
    def desire_belief_possibility(cls, model: Self) -> Inequation[Tensor]:
        """
        If an agent wants ``a``, it believes ``a`` possible: ``Desire(a) ⊸
        Believe(Possible(a))``, for each agent. Its semantic counterpart is the
        inclusion of relations ``R_B ⊆ R_D ; R^op`` from ``W @ A`` to ``W``
        of :meth:`believes_possible`, which a frame satisfies exactly when
        it validates the law for every ``a``, the case of no desired world
        being ruled out by :meth:`desire_consistency`.
        """
        return Inequation(
            model(Desire(a)), model(Believe(Possible(a))))


for law in ("denial_identity", "denial_composition"):
    setattr(Model, law, getattr(beta.Model, law).inapplicable(
        "a law of the relations of x alone: a Kripke model reads every "
        "diagram from the world W too"))


EVENT = "A telling is an event, true or false whoever tells it."
""" Why the veracity laws of the guards do not apply to an event. """


class EventModel(Model):
    """
    A model where a telling is an event: ``Tell(d)``, from a speaker and a
    hearer, holds at a world when ``d`` holds at every world where the
    hearer does what the speaker told it there, the box of the relation
    ``Tell`` from ``W @ A @ A`` to ``W``, as a :class:`Request` is. It says
    nothing of what is true: a trusted telling creates obligations, see
    :meth:`trusted_telling`, and nothing else, so that the veracity laws of
    the guards, e.g. :meth:`Model.tell_truth`, do not apply. Trust settles
    whether to act, evidence settles what is true.

    >>> p, a = Box("p", Ty(), Ty()), Box("a", Ty(), A)
    >>> ar = {"a": [[1]], "T": [[1]], "p": [0], "Tell": [[[[0]]]]}
    >>> assert Model(ob={"W": 1, "A": 1}, ar=ar)(a @ a >> Tell(p)).array == 0
    >>> assert EventModel(ob={"W": 1, "A": 1}, ar=ar)(
    ...     a @ a >> Tell(p)).array == 1
    """
    events = True
    tell_truth = Model.tell_truth.inapplicable(EVENT)
    tell_lie = Model.tell_lie.inapplicable(EVENT)
    tell_negation = Model.tell_negation.inapplicable(EVENT)

    @classmethod
    def strategy(cls, sizes: tuple[int, ...] = (1, 2),
                 worlds: tuple[int, ...] = (1, 2, 3),
                 agents: tuple[int, ...] = (1, 2)):
        """
        Generate the frames :meth:`Model.strategy` does, read as events.

        >>> from hypothesis import find
        >>> M = find(EventModel.strategy(), lambda _: True)
        >>> assert isinstance(M, EventModel) and "Tell" in M.ar
        """
        return super().strategy(sizes, worlds, agents)

    @axiom
    def trusted_telling(cls, model: Self) -> Inequation[Tensor]:
        """
        A trusted telling of an instruction is an obligation: ``Trusted(r,
        s) & Tell(r, s, a) ⊸ Should(s, a)``, on a frame where the
        obligations of ``s`` are among what any ``r`` it trusts tells it.
        """
        return Inequation(
            model(copy_agents >> trusted @ Tell(a)), model(obliged))


def frame(ar: dict) -> dict:
    """
    The relations of a model with ``(v, u)`` added to necessity ``Necessary``
    whenever the beliefs of an agent see ``v`` from a world ``w`` whose
    first desired world for that agent is ``u`` and ``Necessary`` has no ``(v,
    u')`` for any desired ``u'``, so that :meth:`Model.believes_possible`
    holds, and the obligations of ``s`` added to each request and telling
    of ``r`` to ``s`` whenever ``r`` is trusted by ``s``, so that
    :meth:`Model.trusted_request` and :meth:`EventModel.trusted_telling`
    hold.

    >>> ar = frame({
    ...     "Believe": [[[0, 1]], [[0, 1]]], "Desire": [[[1, 0]], [[0, 1]]],
    ...     "Necessary": [[0, 0], [0, 0]]})
    >>> ar["Necessary"]
    [[False, False], [True, True]]
    >>> frame({**ar, "Trusted": [[[1]], [[0]]], "Should": [[[0, 1]], [[1, 0]]],
    ...        "Request": [[[[0, 0]]], [[[0, 0]]]]})["Request"]
    [[[[False, True]]], [[[False, False]]]]
    """
    B, D = ar["Believe"], ar["Desire"]
    R = [[bool(r) for r in row] for row in ar["Necessary"]]
    for w, agents in enumerate(B):
        for k, row in enumerate(agents):
            desired = [u for u, d in enumerate(D[w][k]) if d]
            for v, believed in enumerate(row):
                if believed and desired\
                        and not any(R[v][u] for u in desired):
                    R[v][desired[0]] = True
    widened = {name: [[[[bool(asked or trust and should)
                         for should, asked in zip(ar["Should"][w][s], row)]
                        for s, (row, trust) in enumerate(zip(rows, trusts))]
                       for rows, trusts in zip(ar[name][w], ar["Trusted"][w])]
                      for w in range(len(R))]
               for name in ("Request", "Tell") if name in ar}
    return {**ar, "Necessary": R, **widened}


def kd45(worlds: int):
    """
    Generate a serial, transitive and euclidean relation on a number of
    worlds, as a list of rows: some worlds fall into clusters, each of
    which sees exactly itself, and every other world sees one cluster.

    >>> from hypothesis import find
    >>> R = find(kd45(3), lambda R: sum(map(sum, R)) > 3)
    >>> assert all(any(row) for row in R)
    """
    from hypothesis import strategies as st

    def relation(drawn):
        labels, members = drawn
        members = [m or not any(members) and i == 0
                   for i, m in enumerate(members)]
        clusters = {label: [w for w in range(worlds)
                            if members[w] and labels[w] == label]
                    for label in labels}
        clusters = {k: v for k, v in clusters.items() if v}
        first = next(iter(clusters.values()))
        return [[v in clusters.get(labels[w], first)
                 for v in range(worlds)] for w in range(worlds)]
    return st.tuples(
        st.lists(st.integers(0, worlds - 1),
                 min_size=worlds, max_size=worlds),
        st.lists(st.booleans(), min_size=worlds, max_size=worlds)).map(
            relation)


@category
class Sort(beta.Sort):
    """
    The sort of a formula of higher-order modal logic, see
    :class:`beta.Sort <discopy.peirce.beta.Sort>`.

    >>> X = Sort("X")
    >>> assert isinstance(X.forall(lambda x: (X >> Prop)("P")(x)), Formula)
    >>> assert X != beta.Sort("X")
    """


class Exp(beta.Exp):
    """
    The exponential of two sorts of gamma, ``X >> Y``.

    >>> assert isinstance((Sort("X") >> Prop).inside[0], Exp)
    """
    ob = Sort


Sort.Under = Sort.Over = staticmethod(Exp)


@category
class Syntax(beta.Syntax):
    """
    The closed copy-discard diagrams of the sorts of gamma, see
    :class:`beta.Syntax <discopy.peirce.beta.Syntax>`.

    >>> p, q = Prop("p"), Prop("q")
    >>> assert isinstance((p & q).eval(), Syntax)
    """
    ob = Sort


MODALITIES = {"Necessary": Necessary, "Possible": Possible,
              "Everywhere": Everywhere}
""" The modalities that are connectives of a :class:`Formula`, by name. """


class Formula(beta.Formula):
    """
    A formula of higher-order modal logic: a formula of :mod:`beta
    <discopy.peirce.beta>` with the connectives :meth:`necessary`,
    :meth:`possible` and :meth:`everywhere`, each drawn as its bubble.

    >>> X = Sort("X")
    >>> S, I = (X >> Prop)("S"), (X >> Prop)("I")
    >>> formula = X.forall(lambda x: S(x) <= I(x)).necessary()
    >>> print(formula)
    Necessary(X.forall(lambda x: S(x) <= I(x)))
    >>> print(formula.to_diagram())
    Necessary(~(Spider(0, 1, X) >> Spider(1, 2, X) >> S @ X >> ~I))

    A formula is true or false at each world of a :class:`Model`, the first
    wire of its value:

    >>> M = Model(ob={"W": 2, "X": 1}, ar={
    ...     "S": [[1], [1]], "I": [[0], [1]], "Necessary": [[0, 1], [1, 1]]})
    >>> formula.eval(M).array.astype(int).tolist()
    [1, 0]
    """
    functor, ob = Syntax.Functor.id(Syntax), Sort
    diagram = Assertion

    @classmethod
    def logical(cls, name: str, typ: beta.Sort | None = None) -> beta.Formula:
        """
        The logical constant of a name, a connective ``Prop >> Prop`` for
        those of :data:`MODALITIES`.

        >>> assert Formula.logical("Necessary").cod == Prop >> Prop
        """
        prop = cls.ob("Prop")
        return (prop >> prop)(name) if name in MODALITIES\
            else super().logical(name, typ)

    @property
    def logic(self) -> str | None:
        """
        The name of the logical constant the term is, if it is one.

        >>> assert Formula.logical("Possible").logic == "Possible"
        >>> assert Prop("Possible").logic is None
        """
        if isinstance(self, self.ob.Constant) and self.name in MODALITIES:
            return self.name if self == self.logical(self.name) else None
        return super().logic

    def necessary(self) -> Formula:
        """
        That a formula holds at every world necessity reaches.

        >>> print(Prop("p").necessary().to_diagram())
        Necessary(p)
        """
        return self.logical("Necessary")(self)

    def possible(self) -> Formula:
        """
        That a formula holds at some world necessity reaches.

        >>> print(Prop("p").possible().to_diagram())
        Possible(p)
        """
        return self.logical("Possible")(self)

    def everywhere(self) -> Formula:
        """
        That a formula holds at every world.

        >>> print(Prop("p").everywhere().to_diagram())
        Everywhere(p)
        """
        return self.logical("Everywhere")(self)

    @classmethod
    def from_beta(cls, formula: beta.Formula) -> Formula:
        """
        The modal formula of one of :mod:`beta <discopy.peirce.beta>`, whose
        constants of :data:`MODALITIES` are then connectives, e.g. of one
        that :mod:`~discopy.montague` gives.

        >>> X, prop = beta.Sort("X"), beta.Prop
        >>> P, box = (X >> prop)("P"), (prop >> prop)("Necessary")
        >>> formula = Formula.from_beta(X.exists(lambda x: box(P(x))))
        >>> print(formula, "|", formula.to_diagram())
        X.exists(lambda x: Necessary(P(x))) | \
Spider(0, 1, X) >> Necessary(P)
        """
        functor = beta.Syntax.Functor(
            lambda typ: cls.ob(str(typ)),
            lambda box: functor(box.cod)(box.name), cod=cls.functor.cod)
        return functor(formula)

    def relation(self, context: list) -> beta.Diagram:
        """
        The diagram of a formula in normal form, see
        :meth:`beta.Formula.relation <discopy.peirce.beta.Formula.relation>`,
        a modality the bubble around the diagram of its argument, whose free
        variables cross into it.

        >>> x = Sort.Variable("x", Sort("X"))
        >>> P = (Sort("X") >> Prop)("P")
        >>> print(P(x).possible().relation([x]))
        Possible(P)
        """
        head, args = self.spine()
        if head.logic not in MODALITIES or not args:
            return super().relation(context)
        free = self.freevars
        return self.wiring(context, free)\
            >> MODALITIES[head.logic](args[0].relation(free))

    def extensional(self, other: beta.Formula) -> beta.Formula:
        """
        The formula that two terms of one sort are equal, two propositions
        when they hold at the same worlds: a property varies between worlds,
        so that to agree at one of them does not make two of them equal.

        >>> P, Q = ((Sort("X") >> Prop)(name) for name in "PQ")
        >>> print(P.extensional(Q))
        X.forall(lambda u: Everywhere(Iff(P(u), Q(u))))
        """
        result = super().extensional(other)
        return result.everywhere() if self.cod == self.ob("Prop") else result

    def eval(self, functor=None, context=None):
        """
        The truth value of a formula at each world of a :class:`Model`, that
        of its diagram, or its evaluation as a formula of beta given anything
        else, see :meth:`beta.Formula.eval
        <discopy.peirce.beta.Formula.eval>`.

        >>> M = Model(ob={"W": 2}, ar={
        ...     "p": [0, 1], "Necessary": [[1, 0], [0, 1]]})
        >>> Prop("p").necessary().eval(M).array.astype(int).tolist()
        [0, 1]
        """
        if not isinstance(functor, Model):
            return super().eval(functor, context)
        variables, body = self.binders()
        context = self.context if context is None else list(context) + [
            var for var in variables if var not in context]
        return functor(body.normal_form().relation(context))

    @classmethod
    def bubble(cls, box: monoidal.Box) -> beta.Formula:
        """
        The connective a bubble reads as, that of its mode for those of
        :data:`MODALITIES` when it has the wires of its body, so that the
        wire of an agent refuses it at any rotation.

        >>> print(Necessary(~Box("p", Ty(), Ty())).to_formula())
        Necessary(~p)
        >>> Necessary(Box("p", Ty(), Ty()), agent=A).rotate().to_formula()
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: ...
        """
        mode, arg = getattr(box, "mode", None), getattr(box, "arg", None)
        if mode in MODALITIES and len(box.dom @ box.cod) == len(
                arg.dom @ arg.cod):
            return cls.logical(mode)
        return super().bubble(box)


@Sort.extend
class Constant(Formula, beta.Constant):
    """
    A constant of a modal formula.

    >>> assert isinstance(Prop("p"), Constant)
    """


@Sort.extend
class Variable(Formula, beta.Variable):
    """
    A variable of a modal formula.

    >>> assert Variable("p", Prop).freevars == [Variable("p", Prop)]
    """


@Sort.extend
class Application(Formula, beta.Application):
    """
    The application of a modal formula to another.

    >>> assert isinstance(Prop("p").necessary(), Application)
    """


@Sort.extend
class Lambda(Formula, beta.Lambda):
    """
    The abstraction of a variable in a modal formula.

    >>> assert isinstance(Sort()(lambda: Prop(lambda p: ~p)), Lambda)
    """


@Sort.extend
class Kappa(Formula):
    """
    The outermost abstraction of a variable in a modal formula.

    >>> assert isinstance(Prop(lambda p: p.necessary()), Kappa)
    """


Prop = Sort("Prop")
""" The sort of propositions, true or false at each world. """

Diagram.formula = Formula

globals().update({
    name: getattr(Assertion, name) for name in factories(Assertion)
    if name not in globals() and isinstance(getattr(Assertion, name), type)})

export(__name__)
