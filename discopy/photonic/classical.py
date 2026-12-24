"""
Overview
--------

Classical operators acting on **bits** and
**natural-number modes** that can be
freely composed with quantum channels in :mod:`~discopy.photonic`.
The module covers

* **logic gates** on bits,
* **arithmetic** on modes (:math:`\\mathbb{N}`),
* **control boxes** that condition quantum sub-circuits on classical data,
* **classical functions** defined by a Python function, or a binary matrix,
* generators for **copying, swapping, post-selection** and **discarding**
* bits, digits, & postselection such as :func:`Bit` and :func:`Digit`.

Logic gates
-----------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Not
    Xor
    And
    Or
    CopyBit
    SwapBit
    Z
    X
    H

Arithmetic on modes
-------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Add
    Sub
    Multiply
    Divide
    Mod2
    CopyN
    SwapN

Control & routing
-----------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    BitControlledGate
    BitControlledPhaseShift
    ClassicalFunction
    BinaryMatrix

Bits, digits, & selection
-------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    PostselectBit
    PostselectDigit
    DiscardBit
    DiscardMode
    Digit
    Bit
    Id
    Scalar

Examples of usage
-----------------

**1. Classical functions implemented in three ways**

We can implement classical functions:

1. Using a :code:`ClassicalFunction` with a Python function.
2. Using a :code:`BinaryMatrix` to define the transformation.
3. Using primitives such as :code:`Xor`, :code:`Add`, etc.

>>> xor_gate = Xor(2)
>>>
>>> f = ClassicalFunction(lambda b: [b[0] ^ b[1]],
...                       bit**2, bit)
>>> m = BinaryMatrix([[1, 1]])   # (a,b) => a ⊕ b
>>>
>>> import numpy as np
>>> target = xor_gate.double().to_tensor().eval().array
>>> assert np.allclose(f.double().to_tensor().eval().array, target)
>>> assert np.allclose(m.double().to_tensor().eval().array, target)

**2. A bit-controlled Pauli-Z on a photonic dual-rail qubit**

The classical functions defined above can be
used to control quantum operations.
In particular, given classical measurement outcomes,
we can perform postprocessing
and feed the result into a controlled quantum gate.

>>> from discopy.photonic.modes import DualRail, PhaseShiftDR
>>> ctrl  = Bit(1)           # 1 post-selection (classical control wire)
>>> zgate = PhaseShiftDR(0.5)
>>> cZ    = BitControlledGate(zgate)   # applies Z only when control bit = 1
>>> hybrid = ctrl @ DualRail(1) >> cZ
>>> hybrid.draw(doctest="docs/_static/photonic/controlled_Z.svg")

.. image:: /_static/photonic/controlled_Z.svg
   :align: center

**3. Arithmetic on natural-number modes**

>>> num = Digit(3, 2)
>>> add = Add(2)                     # (x, y) => x + y
>>> parity = add >> Mod2()            # outputs (x + y) mod 2 as a bit
>>> post = PostselectBit(1)
>>> assert np.allclose(
...     (num >> parity >> post).double().to_tensor().eval().array, 1
... )

"""

from typing import Callable, List
import numpy as np
from sympy import lambdify
from discopy.utils import factory_name, from_tree, rsubs
from discopy.photonic import channel
from discopy.photonic.core import (
    control,
    zw,
    zx,
    diagram
)
from discopy.photonic.channel import (
    bit,
    mode,
    qmode,
    qubit,
    Discard,
    CQMap,
    Channel,
    Diagram
)


class BitControlledGate(Channel):
    """
    Represents a gate that is
    controlled by a classical bit.
    It uses a `BitControlledBox` to define
    the Kraus operators for the gate.
    """
    class _BitControlledSingleBox(Channel):
        """
        The box of a :class:`BitControlledGate`: it keeps its gate and its
        default, the identity unless one is given, as its ``data``, so that
        equality reads them, and prints the call to
        :class:`BitControlledGate` that builds it.
        """

        def __init__(
            self,
            control_gate,
            default_gate=None,
            classical=False,
            is_dagger=False
        ):
            if default_gate is None:
                default_gate = control_gate.id(control_gate.dom)
            if isinstance(control_gate, (Diagram, Channel)):
                assert control_gate.is_pure, \
                    "The input gates must be pure quantum channels"
                control_gate_single = control_gate.get_kraus()
            else:
                control_gate_single = control_gate

            if isinstance(default_gate, (Diagram, Channel)):
                assert default_gate.is_pure, \
                    "The input gates must be pure quantum channels"
                default_gate_single = default_gate.get_kraus()
            else:
                default_gate_single = default_gate

            if control_gate_single.dom[0] == diagram.bit:
                tp = qubit if not classical else bit
            else:
                tp = qmode if not classical else mode

            kraus = control.BitControlledBox(
                control_gate_single,
                default_gate_single
            )

            dom = bit @ tp**len(control_gate_single.dom)
            cod = tp**len(control_gate_single.cod)
            super().__init__(
                "BitControlledGate",
                kraus.dagger() if is_dagger else kraus,
                cod if is_dagger else dom,
                dom if is_dagger else cod
            )
            self.control_gate, self.default_gate = control_gate, default_gate
            self.classical, self.is_dagger = classical, is_dagger
            self.data = (control_gate, default_gate)

        def __repr__(self):
            dagger = ", is_dagger=True" if self.is_dagger else ""
            classical = ", classical=True" if self.classical else ""
            delay = f".delay({self.time_step})" if self.time_step else ""
            return f"{factory_name(BitControlledGate)}("\
                f"{self.control_gate!r}, {self.default_gate!r}"\
                f"{dagger}{classical}){delay}"

        def dagger(self):
            return type(self)(self.control_gate, self.default_gate,
                              self.classical, not self.is_dagger).delay(
                                  self.time_step or 0)

        @property
        def free_symbols(self):
            """ The symbols of its gates. """
            return self.control_gate.free_symbols\
                | self.default_gate.free_symbols

        def to_tree(self) -> dict:
            tree = {"factory": factory_name(BitControlledGate),
                    "control_gate": self.control_gate.to_tree(),
                    "default_gate": self.default_gate.to_tree()}
            if self.is_dagger:
                tree["is_dagger"] = True
            if self.classical:
                tree["classical"] = True
            if self.time_step:
                tree["time_step"] = self.time_step
            return tree

    @classmethod
    def from_tree(cls, tree: dict):
        return cls(from_tree(tree["control_gate"]),
                   from_tree(tree["default_gate"]),
                   is_dagger=tree.get("is_dagger", False),
                   classical=tree.get("classical", False)).delay(
                       tree.get("time_step", 0))

    def __new__(cls, diag, default_box=None, is_dagger=False, classical=False):
        if default_box is not None:
            return cls._BitControlledSingleBox(
                diag, default_box, classical, is_dagger)

        boxes, staircases = [], diag.to_staircases()
        for i in range(len(staircases)):
            layer = staircases[i]
            (box, offset), = layer.inside[0].boxes_and_offsets
            left = layer.dom[:offset]
            right = layer.dom[offset + len(box.dom):]
            if box.cod == box.dom:
                copy = Z(1, 2)

                layers = [
                    copy @ left @ box.dom @ right,
                    channel.Diagram.permutation(
                        [
                            0, *range(2, 2+len(left)), 1,
                            *range(2+len(left), 2+len(left)+len(box.dom))
                        ], bit**2 @ left @ box.dom
                    ) @ right,
                    bit @ left @ cls._BitControlledSingleBox(box, ) @ right
                ]

                boxes.append(channel.Diagram.then(*layers))
            else:
                boxes.append(bit @ layer)

        boxes.append(Z(1, 0) @ diag.cod)
        if is_dagger:
            return channel.Diagram.then(*boxes).dagger()
        return channel.Diagram.then(*boxes)


class BitControlledPhaseShift(Channel):
    """
    Represents a phase shift operation
    that is controlled by classical bits.
    It uses a `ControlledPhaseShiftBox` to
    define the Kraus operators for the phase shift.

    Its constructor takes its fields, so that its dagger and its delay
    rebuild it (next#810, #666):

    >>> shift = BitControlledPhaseShift(lambda x: [x[0]], 1)
    >>> assert shift.dagger().dagger() == shift
    >>> assert shift.delay().dom == shift.dom.delay()
    """
    serialised_attrs = (
        "function", "n_modes", "n_control_modes", "dom", "cod", "is_dagger",
        "time_step")

    def __init__(self,
                 function: Callable[[List[int]], List[int]],
                 n_modes: int = 1,
                 n_control_modes: int = 1):
        self.function = function
        self.n_modes, self.n_control_modes = n_modes, n_control_modes
        kraus = diagram.Diagram.swap(
            diagram.Mode(n_modes), diagram.Mode(n_control_modes)
        ) >> control.ControlledPhaseShift(function,
                                          n_modes,
                                          n_control_modes)
        super().__init__(
            "BitControlledPhaseShift",
            kraus,
            qmode**n_modes @ mode**n_control_modes,
            qmode**n_modes,
        )

    def __repr__(self):
        if self.time_step:
            return super().__repr__()
        n_modes = len(self.cod)
        n_control = len(self.dom) - n_modes
        return f"{factory_name(type(self))}({self.function!r}, "\
            f"{n_modes}, {n_control})"

    def to_tree(self) -> dict:
        raise TypeError(
            f"{factory_name(type(self))} has no tree: its function is a "
            "Python callable, which JSON cannot hold.")


DiscardBit = lambda n: Discard(bit**n)  # noqa: E731
DiscardMode = lambda n: Discard(mode**n)  # noqa: E731


class ClassicalBox(CQMap):
    """
    Base class for classical boxes.
    """


class Scalar(ClassicalBox):
    """
    Scalar box in the classical circuit.
    """

    serialised_attrs = ("value", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, value):
        self.value = value
        super().__init__(
            f"{value}",
            diagram.Scalar(value),
            bit**0,
            bit**0
        )


class Add(ClassicalBox):
    """
    Classical addition of n natural numbers.
    The domain of the map is n modes.
    The map will perform addition on the basis states.
    """
    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n):
        self.n = n
        super().__init__(
            f"AddInt({n})",
            zw.Add(n),
            mode**n,
            mode
        )


class Sub(ClassicalBox):
    """
    Classical subtraction: subtract the first number from the second.
    The domain of the map is 2 modes.
    The map will perform subtraction on the basis states.
    If the result is negative, it will return a 0 map.
    """
    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "SubInt",
            (
                diagram.Id(diagram.Mode(1)) @ zw.Add(2).dagger() >>
                diagram.Spider(2, 0, diagram.Mode(1)) @
                diagram.Id(diagram.Mode(1))
            ),
            mode**2,
            mode
        )


class Multiply(ClassicalBox):
    """
    Classical multiplication of 2 natural numbers.
    The domain of the map is 2 modes.
    The map will perform multiplication on the basis states.
    """
    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "MultiplyInt",
            zw.Multiply(),
            mode**2,
            mode
        )


class Divide(ClassicalBox):
    """
    Classical division: divide the first number by the second.
    The domain of the map is 2 modes.
    The map will perform division on the basis states.
    If the result is not an integer, it will return a 0 map.
    """
    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "DivideInt",
            zw.Divide(),
            mode**2,
            mode
        )


class Mod2(ClassicalBox):
    """
    Classical modulo 2.
    The domain of the map is a mode.
    The codomain of the map is a bit.
    The map will perform modulo 2 on the basis states.
    """
    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "ModInt",
            control.Mod2(),
            mode,
            bit
        )


class CopyN(ClassicalBox):
    """
    Classical copy of n natural numbers.
    The domain of the map is a mode.
    The codomain of the map is n modes.
    The map will perform copy on the basis states.
    """
    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n):
        self.n = n
        super().__init__(
            f"CopyInt({n})",
            diagram.Spider(1, n, diagram.Mode(1)),
            mode,
            mode**n
        )


class SwapN(ClassicalBox):
    """
    Classical swap of 2 natural numbers.
    The domain of the map is 2 modes.
    The codomain of the map is 2 modes.
    The map will perform swap on the basis states.
    """
    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "SwapInt",
            diagram.Swap(diagram.Mode(1), diagram.Mode(1)),
            mode**2,
            mode**2
        )


class PostselectBit(ClassicalBox):
    """
    Postselect on a bit result.
    The domain of the map is a bit.

    Postselecting on no bit is not a map, it is the identity: the empty
    case is rejected rather than read as one bit.

    >>> PostselectBit()
    Traceback (most recent call last):
    ...
    ValueError: Postselect on at least one bit, or compose Id() instead.
    """
    serialised_attrs = ("*bits", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, *bits):
        if not bits:
            raise ValueError(
                "Postselect on at least one bit, or compose Id() instead.")
        if not all(bit in (0, 1) for bit in bits):
            raise ValueError("Bits must be a list of 0s and 1s.")
        self.bits = bits
        kraus = zx.Id(0)
        # pylint: disable=invalid-name
        for b in bits:
            kraus = kraus @ zx.X(1, 0, 0.5**b)
        kraus = kraus @ diagram.Scalar(1 / np.sqrt(2**len(bits)))
        super().__init__(
            f"PostselectBit({bits})",
            kraus,
            bit**len(bits),
            bit**0
        )


class PostselectDigit(ClassicalBox):
    """
    Postselect on a digit result.
    The domain of the map is a digit.

    >>> PostselectDigit()
    Traceback (most recent call last):
    ...
    ValueError: Postselect on at least one digit, or compose Id() instead.
    """
    serialised_attrs = ("*digits", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, *digits):
        if not digits:
            raise ValueError(
                "Postselect on at least one digit, or compose Id() instead.")
        if not all(isinstance(digit, int) for digit in digits):
            raise ValueError("Digits must be a list of integers.")
        self.digits = digits
        super().__init__(
            f"PostselectDigit({self.digits})",
            zw.Select(*self.digits),
            mode**len(self.digits),
            mode**0
        )


class Not(ClassicalBox):
    """
    Classical NOT gate.
    The domain of the map is a bit.
    The codomain of the map is a bit.
    The map will perform NOT on the basis states.
    """
    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "NotBit",
            zx.X(1, 1, 0.5),
            bit,
            bit
        )


class Xor(ClassicalBox):
    """
    Classical XOR gate.
    The domain of the map is n bits.
    The codomain of the map is a bit.
    The map will perform XOR on the basis states.
    """
    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n=2):
        self.n = n
        super().__init__(
            f"Xor({n})",
            zx.X(n, 1) @ diagram.Scalar(np.sqrt(2 ** (n - 1))),
            bit**n,
            bit
        )


class And(ClassicalBox):
    """
    Classical AND gate.
    The domain of the map is n bits.
    The codomain of the map is a bit.
    The map will perform AND on the basis states.
    """
    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n=2):
        self.n = n
        super().__init__(
            "AndBit",
            zx.And(n),
            bit**n,
            bit
        )


class CopyBit(ClassicalBox):
    """
    Classical copy of a bit.
    The domain of the map is a bit.
    The codomain of the map is n bits.
    The map will perform copy on the basis states.
    """
    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n=2):
        self.n = n
        super().__init__(
            f"CopyBit({n})",
            zx.Z(1, n),
            bit,
            bit**n
        )


class SwapBit(ClassicalBox):
    """
    Classical swap of 2 bits.
    The domain of the map is 2 bits.
    The codomain of the map is 2 bits.
    The map will perform swap on the basis states.
    """
    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "SwapBit",
            diagram.Swap(diagram.Bit(1), diagram.Bit(1)),
            bit**2,
            bit**2
        )


class Or(ClassicalBox):
    """
    Classical OR gate.
    The domain of the map is n bits.
    The codomain of the map is a bit.
    The map will perform OR on the basis states.
    """
    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n=2):
        self.n = n
        super().__init__(
            f"Or({n})",
            zx.Or(n),
            bit**n,
            bit
        )

# pylint: disable=invalid-name


class Z(ClassicalBox):
    """Z spider."""
    tikzstyle_name = "Z"
    color = "green"
    draw_as_spider = True

    serialised_attrs = (
        "n_legs_in", "n_legs_out", "phase", "dom", "cod", "is_dagger",
        "time_step")

    def __init__(self, n_legs_in, n_legs_out, phase=0):
        self.n_legs_in, self.n_legs_out = n_legs_in, n_legs_out
        kraus = zx.Z(n_legs_in, n_legs_out, phase)
        self.phase = phase
        super().__init__(
            f"Z({phase})",
            kraus,
            bit**n_legs_in,
            bit**n_legs_out,
        )
        self.data = phase

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(len(self.dom), len(self.cod), lambdify(
            symbols, self.phase, **kwargs)(*xs))

    def subs(self, *args):
        return type(self)(
            len(self.dom), len(self.cod), rsubs(self.phase, *args))


# pylint: disable=invalid-name
class X(ClassicalBox):
    """X spider."""
    tikzstyle_name = "X"
    color = "red"
    draw_as_spider = True

    serialised_attrs = (
        "n_legs_in", "n_legs_out", "phase", "dom", "cod", "is_dagger",
        "time_step")

    def __init__(self, n_legs_in, n_legs_out, phase=0):
        self.n_legs_in, self.n_legs_out = n_legs_in, n_legs_out
        kraus = zx.X(n_legs_in, n_legs_out, phase)
        self.phase = phase
        super().__init__(
            f"X({phase})",
            kraus,
            bit**n_legs_in,
            bit**n_legs_out,
        )
        self.data = phase

    lambdify, subs = Z.lambdify, Z.subs
# pylint: disable=invalid-name


class H(ClassicalBox):
    """Hadamard spider."""
    tikzstyle_name = "H"
    color = "blue"
    draw_as_spider = True

    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        kraus = zx.H
        super().__init__(
            "H",
            kraus,
            bit,
            bit,
        )


class ControlChannel(ClassicalBox):
    """
    Syntactic sugar.
    Converts a classical circuit (Diagram or Box)
    into a CQMap, allowing
    it to be used as a control channel in hybrid quantum-classical systems.
    """


class ClassicalFunction(ControlChannel):
    """
    A classical function box between modes or bits,
    mapping an input list of natural numbers or
    a list of bits to a list of
    natural numbers or a list of bits.

    Example
    -------
    >>> from discopy.photonic.classical import X, Scalar
    >>> xor = X(2, 1) @ Scalar(2**0.5)
    >>> f_res = (ClassicalFunction(lambda x: [x[0] ^ x[1]],
    ...         bit**2,
    ...         bit)).double().to_tensor().eval().array
    >>> xor_res = xor.double().to_tensor().eval().array
    >>> assert np.allclose(f_res, xor_res)
    """

    def __init__(self, function, dom, cod):
        self.function = function
        box = control.ClassicalFunctionBox(
            function,
            dom.single(),
            cod.single()
        )
        super().__init__(
            box.name,
            box,
            *(channel.Ty(*[channel.Ob(
                channel.Ob.classical[ob.name], time_step=ob.time_step)
                for ob in ty.inside]) for ty in (box.dom, box.cod)),
        )

    def __repr__(self):
        return f"{factory_name(type(self))}({self.function!r}, "\
            f"{self.dom!r}, {self.cod!r})"

    to_tree = BitControlledPhaseShift.to_tree


class BinaryMatrix(ControlChannel):
    """
    Represents a linear transformation over
    GF(2) using matrix multiplication.

    Example
    -------
    >>> from discopy.photonic.classical import X, Scalar
    >>> xor = X(2, 1) @ Scalar(2**0.5)
    >>> matrix = [[1, 1]]
    >>> m_res = BinaryMatrix(matrix).double().to_tensor().eval().array
    >>> xor_res = xor.double().to_tensor().eval().array
    >>> assert np.allclose(m_res, xor_res)
    """

    serialised_attrs = ("matrix", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix).tolist()
        box = control.BinaryMatrixBox(matrix)
        super().__init__(
            box.name,
            box,
            channel.Ty(
                *[channel.Ob.classical[ob.name] for ob in box.dom.inside]
            ),
            channel.Ty(
                *[channel.Ob.classical[ob.name] for ob in box.cod.inside]
            ),
        )


class Digit(ClassicalBox):
    """
    Create a classical state with
    a natural number.

    >>> Digit()
    Traceback (most recent call last):
    ...
    ValueError: Create at least one digit, or compose Id() instead.
    """
    serialised_attrs = ("*photons", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, *photons: int):
        if not photons:
            raise ValueError(
                "Create at least one digit, or compose Id() instead.")
        self.photons = photons
        super().__init__(
            f"Digit({self.photons})",
            zw.Create(*self.photons),
            mode**0,
            mode**len(self.photons)
        )


Bit = lambda *bits: PostselectBit(*bits).dagger()  # noqa: E731

CtrlX = Channel(
  "Controlled-X",
  zx.X(2, 1) @ diagram.Scalar(2 ** 0.5),
  dom=bit @ qubit,
  cod=qubit
)

CtrlZ = Channel(
  "Controlled-Z",
  (
    zx.H @ diagram.bit >>
    zx.Z(2, 1) @ diagram.Scalar(2 ** 0.5)
  ),
  dom=bit @ qubit,
  cod=qubit
)


def Id(n):
    """
    Classical identity wire.
    """
    if isinstance(n, channel.Ty):
        return Diagram.id(n)
    raise TypeError(f"Expected a channel.Ty, got {type(n)}")
