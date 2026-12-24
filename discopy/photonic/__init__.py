"""
String diagrams for networked quantum computing, mixing qubits, photonic
modes and classical bits, with lossy channels, heralded measurements and
classical feed-forward, evaluated as tensor networks or with permanents.
It began as `Optyx <https://github.com/CQCL/optyx>`_, ZX-based software for
networked quantum computing.

:mod:`~discopy.photonic.channel` is the category of channels these diagrams
live in, with qubits in :mod:`~discopy.photonic.qubits`, photons in
:mod:`~discopy.photonic.modes` and bits in
:mod:`~discopy.photonic.classical`, on top of the calculi of
:mod:`~discopy.photonic.core`. :mod:`~discopy.photonic.contextuality` gives
the empirical models of their Bell tests,
:mod:`~discopy.photonic.interaction` closes their feedback loops as
combinatorial maps of recurrent channels with stream and stationary
semantics, :mod:`~discopy.photonic.term` compiles linear terms with bangs to
them, :mod:`~discopy.photonic.sampling` samples their outputs tick after
tick, :mod:`~discopy.photonic.compiler` compiles measurement-based
patterns to single-emitter photonic hardware, and
:mod:`~discopy.photonic.perceval` converts from and simulates with
Perceval.

.. autosummary::
    :template: module.rst
    :toctree: ../_api

    channel
    backends
    stateful
    fixpoint
    qubits
    modes
    classical
    contextuality
    interaction
    term
    core
    sampling
    perceval
    compiler

Note
----
Unlike the rest of DisCoPy, which is under the BSD 3-Clause License,
``discopy.photonic`` is under the Apache License, Version 2.0: see ``LICENSE``
and ``NOTICE`` in its directory. It needs the ``photonic`` extra of this
repository, e.g. ``uv sync --group photonic``, or
``pip install -e '.[photonic]'`` from a clone: the ``discopy`` on PyPI does not
include ``discopy.photonic`` yet.
``import discopy.photonic`` imports none of perceval, graphix, pytket or qiskit
until they are called for.
"""

from discopy.photonic import channel
from discopy.photonic.core import zw
from discopy.photonic.core import zx
from discopy.photonic.core import path
from discopy.photonic import backends
from discopy.photonic.core import diagram
from discopy.photonic.core import control
from discopy.photonic import term
from discopy.photonic.term import Term
from discopy.photonic.channel import (
    Channel,
    CQMap,
    Discard,
    Encode,
    Measure,
    Diagram,
    Swap,
    Spider,
    Id,
    Scalar,
    mode,
    qmode,
    qubit,
    bit
)
