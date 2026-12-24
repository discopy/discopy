# -*- coding: utf-8 -*-

""" DisCoPy: the Python toolkit for computing with string diagrams. """

import doctest

from discopy import (
    testable,
    abc,
    cat,
    monoidal,
    spacial,
    braided,
    symmetric,
    linear,
    rigid,
    pivotal,
    ribbon,
    compact,
    copydiscard,
    markov,
    mergenoise,
    comarkov,
    cartesian,
    cocartesian,
    biproduct,
    closed,
    hypergraph,
    cospan,
    egraph,
    combinatorial,
    rewrite,
    interaction,
    semicompact,
    feedback,
    traced,
    dataflow,
    stream,
    para,
    karoubi,
    lens,
    kraus,
    op,
    grothendieck,
    python,
    kleisli,
    monad,
    enriched,
    matrix,
    tensor,
    csp,
    hopf,
    group,
    rig,
    quantum,
    lambek,
    peirce,
    montague,
    drawing,
    utils,
    config,
    messages,
)

from discopy.version import (
    version as __version__,
    version_tuple as __version_info__
)

# A docstring example that needs an optional backend says so with `+EXTRA`.
# Registering the name keeps those docstrings parseable by plain doctest;
# acting on it is the job of `--skip-extra`, see test/plugin.py.
doctest.register_optionflag("EXTRA")
