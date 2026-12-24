# -*- coding: utf-8 -*-

"""
DisCoPy's `Kleisli <https://ncatlab.org/nlab/show/Kleisli+category>`_ modules:
monad, channel, additive, multiplicative and token.

.. autosummary::
    :template: module.rst
    :toctree: ../_api

    monad
    channel
    additive
    multiplicative
    token
"""

from discopy.kleisli import (
    monad, channel, additive, multiplicative, token)
from discopy.kleisli.monad import (
    Monad, Maybe, List, Powerset, Subdistribution, Seed)
from discopy.kleisli.channel import Channel
from discopy.kleisli.token import Machine
