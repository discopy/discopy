"""
The Fock space of a few modes with a definite photon number: its basis
:func:`sector` and lookup :func:`position`, the action of linear optics on it
by the rotations of :func:`givens`, the pure states :class:`FockState` of a
loop and the :class:`Source` of the photons injected into it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np


@cache
def sector(modes: int, photons: int) -> np.ndarray:
    """
    The occupations of `photons` photons in `modes` modes, one per row, in
    lexicographic order: a basis of the `photons`-photon sector of Fock space.

    >>> sector(2, 2).tolist()
    [[0, 2], [1, 1], [2, 0]]
    >>> from math import comb
    >>> len(sector(4, 3)) == comb(4 + 3 - 1, 3)
    True
    """
    if modes == 0:
        return np.zeros((int(photons == 0), 0), dtype=np.int8)
    return np.vstack([
        np.hstack([np.full((len(rest), 1), first, dtype=np.int8), rest])
        for first in range(photons + 1)
        for rest in [sector(modes - 1, photons - first)]])


def encode(occupations: np.ndarray, photons: int) -> np.ndarray:
    """
    One integer per row of `occupations`, the digits of base `photons + 1`.

    >>> encode(np.array([[1, 2], [2, 0]]), 2).tolist()
    [7, 2]
    """
    values = np.zeros(len(occupations), dtype=np.int64)
    for mode in reversed(range(occupations.shape[1])):
        values = values * (photons + 1) + occupations[:, mode]
    return values


@cache
def lookup(modes: int, photons: int) -> tuple:
    """
    The sorted integer keys of the occupations of :func:`sector` and the
    permutation sorting them, to look occupations up in the sector.
    """
    values = encode(sector(modes, photons), photons)
    order = np.argsort(values)
    return values[order], order


def position(occupations: np.ndarray, photons: int) -> np.ndarray:
    """
    The positions of `occupations` in :func:`sector`.

    >>> position(np.array([[1, 1], [2, 0]]), 2).tolist()
    [1, 2]
    """
    values, order = lookup(occupations.shape[1], photons)
    return order[np.searchsorted(values, encode(occupations, photons))]


@cache
def pairs(modes: int, photons: int, mode: int) -> tuple:
    """
    The rows of :func:`sector` grouped by everything but the occupations of
    `mode` and `mode + 1`: for every total :math:`s` of these two modes, an
    array with one group per row, ordered by the occupation of `mode`.

    >>> [(total, groups.tolist()) for total, groups in pairs(2, 1, 0)]
    [(1, [[0, 1]])]
    """
    occupations = sector(modes, photons)
    total = occupations[:, mode] + occupations[:, mode + 1]
    rest = occupations.copy()
    rest[:, [mode, mode + 1]] = 0
    order = np.lexsort((occupations[:, mode],
                       encode(rest, photons), total)).astype(np.int32)
    return tuple(
        (int(s), order[total[order] == s].reshape(-1, s + 1))
        for s in np.unique(total))


def twomode(matrix: np.ndarray, photons: int) -> np.ndarray:
    """
    The action of a two-mode unitary `matrix` on the `photons`-photon sector
    of two modes, in the basis :math:`|k, s - k\\rangle` ordered by
    :math:`k`: the column :math:`k` expands
    :math:`(u_{00} a^\\dagger + u_{10} b^\\dagger)^k
    (u_{01} a^\\dagger + u_{11} b^\\dagger)^{s - k}|0\\rangle
    / \\sqrt{k! (s - k)!}`.

    It is computed as :math:`\\exp d\\Gamma(H)` for the logarithm
    :math:`u = \\exp H` of :func:`generator`, where
    :math:`d\\Gamma(H) = \\sum_{ij} H_{ij} a_i^\\dagger a_j` is
    tridiagonal and skew-Hermitian on the sector, so that the result is
    unitary to machine precision at any number of photons, where expanding
    the products cancels catastrophically.

    A balanced beam splitter bunches two photons:

    >>> splitter = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    >>> twomode(splitter, 2)[:, 1].round(3).tolist()
    [-0.707, 0.0, 0.707]
    """
    log = generator(matrix)
    levels = np.arange(photons + 1)
    hopping = np.sqrt(levels[1:] * levels[:0:-1])
    lift = np.diag(levels * log[0, 0] + levels[::-1] * log[1, 1]) \
        + np.diag(hopping * log[0, 1], -1) + np.diag(hopping * log[1, 0], 1)
    phases, vectors = np.linalg.eigh(-1j * lift)
    return np.real_if_close(vectors * np.exp(1j * phases) @ vectors.conj().T)


def generator(unitary: np.ndarray) -> np.ndarray:
    """
    A skew-Hermitian logarithm :math:`H` of a 2x2 `unitary`
    :math:`u = e^{i \\alpha} v` with :math:`v \\in SU(2)` and
    :math:`\\mathrm{tr}\\, v \\geq 0`, i.e. :math:`v = \\cos \\theta + K`
    for a traceless skew-Hermitian :math:`K` with :math:`K^2 = -\\sin^2
    \\theta` and :math:`\\theta \\leq \\pi / 2`: then
    :math:`H = i \\alpha + \\theta K / \\sin \\theta`.

    >>> from scipy.linalg import expm
    >>> unitary = np.array([[0, 1j], [1, 0]])
    >>> bool(np.allclose(expm(generator(unitary)), unitary))
    True
    """
    unitary = np.asarray(unitary, dtype=complex)
    alpha = np.angle(np.linalg.det(unitary)) / 2
    special = unitary * np.exp(-1j * alpha)
    if np.trace(special).real < 0:
        special, alpha = -special, alpha + np.pi
    skew = (special - special.conj().T) / 2
    theta = np.arctan2(np.sqrt(abs(skew[0, 0]) ** 2 + abs(skew[0, 1]) ** 2),
                       np.trace(special).real / 2)
    return 1j * alpha * np.eye(2) + skew / np.sinc(theta / np.pi)


def eliminate(matrix: np.ndarray, column: int) -> list:
    """
    Zero the entries of `column` below the diagonal of `matrix` in place, by
    rotations of adjacent rows from the bottom up: the rotations
    :math:`(i, r)` acting as :math:`r` on rows :math:`i, i + 1`, in the
    order they are applied.

    >>> matrix = np.array([[0], [0.6], [0.8]], dtype=complex)
    >>> [mode for mode, _ in eliminate(matrix, 0)]
    [1, 0]
    >>> np.abs(matrix).round(3).tolist()
    [[1.0], [0.0], [0.0]]
    """
    rotations = []
    for row in range(len(matrix) - 1, column, -1):
        top, bottom = matrix[row - 1, column], matrix[row, column]
        if abs(bottom) <= 1e-15:
            continue
        rotation = np.array([[np.conj(top), np.conj(bottom)], [-bottom, top]]
                            ) / np.hypot(abs(top), abs(bottom))
        matrix[row - 1:row + 1] = rotation @ matrix[row - 1:row + 1]
        rotations.append((row - 1, rotation))
    return rotations


def givens(unitary: np.ndarray) -> tuple:
    """
    The phases :math:`d` and the rotations of adjacent modes
    :math:`(i_1, u_1), \\dots, (i_K, u_K)` with
    :math:`U = u_1 \\cdots u_K \\, \\mathrm{diag}(d)`, the decomposition of
    the Reck scheme, one :func:`eliminate` per column.

    >>> unitary = np.array([[0, 1j], [1, 0]])
    >>> phases, rotations = givens(unitary)
    >>> rotation = np.eye(2, dtype=complex)
    >>> for mode, matrix in rotations:
    ...     rotation[mode:mode + 2, mode:mode + 2] = matrix
    >>> bool(np.allclose(rotation @ np.diag(phases), unitary))
    True
    """
    current = np.array(unitary, dtype=complex)
    rotations = [(mode, rotation.conj().T)
                 for column in range(len(current) - 1)
                 for mode, rotation in eliminate(current, column)]
    return np.diag(current), rotations


def interfere(unitary: np.ndarray, vector: np.ndarray,
              photons: int) -> np.ndarray:
    """
    The action of the mode matrix `unitary` on a `vector` of the
    `photons`-photon sector, one rotation of :func:`givens` at a time.

    >>> splitter = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    >>> interfere(splitter, np.array([0, 1, 0]), 2).real.round(3).tolist()
    [-0.707, 0.0, 0.707]
    """
    phases, rotations = givens(unitary)
    return rotate(phases, rotations, vector, photons,
                  lambda step, total: twomode(rotations[step][1], total))


def rotate(phases, rotations, vector, photons, table) -> np.ndarray:
    """
    Apply the decomposition `phases, rotations` of :func:`givens` to a
    `vector` of the `photons`-photon sector, where `table(step, total)` is
    :func:`twomode` of rotation `step` on `total` photons.
    """
    vector = np.asarray(vector, dtype=complex) * np.prod(
        phases ** sector(len(phases), photons), axis=1)
    for step in reversed(range(len(rotations))):
        for total, groups in pairs(len(phases), photons, rotations[step][0]):
            vector[groups] = vector[groups] @ table(step, total).T
    return vector


@dataclass
class FockState:
    """
    A pure state of modes with a definite photon number, such as the loop of
    an :class:`Interferometer`: the amplitude `amplitudes[i]` of the
    occupation `occupations[i]`.

    >>> FockState.vacuum(2)
    FockState(occupations=[[0, 0]], amplitudes=[1.0])
    """
    occupations: np.ndarray
    amplitudes: np.ndarray

    def __post_init__(self):
        self.occupations = np.asarray(self.occupations, dtype=int)
        self.amplitudes = np.asarray(self.amplitudes)

    def __repr__(self):
        return (f"FockState(occupations={self.occupations.tolist()}, "
                f"amplitudes={self.amplitudes.tolist()})")

    def __eq__(self, other):
        return isinstance(other, FockState) \
            and np.array_equal(self.occupations, other.occupations) \
            and np.array_equal(self.amplitudes, other.amplitudes)

    @staticmethod
    def vacuum(modes: int) -> FockState:
        """ The loop with no photon. """
        return FockState([[0] * modes], [1.])

    @property
    def photons(self) -> int:
        """ The photon number of the loop. """
        return int(self.occupations[0].sum())

    def normalised(self) -> FockState:
        """ The same state with unit norm. """
        return FockState(
            self.occupations,
            self.amplitudes / np.linalg.norm(self.amplitudes))

    def fingerprint(self, decimals: int = 12) -> tuple:
        """
        A key equal for two states that differ by a global phase, up to
        `decimals` digits.

        >>> FockState([[1]], [1j]).fingerprint() == FockState(
        ...     [[1]], [-1]).fingerprint()
        True
        """
        amplitudes = self.amplitudes[np.abs(self.amplitudes) > 0]
        phase = np.conj(amplitudes[0]) / np.abs(amplitudes[0])
        rounded = np.round(self.amplitudes * phase + 0j, decimals) + 0
        return self.occupations.tobytes(), rounded.tobytes()


def pad(vector: np.ndarray, modes: int, photons: int,
        extra: int = 1) -> np.ndarray:
    """
    A `vector` of the `photons`-photon sector of `modes` modes, with `extra`
    modes in the vacuum appended.

    >>> pad(np.array([1, 2]), 2, 1).tolist()
    [0, 1, 2]
    """
    occupations = sector(modes + extra, photons)
    result = np.zeros(len(occupations), dtype=np.asarray(vector).dtype)
    result[occupations[:, modes:].sum(axis=1) == 0] = vector
    return result


def marginal(vector: np.ndarray, modes: int, photons: int) -> np.ndarray:
    """
    The probability of each photon number of the first mode in a `vector`
    of the `photons`-photon sector of `modes` modes.

    >>> marginal(np.array([0.6, 0, 0.8]), 2, 2).round(2).tolist()
    [0.36, 0.0, 0.64]
    """
    return np.bincount(sector(modes, photons)[:, 0],
                       np.abs(vector) ** 2, photons + 1)


def collapse(vector: np.ndarray, modes: int, photons: int,
             number: int) -> np.ndarray:
    """
    The normalised state of the other modes when the first mode of a
    `vector` of the `photons`-photon sector of `modes` modes holds `number`
    photons, a vector of the `photons - number`-photon sector.

    >>> collapse(np.array([0.6, 0, 0.8]), 2, 2, 0).tolist()
    [1.0]
    """
    rows = vector[sector(modes, photons)[:, 0] == number]
    return rows / np.linalg.norm(rows)


class Source:
    """
    The photons injected into the external inputs of an
    :class:`Interferometer` at a tick: a product state diagonal in the Fock
    basis, drawn independently for each input and tick, with mean `means`.
    Having no phase reference, it is sampled exactly by drawing the photon
    numbers of each tick.

    >>> Coherent((1., 0.)).draw(np.random.default_rng(0))
    (1, 0)
    """
    def __init__(self, means):
        self.means = tuple(float(mean) for mean in means)

    def __len__(self):
        return len(self.means)

    def __repr__(self):
        return f"{type(self).__name__}({self.means})"

    def __eq__(self, other):
        return type(self) is type(other) and self.means == other.means

    def draw(self, rng: np.random.Generator) -> tuple:
        """ The photon numbers injected at one tick. """
        raise NotImplementedError

    def pad(self, modes: int) -> Source:
        """ The same source with `modes` more inputs in the vacuum. """
        return type(self)(self.means + (0, ) * modes)

    def tensor(self, other: Source) -> Source:
        """
        The source of both, `self` on the first inputs: a :class:`Product`
        of sources of different kinds, adjacent ones of the same kind
        merged.

        >>> Fock((1, )) @ Fock((2, ))
        Fock((1, 2))
        >>> Coherent((1., )) @ Fock((1, )) @ Fock((0, ))
        Coherent((1.0,)) @ Fock((1, 0))
        """
        factors = []
        for factor in self.factors + other.factors:
            if factors and type(factors[-1]) is type(factor):
                factors[-1] = type(factor)(factors[-1].means + factor.means)
            elif len(factor):
                factors.append(factor)
        return Product(*factors) if len(factors) > 1 \
            else factors[0] if factors else Fock(())

    @property
    def factors(self) -> tuple:
        """ The sources side by side, of different kinds. """
        return (self, )

    __matmul__ = tensor


class Fock(Source):
    """
    Exactly `photons[a]` photons into input :math:`a` at every tick.

    >>> Fock((1, 0)).draw(None), Fock((1, 0)).means
    ((1, 0), (1.0, 0.0))
    """
    def __init__(self, photons):
        photons = tuple(photons)
        if any(number < 0 or number != int(number) for number in photons):
            raise ValueError(f"Expected photon numbers, got {photons}.")
        self.photons = tuple(int(number) for number in photons)
        super().__init__(self.photons)

    def __repr__(self):
        return f"Fock({self.photons})"

    def draw(self, rng: np.random.Generator) -> tuple:
        return self.photons


class Coherent(Source):
    """
    A coherent state of mean photon number `means[a]` into input :math:`a`,
    with a uniformly random phase at every tick: a Poisson number of
    photons.
    """
    def draw(self, rng: np.random.Generator) -> tuple:
        return tuple(int(number) for number in rng.poisson(self.means))


class Thermal(Source):
    """
    A thermal state of mean photon number `means[a]` into input :math:`a`
    at every tick: :math:`P(n) = \\bar n^n / (1 + \\bar n)^{n + 1}`.
    """
    def draw(self, rng: np.random.Generator) -> tuple:
        return tuple(int(number) - 1 for number in rng.geometric(
            1 / (1 + np.array(self.means))))


class Product(Source):
    """
    Independent sources side by side, the first on the first inputs.

    >>> source = Coherent((1., )) @ Fock((1, ))
    >>> source.draw(np.random.default_rng(0)), source.means
    ((1, 1), (1.0, 1.0))
    """
    def __init__(self, *factors: Source):
        self.parts = factors
        super().__init__(sum((factor.means for factor in factors), ()))

    @property
    def factors(self) -> tuple:
        return self.parts

    def __repr__(self):
        return " @ ".join(map(repr, self.factors))

    def __eq__(self, other):
        return isinstance(other, Product) and self.factors == other.factors

    def draw(self, rng: np.random.Generator) -> tuple:
        return sum((factor.draw(rng) for factor in self.factors), ())

    def pad(self, modes: int) -> Source:
        return self @ Fock((0, ) * modes)


def feeding(diagram, source: Source = None) -> Source:
    """
    The `source` feeding the inputs of `diagram` at every tick, checked
    to have one mode per input, none for a closed diagram.
    """
    if source is None and not diagram.dom:
        return Fock(())
    if source is None or len(source) != len(diagram.dom):
        raise ValueError(
            f"Expected a source of {len(diagram.dom)} modes to feed the "
            f"inputs {diagram.dom}, got {source}.")
    return source


def levels(diagram) -> int:
    """
    The number of internal levels of the photons of a channel `diagram`,
    the length of the internal states of its boxes, zero when they have
    none.

    >>> from discopy.photonic.modes import Create
    >>> levels(Create(1, internal_states=([1, 0], ))), levels(Create(1))
    (2, 0)
    """
    return max([len(states[0]) for box in diagram.boxes
                for inner in getattr(getattr(box, "kraus", None), "boxes", [])
                for states in [getattr(inner, "internal_states", None)]
                if states is not None] + [0])


def complete(isometry: np.ndarray) -> np.ndarray:
    """
    A unitary whose first columns are those of `isometry`, the others
    spanning the orthogonal complement of its range.

    >>> complete(np.array([[0.6], [0.8]])).round(2).tolist()
    [[0.6, -0.8], [0.8, 0.6]]
    """
    isometry = np.asarray(isometry)
    if not np.allclose(
            isometry.conj().T @ isometry, np.eye(isometry.shape[1])):
        raise ValueError("Only passive linear optics can be sampled.")
    _, _, conjugate = np.linalg.svd(isometry.conj().T)
    return np.hstack([isometry, conjugate[isometry.shape[1]:].conj().T])


def normalise(weights) -> np.ndarray:
    """ The probability vector proportional to `weights`. """
    weights = np.asarray(weights, dtype=float)
    return weights / weights.sum()
