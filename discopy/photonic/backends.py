"""
The result of evaluating a photonic diagram, and the backends that evaluate
it without contracting a tensor network.

:meth:`~discopy.photonic.channel.Diagram.eval` contracts the tensor network of
a :class:`~discopy.photonic.channel.Diagram`, its Kraus map when it is pure and
its doubled diagram otherwise, with the ``contractor`` of
:meth:`tensor.Diagram.eval <discopy.tensor.Diagram.eval>`, Quimb by default.
A backend evaluates a linear optical diagram from its
:class:`~discopy.photonic.core.path.Matrix` instead:
:class:`PermanentBackend` by permanents, and
:class:`~discopy.photonic.perceval.PercevalBackend` by simulation. Either way
the result is an :class:`EvalResult`, which reads amplitudes, density matrices
or classical probability distributions off it.

Classes
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    EvalResult
    StateType
    AbstractBackend
    PermanentBackend

Example
-------
>>> from discopy.matrix import NumPy
>>> from discopy.photonic.modes import Create, BS
>>> diagram = Create(1, 1) >> BS
>>> for result in (diagram.eval(), diagram.eval(contractor=NumPy()),
...                diagram.eval(PermanentBackend())):
...     print(np.round(result.single_prob((2, 0)), 1))
0.5
0.5
0.5

A compressed contraction takes a ``cotengra`` optimiser:

>>> from cotengra import ReusableHyperCompressedOptimizer
>>> optimize = ReusableHyperCompressedOptimizer(max_repeats=32)
>>> result = diagram.eval(optimize=optimize)
>>> np.round(result.single_prob((2, 0)), 1)
np.float64(0.5)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from collections import defaultdict
from enum import Enum
from discopy import tensor as discopy_tensor
import numpy as np
from discopy.hypergraph import Diagram, Ty
from discopy.photonic.core.path import Matrix


ProbDist = dict[tuple[int, ...], float]
Amps = dict[tuple[int, ...], complex]
MEASURED = ("bit", "mode")
""" The wires of a channel, by name, that have one axis in a result. """


class StateType(Enum):
    """
    Enum to represent the type of state represented by the result tensor.
    """
    AMP = "amp"  # pure-state amplitudes
    DM = "dm"  # density matrix
    PROB = "prob"  # classical probability distribution
    SINGLE_PROB = "SINGLE_PROB"  # single |<v|U|w>|^2 probability
    SINGLE_AMP = "SINGLE_AMP"  # single <v|U|w> amplitude


@dataclass(frozen=True)
class EvalResult:
    """
    Class to encapsulate the result of an evaluation of a diagram.
    """
    _tensor: discopy_tensor.Tensor
    output_types: Ty | None
    state_type: StateType

    @property
    def tensor(self) -> discopy_tensor.Tensor:
        """
        Get the resulting tensor.

        Returns:
            tensor.Tensor: The result tensor.
        """
        return self._tensor

    @property
    def density_matrix(self) -> np.ndarray:
        """
        Get the density matrix from the result tensor.

        The density matrix is an array with one axis per wire of the doubled
        output, in the order :meth:`~discopy.photonic.channel.Diagram.double`
        gives them: a quantum wire, i.e. a ``qubit`` or a ``qmode``, has its
        ket axis followed by its bra axis, wire after wire, and a classical
        wire, i.e. a ``bit`` or a ``mode``, has one axis. The density matrix of
        a pure state is computed from its amplitudes in the same layout.

        Returns:
            np.ndarray: The density matrix.

        Example
        -------
        >>> from discopy.photonic.qubits import Ket
        >>> rho = (Ket(0) @ Ket(1)).eval().density_matrix
        >>> rho.shape
        (2, 2, 2, 2)
        >>> assert np.isclose(rho[0, 0, 1, 1], 1)
        """
        if len(self.tensor.dom) != 0:
            raise ValueError(
                "Result tensor must represent a state with no inputs. " +
                f"Current domain: {self.tensor.dom}"
            )
        if self.state_type not in {StateType.AMP, StateType.DM}:
            raise TypeError(
                f"Cannot get density matrix from {self.state_type}."
            )
        if self.state_type is StateType.AMP:
            amplitudes = np.reshape(self.tensor.array, self.tensor.cod.inside)
            n_wires = amplitudes.ndim
            return np.multiply.outer(amplitudes, amplitudes.conj()).transpose(
                [axis for wire in range(n_wires)
                 for axis in (wire, n_wires + wire)])
        return self.tensor.array

    def amplitudes(
        self,
        normalise=True
    ) -> Amps:
        """
        Get the amplitudes from the result tensor.
        Returns:
            dict: A dictionary mapping occupation
        configurations to amplitudes.
        """
        if self.state_type != StateType.AMP:
            raise TypeError(
                f"Cannot get amplitudes from {self.state_type}."
            )
        if len(self.tensor.dom) != 0:
            raise ValueError(
                "Result tensor must represent a state with no inputs. " +
                f"Current domain: {self.tensor.dom}"
            )

        dic = self._convert_array_to_dict(self.tensor.array)
        if normalise:
            return {key: value /
                    np.sqrt(np.sum(np.abs(list(dic.values()))**2))
                    for key, value in dic.items()}
        return dic

    def prob_dist(
        self,
        round_digits: int = None,
        normalise: bool = True
    ) -> ProbDist:
        """
        Get the probability distribution from the result tensor.

        Args:
            round_digits: The number of digits to round to, if any.
            normalise: Whether to divide by the total, e.g. to condition a
              postselected diagram on its success.

        Returns:
            dict: A dictionary mapping occupation
              configurations to probabilities.
        """
        if len(self.tensor.dom) != 0:
            raise ValueError(
                "Result tensor must represent a state with no inputs. " +
                f"Current domain: {self.tensor.dom}"
            )
        if self.state_type is StateType.AMP:
            values = self._prob_dist_pure()
        elif self.state_type is StateType.DM:
            values = self._prob_dist_mixed()
        elif self.state_type is StateType.PROB:
            values = self._convert_array_to_dict(
                self.tensor.array
            )
        else:
            raise ValueError(
                f"Unsupported state_type type: {self.state_type}. " +
                "Must be StateType.AMP, StateType.DM, " +
                "or StateType.PROB."
            )

        if normalise and not np.allclose(
            np.sum(list(values.values())), 1, atol=1e-12
        ):
            total = float(np.sum(list(values.values())))
            if total == 0:
                raise ValueError("The probability distribution sums to zero.")

            prob = {k: v / total for k, v in values.items()}
        else:
            prob = values

        if round_digits is None:
            return prob
        return {k: round(v, round_digits) for k, v in prob.items()}

    def single_prob(self, occupation: tuple) -> float:
        """
        Get the probability of a specific occupation configuration.

        Args:
            occupation: The occupation configuration to query.

        Returns:
            float: The probability of the specified occupation configuration.
        """
        if self.state_type == StateType.SINGLE_PROB:
            return float(self.tensor.array)

        prob_dist = self.prob_dist()
        return prob_dist.get(occupation, 0.0)

    def single_amplitude(self, occupation: tuple) -> complex:
        """
        Get the amplitude of a specific occupation configuration.

        Args:
            occupation: The occupation configuration to query.

        Returns:
            complex: The amplitude of the specified occupation configuration.
        """
        if self.state_type == StateType.SINGLE_AMP:
            return complex(self.tensor.array)

        dic = self.amplitudes(normalise=False)
        return dic.get(occupation, 0.0)

    def _convert_array_to_dict(
            self,
            array: np.ndarray) -> dict:
        """
        Return a dict that maps multi-indices - values for all non-zero
        entries of an array.
        """

        nz_flat = np.flatnonzero(array)
        if nz_flat.size == 0:
            return {}
        if array.ndim == 0:
            return {(): array[()]}

        nz_vals = array.flat[nz_flat]
        nz_multi = np.vstack(np.unravel_index(nz_flat, array.shape)).T

        return {tuple(idx): val for idx, val in zip(nz_multi, nz_vals)}

    def _prob_dist_pure(self) -> ProbDist:
        """
        Get the probability distribution for a pure state.

        Returns:
            dict: A dictionary mapping occupation
            configurations to probabilities.
        """

        values = self._convert_array_to_dict(
            self.tensor.array
        )

        return {k: abs(v) ** 2 for k, v in values.items()}

    def _prob_dist_mixed(self) -> ProbDist:
        """
        Get the probability distribution from a mixed state.
        This method computes the probability distribution by aggregating
        occupation configurations based on the output types of the tensor.

        Assumes the output types are empty or contain at least one 'bit' or
        'mode'. These will be treated as measured registers while 'qubit'
        and 'qmode' are treated as unmeasured and traced out.

        Args:
            round_digits: Optional number of
            digits to round the probabilities.
        Returns:
            dict: A dictionary mapping
            occupation configurations to probabilities.
        """

        if self.output_types and not any(
                str(t) in MEASURED for t in self.output_types):
            raise ValueError(
                "Output types must contain at least one 'bit' or 'mode'." +
                "These will be treated as measured registers. " +
                f"Current output types: {self.output_types}"
            )

        values = self._convert_array_to_dict(self.tensor.array)
        mask_flat = [m for t in self.output_types
                     for m in ([1] if str(t) in MEASURED
                               else [0, 0])]

        probs = defaultdict(float)
        all_measured = set()

        for key, amp in values.items():
            occ_measured = tuple(i for i, m in zip(key, mask_flat) if m)
            all_measured.add(occ_measured)

            occs_unmeasured = tuple(i for i, m in
                                    zip(key, mask_flat) if not m)
            if all(occs_unmeasured[i] == occs_unmeasured[i + 1]
                   for i in range(0, len(occs_unmeasured) - 1, 2)):

                val = float(np.real_if_close(amp))
                if val < 0 and abs(val) < 1e-12:
                    val = 0.0
                probs[occ_measured] += val

        for occ in all_measured:
            probs.setdefault(occ, 0.0)

        return probs


# pylint: disable=too-few-public-methods
class AbstractBackend(ABC):
    """
    Abstract base class for backend implementations.
    All backends must implement the `eval` method.
    """

    def _get_matrix(
        self,
        diagram: Diagram
    ) -> Matrix:
        """
        Get the matrix representation of the diagram.

        Args:
            diagram (Diagram): The diagram to convert.

        Returns:
            np.ndarray: The matrix representation of the diagram.
        """
        try:
            return diagram.to_path()
        except NotImplementedError as error:
            raise NotImplementedError(
                "The diagram cannot be converted to a matrix. " +
                "It is not linear optical."
            ) from error

    @abstractmethod
    def eval(self, diagram: Diagram, **extra: Any) -> EvalResult:
        """
        Evaluate the backend with the given arguments.

        Args:
            diagram (Diagram): The diagram to evaluate.
            **extra: Additional arguments for the evaluation.
        Returns:
            The result of the evaluation.
        """


class PermanentBackend(AbstractBackend):
    """
    Backend implementation using photonic' Path module to compute matrix
    permanents.
    """

    def eval(
        self,
        diagram: Diagram,
        **extra: Any
    ):
        """
        Evaluate the diagram using the Permanent/Path backend.
        Works only for LO circuits.

        Args:
            diagram (Diagram): The diagram to evaluate.
            **extra: Additional arguments for the evaluation,
            including 'n_photons' for photonic.core.path.Matrix.eval.
        """

        n_photons = extra.get(
            "n_photons",
            0
        )

        def check_creations(matrix):
            if (
                len(matrix.creations) == 0 and
                n_photons == 0
            ):
                raise ValueError(
                    "The diagram does not include any photon creations. " +
                    "n_photons must be greater than 0."
                )

        terms = diagram.terms if hasattr(diagram, "terms") else (diagram, )
        dom = (n_photons + 1, ) * len(diagram.dom)
        arrays = []
        for term in terms:
            matrix = self._get_matrix(term)
            check_creations(matrix)
            n_out = n_photons - sum(matrix.selections) + sum(matrix.creations)
            cod = (n_out + 1, ) * len(diagram.cod)
            arrays.append(np.reshape(matrix.eval(
                n_photons=n_photons, as_tensor=True).array, dom + cod))
        shape = tuple(map(max, zip(*(array.shape for array in arrays))))
        result = np.zeros(shape, dtype=complex)
        for array in arrays:
            result[tuple(map(slice, array.shape))] += array

        return EvalResult(
            discopy_tensor.Box(
                "Result",
                discopy_tensor.Dim(*dom),
                discopy_tensor.Dim(*shape[len(dom):]),
                result
            ),
            output_types=diagram.cod,
            state_type=StateType.AMP
        )
