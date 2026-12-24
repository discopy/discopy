import numpy as np
import pytest

from discopy.photonic.core import diagram, zw
from discopy.photonic.core.path import Matrix
from discopy.photonic.core.path import (
    basis_vector_from_kets, occupation_numbers)
from discopy.photonic.core.zw import matrix_to_zw
from discopy.photonic.core.truncation import get_max_dim_for_box


def test_no_photons_fit_in_no_modes():
    assert occupation_numbers(0, 0) == [()]
    with pytest.raises(ValueError, match="zero modes"):
        occupation_numbers(1, 0)


@pytest.mark.parametrize("array", [
    [[1, 2j, 3]],
    [[1, 0, 2], [0, 3, 4j]],
    [[1, 0], [2, 3], [0, 4j]],
    [[0, 1], [1, 0]],
])
def test_matrix_to_zw_of_a_rectangular_matrix(array):
    array = np.array(array, dtype=complex)
    assert np.allclose(matrix_to_zw(array).to_path().array, array)


@pytest.mark.parametrize("array", [
    [[1, 0], [0, 0]],
    [[0, 2], [0, 1j]],
    [[1, 1], [0, 0], [1, -1]],
])
def test_matrix_to_zw_keeps_a_zero_row_or_column(array):
    array = np.array(array, dtype=complex)
    rows, cols = array.shape
    diagram = matrix_to_zw(array)
    assert (len(diagram.dom), len(diagram.cod)) == (rows, cols)
    for n_photons in range(3):
        assert np.allclose(
            diagram.to_path().eval(n_photons).array,
            Matrix(array, rows, cols).eval(n_photons).array)


def test_matrix_to_zw_of_a_symbolic_matrix_with_zeros():
    from sympy import Symbol
    x = Symbol("x")
    array = np.array([[x, 0], [2 * x, 1 - x]], dtype=object)
    result = matrix_to_zw(array).lambdify(x)(.5).to_path().array
    assert np.allclose(result, [[.5, 0], [1, .5]])


def test_basis_vector_rejects_negative_indices():
    assert basis_vector_from_kets([1, 2], [2, 3]) == 5
    with pytest.raises(ValueError, match="non-negative"):
        basis_vector_from_kets([-1], [3])


def test_max_dim_counts_only_the_photons_in_the_light_cone():
    create, merge = zw.Create(1, 2, 3), zw.W(2).dagger()
    assert get_max_dim_for_box(0, merge, 1, [], [(0, create)]) == 1 + 2 + 1
    assert get_max_dim_for_box(1, merge, 0, [], [(0, create)]) == 2 + 3 + 1
    assert get_max_dim_for_box(0, merge, 0, [3, 1], []) == 2 * (3 + 1) + 1


def test_a_classical_function_adds_photons():
    from discopy.photonic.core import control
    inc = control.ClassicalFunctionBox(
        lambda x: [x[0] + 1], diagram.Mode(1), diagram.Mode(1))
    array = (zw.Create(1) >> inc).to_tensor().eval().array
    assert np.allclose(array, np.eye(len(array))[2])
