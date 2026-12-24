from math import inf, nan

from pytest import mark, raises

from discopy.rig import (
    Boolean, Complex, Integer, Natural, Real, Rig, Ring, Tropical, Viterbi)


@mark.parametrize("scalar, is_ring", [
    (Boolean, False), (Natural, False), (Tropical, False), (Viterbi, False),
    (Integer, True), (Real, True), (Complex, True)])
def test_strongest_structure(scalar, is_ring):
    assert issubclass(scalar, Rig) and issubclass(scalar, Ring) == is_ring
    one, zero = scalar.id(), scalar.zero()
    assert one * zero == zero == zero * one and one + zero == one
    for x in (zero, one, *map(scalar, scalar.values)):
        assert eval(repr(x), {scalar.__name__: scalar}) == x


def test_tropical_shortest_path():
    # Paths a -> c: directly at cost 7, or through b at cost 2 + 3.
    ab, bc, ac = map(Tropical, (2, 3, 7))
    assert ab * bc + ac == Tropical(5)


@mark.parametrize("scalar, value", [
    (Boolean, 2), (Natural, -1), (Natural, .5), (Tropical, -inf),
    (Tropical, nan), (Viterbi, -1), (Viterbi, 2), (Viterbi, nan),
    (Integer, 1.5), (Integer, "a"), (Real, 1j), (Real, "a"), (Complex, "a")])
def test_values_outside_the_carrier_are_refused(scalar, value):
    with raises((ValueError, TypeError)):
        scalar(value)
