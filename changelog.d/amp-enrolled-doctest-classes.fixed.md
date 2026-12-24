`Testable.enrolled` leaves out a class its module does not reach by its qualified name, e.g. one
defined in a doctest, so that the property matrix no longer depends on which doctests ran first
([next#1279](https://github.com/rel-int/discopy-next/pull/1279)).
