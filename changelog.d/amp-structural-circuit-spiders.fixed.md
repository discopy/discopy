The rotation of a `Measure` or an `Encode` whose boundary is no palindrome,
e.g. a `Measure` with `override_bits` or an `Encode` with `reset_bits`, and
that of a classical gate with an arbitrary array and more than one wire on a
side reverse their wires, while `Copy` and `Match`, symmetric in their wires,
rotate as before; `tensor.Diagram.to_tn` reads the dimension of a spider on a
circuit type ([next#987](https://github.com/rel-int/discopy-next/pull/987)).
