A compact swap is a ribbon braid again, and a symmetric closed feedback swap
is a balanced closed feedback braid: every swap puts the braid, down to its
`left` and `right`, before the box in its method resolution order, so the
two hierarchies linearise together. Every method a swap looks up resolves
to the class it did before; a `super()` call from inside one now goes
through the braid before the box
([next#775](https://github.com/rel-int/discopy-next/issues/775)).
