`drawing.optimiser.to_drawing` draws each box between the sides its program
solves for, rather than recentring it on its ports, so that a box wider than
its ports, e.g. for a long label, no longer covers a wire the program kept
clear of it ([next#1241](https://github.com/rel-int/discopy-next/pull/1241)).
