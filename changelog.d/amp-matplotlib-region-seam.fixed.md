A Matplotlib drawing strokes each region cell with a hairline in its own
colour, as the TikZ backend does, so that two cells meeting edge to edge leave
no seam in a browser rendering the SVG, which antialiases each cell whatever
`antialiased=False` says ([next#969](https://github.com/rel-int/discopy-next/issues/969)).
