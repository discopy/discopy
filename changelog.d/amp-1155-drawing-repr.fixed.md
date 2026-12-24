`eval(repr(drawing))` reads back a `string.Diagram` that draws as the drawing, e.g.
that of a plain box, a conjugate, a transpose or a frame: a box read back is
given its drawing attributes at their default, `frame_corner` and `frame_name`
among them, and the repr of a `monoidal.Wire` carries its drawing flags, e.g.
`frame_boundary`, as keyword arguments, the flags `config.WIRE_DRAWING_FLAGS`
([next#1240](https://github.com/rel-int/discopy-next/pull/1240)).
