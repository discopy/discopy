`feedback.cat.Box.from_args` delays the boundary of a bubble given a
`time_step`, as `feedback.Box.from_args` does, so `g.bubble(time_step=1)`
is `g.bubble().delay()` rather than a box at time step one on the
undelayed boundary ([next#779](https://github.com/rel-int/discopy-next/issues/779)).
