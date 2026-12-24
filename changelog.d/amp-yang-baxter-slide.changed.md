`braided.Crossing.frame` slides a diagram through a bundle of wires for
the ordinary braiding and its inverse. A diagram with inputs and outputs
turns towards its direction of travel, with `config.BRAID_TILT` now
capping the turn at π/6 radians by default instead of .2. The spring model of a
single box remains available as `Crossing.simulation`
([next#1230](https://github.com/rel-int/discopy-next/pull/1230)).
