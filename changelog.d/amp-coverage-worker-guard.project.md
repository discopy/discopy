An xdist worker saves its coverage as its session ends, not at its exit,
which the controller cuts short after ten seconds: a worker slow to shut
down lost its data and `build`'s Coverage step read 90% or 37%
([next#655](https://github.com/rel-int/discopy-next/issues/655)).
