Terms of dataflow diagrams: `X.gfix(lambda x: e)` defines a stream by its next value from
its values so far `x : X.d`, `X.fix(lambda x: e)` is the traced fixpoint of `x : X` with no
stream, `fby(first, rest)` is followed-by, and a constant has the `head` and `tail` of its box,
so that Fibonacci is `X.gfix(lambda x: fby(zero, plus.d(fby(one.d, wait(x)), x)))`.
