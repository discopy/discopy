# Terms are not diagrams

## Context

Every level of the hierarchy has terms: the kappa terms below `closed`
([#658](https://github.com/rel-int/discopy-next/pull/658)), the lambda terms of `closed.monoidal`
and `closed.markov`, and the relational machine terms of `frobenius`
([#734](https://github.com/rel-int/discopy-next/pull/734)). The lambda terms subclass `Box`, so a
term is also a diagram and `t >> u` composes it as one. The relational machine calculus has a
sequence of its own, which agrees with the composition of diagrams only when the stacks match at
every location and the terms share no free variable: two readings of one operator. Alexis ruled,
on 2026-12-01:

> any good reason why we should keep Term a subclass of Box? at first it was mostly so that we
> could keep a single Functor class acting on both, but that's also possible with separate
> hierarchies

> the main use case would be the other way around: a functor that sends a constant to a diagram

> for Kappa vs Abstraction maybe they are useful to keep separate if we give them two separate
> translations to diagram? Kappa over X goes to a diagram with dom X and cod Y while Abstraction
> gives empty dom and cod X >> Y? In that case we'd better rename Abstraction to Lambda

> yes I think it would be best to have only one reading for this, kappa only as the outermost
> abstraction otherwise we have to deal with the lambda/kappa ambiguity right?

> of course let should be its own node, and it should be introduced for monoidal not cat, cat
> only has kappa of a single variable in the most boring way X(lambda x: f(g(h(x)))

> a separate binding for trace makes a lot of sense, let's implement that! then we can desugar it
> to pop then push

> yes let's add the variable names and also draw them as wire labels eg 'x: X' for a variable x
> of type X

> also location should show on the wire label eg x: X @ loc

then, since `@` is the tensor, he spelled it `x: X at a`, as `Value.at('a')` pushes on `a`.

and earlier the same day, for the terms of `frobenius`: "let's keep as much sugar as possible and
only desugar explicitly". The ruling of 2026-11-20 stands: there is no `kappa` method, a type
applied to a Python function is the abstraction.

On 2026-12-02, asked whether a functor on terms should have a map of its own, he ruled:

> we don't need two separate mappings, functor is enough for both term and diagram, especially
> cause they share types already

and, for the lexicons of `lambek.abstract` written `{x("a"): y("b")}`, chose that a functor take
a constant as a key and keep its box, rather than every lexicon writing `x("a").box`. Asked
what the identity functor does to a lambda term, he ruled:

> when the codomain has terms then terms get mapped to terms and that's the case for the identity
> functor

## Decision

- Terms and diagrams are two hierarchies: no term is a `Box`, `>>` and `<<` on terms are never
  the composition of diagrams, and `t >> u` is `u << t` at every level. A term evaluates to a
  diagram by a functor that sends each constant to a diagram; a functor sends a term to a term
  only when its codomain declares a term factory.
- One `Functor`, with one `ob_map` and one `ar_map` keyed by boxes, maps diagrams and terms
  alike: a constant stands for its box, a state of its type, and maps to `ar_map[c.box]`, its type
  through the same `ob_map`. A constant given as a key of `ar_map` is stored as its box when the
  functor is built, so that a lexicon is still written `{x("a"): y("b")}`, and every lookup is by
  box: nothing is keyed by a constant. The identity functor sends a term to itself; a constant
  with no image in a mapping still raises a `KeyError`.
- `A(lambda x: e)` is a `Kappa` when it is the outermost abstraction of a term, of domain `A`.
  Anywhere else it is a `Lambda` from `closed` up, which curries `x` into a codomain `A >> B` and
  keeps the free variables of the term around it in its domain, and it
  is refused below `closed`, which has no exponential. `Abstraction` is renamed `Lambda`.
  toumix restated it on 2026-12-02: "any outtermost binding is a Kappa, everything else is
  Lambda so that in closed X(lambda x: x) now returns the identity rather than the currying of
  the identity which is Ty()(lambda: X(lambda x: x))". A term former turns a kappa it is given
  into the lambda of the same variable and body (`Kappa.nested`), so a lambda outside any term
  is written, and printed, under the kappa of no variable `Ty()(lambda: ...)`. A kappa keeps its
  variable in its domain, so that its domain is that of its diagram, and stays outermost under
  `normal_form`. The image of a constant, or of a box with no input, is a value, so a lexicon
  that writes it as a kappa is read as the lambda it is inside a term.
- `cat` has the kappa of one variable around a sequence of applications and nothing else, so
  that its terms are in normal form. `Let` is a node of its own from `monoidal` up, and beta
  reduction is the inlining of a `let`. Below `closed`, a kappa of no variable over a body with a
  stack is refused.
- `U.trace(lambda w: e)` is a `TraceTerm` from `traced` and `feedback` up: it binds `w : U` in
  `e`, or `w : U.delay()` for a feedback with a delay, and feeds the last `U` outputs of `e` back
  into it, the letrec of Hasegawa, "Recursion from cyclic sharing" (1997), so that
  `x(lambda a: u.trace(lambda w: f(a, w)))` evaluates to `f.trace()`. Each of those levels writes
  its `TraceTerm` by hand on top of the terms it generates; in `frobenius` a `TraceTerm` is sugar,
  which `desugar()` compiles to a pop of the outputs fed back into `w`, then a push. toumix named
  it on 2026-12-02: "letrec isn't the right name because it only makes sense for markov, not
  monoidal traced. Trace is already taken for the diagram, so let's say TraceTerm".
- A wire of the diagram of a term carries the name of its variable when it needs a binding: an
  input of the kappa, or an output of a `let` that cannot be inlined, e.g. one of a box with two
  outputs. A wire inside a tree, the output of a box of one output used once as an argument,
  carries none and reads as a nested application: in
  `X(lambda x: let(k(x), lambda y, w: h(f(y), w)))` the wires are `x: X`, `y: Y` and `w: Y`, and
  the output of `f` is a bare `Z`. Types are upper case and variables lower case. The name is
  data on the wire, not a `Colour`, which sits between wires, and a drawing labels the wire
  `x: X`, or `x: X at a` on a location `a` other than the default, the data of
  [#839](https://github.com/rel-int/discopy-next/issues/839). Alpha equivalence is renaming wires.
- Reading a diagram back gives the canonical form of its term,
  `t.eval().to_term() == t.closure().canonical_form()`, up to interchange in `monoidal`. `canonical_form`
  rewrites lets and nothing else: it inlines a `let` whose expression has one output used once,
  and moves a `let` nested on the left to the right. It never reduces a lambda, so it terminates
  where `normal_form` need not, from `closed` up. `to_term` inlines every tree and nests its lets
  on the right.
- `Application(func, args)` is the one node for applying a term, a box applied to values
  included, and a sugar such as `Kappa` or `Let` stays a node until `desugar()` compiles it.
- The law that relates the two compositions is a law of evaluation: `(t >> u).eval()` is
  `t.eval() >> u.eval()` when the codomain of `t` is the domain of `u` and they share no free
  variable.

## Consequences

- The lambda terms of `closed` lose the methods of `Box`: a term drawn or composed as a diagram
  is evaluated first, and `Functor` gains a branch on terms at every level, `cat` up.
- A kappa printed below `closed` reads as the same term above it, but an inner abstraction does
  not: from `closed` up it is a lambda, which evaluates to the same diagram up to currying. This
  narrows the ruling of 2026-11-25 that `A(lambda x: e)` means a lambda abstraction to the
  abstractions that are not outermost.
- A left- and a right-nested `let` evaluate to the same diagram on the nose, by associativity;
  two independent lets swapped are equal only up to interchange in `monoidal`, which is why the
  reading law holds up to it there.
- The kappas that bind variables behind the stack (`Kappa.front`, a `head` of `None`) and the
  redexes of `cat` (`let`, `Application.contractible`) go, with the tests of them; `lambek`,
  `kleisli` and the notebooks that use `Abstraction` or a term as a box are updated, and
  `Abstraction` keeps no alias, as toumix ruled on 2026-12-02: "let's move fast and break things,
  it takes a single prompt for anyone to update with the new syntax so breaking changes are not a
  big deal".
- No method compiles a term of one level into another, e.g. no `to_frobenius`: a functor does.
- The property matrix states the equations of this record as laws of the terms: `reading` at
  every level from `cat` up, and from `closed` up `eval_functoriality`, a term evaluated by a
  functor is the image of its diagram, and `kappa_currying`, the lambda of a term is the currying
  of its kappa.

## Status

Accepted, 2026-12-01, carried out by
[#837](https://github.com/rel-int/discopy-next/pull/837), then
[#734](https://github.com/rel-int/discopy-next/pull/734) and
[#833](https://github.com/rel-int/discopy-next/pull/833).
