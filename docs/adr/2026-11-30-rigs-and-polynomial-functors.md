# Rigs, rig categories and polynomial functors

## Context

[#740](https://github.com/rel-int/discopy-next/pull/740) adds `neural.datatype` and
`neural.machine`, which import no tensor framework: a `Datatype` is a polynomial endofunctor
given as a list of constructor boxes, its terms are the free monad on it, and an `Algebra` is a
dict of images. They have to be written that way because the library has no ⊕ on objects. The
laws of one already exist on `main`, in `neural.network.Dims`, the free rig on shapes:
`product_unitality`, `product_associativity`, `absorption` and `distributivity_right` hold on
the nose, and `distributivity_left` holds up to a permutation of the legs.
`matrix.Matrix` asks its dtype to be a rig in its docstring alone.

The library also implements several rig categories as two classes, one for each product:
`python.additive` and `python.multiplicative`, `kleisli.additive` and `kleisli.multiplicative`,
and `matrix.Matrix` (direct sum) beside `tensor.Tensor` (Kronecker product), which subclasses
it and changes what `tensor` means.

daydream6728 asked on 2026-11-30 to extract rigs, rings, rig and ring categories, polynomial
and analytic functors into the library and to re-express `neural.datatype` with them. On the
same day, the sums of arrows were ruled out of scope: "don't call it EDiagram, that would be
lattice enrichment, not CMon-enrichment, which is what Sum is currently. this is a job for
another day". daydream6728 then ruled that a rig category is given by its two monoidal
categories, each with a single product, combined a posteriori, and that their sharing is stated
by type annotations, and that the module of scalars is `discopy.scalar`, defining "the
strongest implemented algebraic structures for each scalar type". toumix ruled on 2026-12-10
that `discopy.scalar` is `discopy.rig` and its class `Scalar` is `Rig`, and that `Rig` and `Ring`
are not abstract classes: they move out of `abc` with `CMonCategory`, which serves them alone,
so that `discopy.rig.Rig` is the one class of rigs. A sum of arrows had crept
into the plan, because a one-object CMon-enriched category and a discrete rig category are both
a rig; daydream6728 asked to tell enrichment and bimonoidal structure apart, with an `oplus`
method, and toumix proposed "the pipe symbol | as oplus and keep + for enrichment, the two are
related in that you can get commutative monoid enrichment from any biproduct with f + g given by
copy >> (f | g) >> merge". The plan is
[Plan: rigs, rig categories and polynomial functors](https://ampcode.com/artifacts/plan-rigs-rig-categories-and-polynomial-functors-out-of-pr-7-7255a542-3821-4190-8ccb-a6fc03f81124).

## Decision

- `discopy.rig` defines `CMonCategory`, whose homs are commutative monoids under the existing
  `+` and `zero`. `Rig` is its one-object case, as `abc.Group` is the one-object
  `abc.Groupoid`: `Rig(CMonCategory, abc.Monoid)`, and `Ring(Rig)` adds negatives. There is no
  Ab-enriched class of many objects: the name reads as an abelian category, and no category
  here needs negatives yet (toumix, 2026-11-30). `Rig` and `Ring` are concrete, an element
  wrapping a Python value with the operations its class gives, and every rig of scalars
  subclasses one of them: there is no abstract `abc.Rig` beside them (toumix, 2026-12-10).
  `discopy.lean` compiles the three after the classes of `abc`.
- A rig category is a symmetric category whose tensor `@` is the sum ⊕, also written `|`, with
  a second product `otimes` that distributes over it (daydream6728, 2026-12-02, superseding the
  two primitive views ruled on 2026-11-30):

  ```python
  class RigCategory[C0, C1](SymmetricCategory[C0, C1]):
      @abstractmethod
      def otimes(self, *others: C1) -> C1: ...

      @classmethod
      def additive(cls) -> type[SymmetricCategory[C0, C1]]: ...      # cls itself

      @classmethod
      def multiplicative(cls) -> type[MonoidalCategory[C0, C1]]: ...  # derived
  ```

  The two views are derived from the full definition rather than given: `additive()` is the
  class itself, and `multiplicative()` a subclass made once whose `tensor` is `otimes`. An arrow
  moves between them by its class, `view`. The shared `C0` and `C1` remain the whole of the
  sharing condition.
- ⊕ is the default product. Laplaza asks ⊕ alone to be symmetric, and ⊗ need not even be
  bifunctorial, so `RigCategory` extends `SymmetricCategory` and the laws `abc` already states
  check its sum. Its objects are sums of products, which their own `@` adds, so `Tensor[A, B]`
  is their sum in every law. The rig categories to come keep their `@`: `finset.Function`,
  `Matrix`, `Dims` and `Network` already compute ⊕ with it. Those whose `@` is ⊗,
  `hopf.Representation`, `quantum.channel.Channel` and the multiplicative halves of `python` and
  `kleisli`, change it when they are made rig categories, and `Tensor`, on `Dim`, stays outside.
- The rules and laws of `RigCategory` are typed with `discopy.testable`: `otimes` by the rule
  `times`, `Hom[C1, A, B] × Hom[C1, C, D] → Hom[C1, Times[C1, A, C], Times[C1, B, D]]`, the left
  distributor by `distribute`, and the laws of the product (`times_associativity`,
  `times_unitality` with its unit `one()`, `times_identity`), the strict right distributivity,
  the naturality of the left distributor and the annihilation by the zero. `Times` reads the
  product of objects off `otimes`. The multiplicative view is not enrolled on its own, as its
  tensor of objects is not `@`: the laws of the product on the class stand for it. It is only
  monoidal: the structure it inherits beyond that, e.g. the symmetry and the merge of `Function`,
  is that of the sum, so it raises `NotImplementedError` there.
- The first instance is `python.finset.Function`, the skeleton of finite sets, with the
  disjoint union as `@` and the cartesian product as `otimes`. `finset.Permutation` is a rig
  category in the same way, and inherits both: since #868 a function reads its list forwards, as
  a permutation always did, so the two agree (#865).
- The product is only required to be associative and unital: `abc` reads a monoidal product as
  strict premonoidal unless it declares `bifunctoriality`. This admits rig categories whose ⊗ fails to interchange,
  `Network` among them.
- An object is kept as a sum of products in normal form. The right distributor
  \((x \oplus y) \otimes z \to x \otimes z \oplus y \otimes z\) is an identity. The left
  distributor is a permutation, the `Distributor` generator, as on `Dims`. The axioms of `Dims`
  move up to `RigCategory`, together with the annihilators, the naturality of the distributors
  and the Laplaza conditions that a strategy can draw.
- There is no `RingCategory`: the term has no standard definition (toumix, 2026-11-30), and its
  only examples, Mat(R) and `Tensor`, are rig categories whose additive view is a biproduct and
  whose homs are abelian groups.
- Enrichment and bimonoidal structure are two operations with two names. `+` and
  `zero(dom, cod)` are the enrichment: they act on the parallel arrows of one hom, and live on
  `CMonCategory`, with `-` only on the one-object `Ring`. `oplus`, written `|`, is the bimonoidal structure: it acts on objects and on
  arrows, its unit is `oplus()` with no argument, and it lives on `RigCategory` as the `tensor`
  of its `additive()` view. ⊕ is never written `+` and a sum of arrows is never written `|`.
  They meet in a biproduct alone, where `f + g == copy >> (f | g) >> merge`, `sum_biproduct`.
- Formal sums, `cat.Sum` and its subclasses, are enrichment and stay out of this decision:
  `cat.Arrow` is not enrolled as a `CMonCategory`, and making its sum commutative is left to the
  work that unifies sums. So is `Matrix`, whose subclass of path matrices adds formally
  (daydream6728, 2026-12-02): only the scalars are `CMonCategory`s for now.
- `oplus` and `|` exist only on a `RigCategory`, as its `tensor`. An operation that is ⊕ under
  another name, e.g. `hopf.Representation.direct_sum`, becomes it when its class is made a rig
  category, in the merges below. `quantum.channel.CQ.__add__`, an alias of the
  tensor of objects written `+`, is removed.
- `discopy.rig` gives each scalar type the strongest structure it implements: the booleans
  under ∨ and ∧, the natural numbers and the tropical and Viterbi semirings are `Rig`s, the
  integers and complex numbers are `Ring`s, and floats are one up to rounding, which the laws
  avoid by drawing small integers. A field is not a class of DisCoPy, so no
  scalar is one until it is.
- Polynomial and analytic functors are a later phase, kept out of the pull request that brings
  in `RigCategory` (daydream6728, 2026-12-02) and written then to the theory rather than to the
  shape of #740. They will live in `discopy.polynomial`, which imports `monoidal` and
  `group` and never `neural`. A polynomial has natural-number exponents, as in
  Joyal's species, not Spivak's exponentials. An analytic functor is a polynomial with a
  subgroup of the symmetric group on each exponent. Of the products of species, the sum is
  their `oplus` and the Cauchy product their `tensor`, the two that evaluate pointwise, so that
  they form a rig category; substitution is `compose`, a monoidal product of its own whose
  monoids are operads; the Hadamard product is a method; functor composition is left out.
- What #740 puts in `neural` that is not neural moves out: the tied folds and the lax algebras
  to `para`, coalgebras to `polynomial`, and `ToStream` to `stream`.

## Consequences

The rig categories in the tree merge as follows, each in a pull request of its own:

- **Matrices.** `Matrix` on `Nat` is Mat(R), strict on objects: n ⊕ m = n + m, n ⊗ m = n·m.
  `Matrix` keeps its `@`, the direct sum, and its `otimes` on `Nat` takes the Kronecker code of
  `Tensor.tensor`, which then calls it. `Tensor` keeps its `Dim` objects and stays a
  monoidal category of its own, not a view: a sum of `Dim`s is not a `Dim`.
- **Networks.** `Network` on `Dims` is a rig category with a premonoidal ⊗. Its additive view
  is `Network` as it stands. Its multiplicative view whiskers by batching: `Dims(n) * f` runs `f`
  on a leading axis of size `n`, as a network already does on a batch, and `f * Dims(n)` on a
  trailing one. Whiskering is functorial, but the two whiskerings commute only when one of the
  maps is linear, so `bifunctoriality` is declared failing and linear boxes are central. The
  view needs a batching box, which `Network` lacks today.
- **Python functions.** `python.additive` and `python.multiplicative` become the two views of
  one `python.Function` on sums of products. Its values are `(tag, row)`: an additive value
  `(obj, tag)` is `(tag, (obj, ))`, and a multiplicative row `xs` is `(0, xs)`. Every function
  is called as `f(*row, tag=0)`, so a multiplicative function is called as before, and an
  additive one passes its tag by keyword. The merge saves lines in four places:
  - **Plumbing.** Every structural map of either view rearranges a value without looking at it.
    It sends summand \(i\) to \(\varphi(i)\) and reads its row through \(\psi_i\), where
    \(\varphi\) and each \(\psi_i\) are `finset.Function`s. One classmethod, `reindex(phi, psi)`,
    gives the swap, the permutation and the twist of both views, the copy and the discard of ⊗,
    the merge and the noise of ⊕, and the distributors. Its inverse is the reindexing by the
    inverse bijections, so `is_swap_of` goes.
  - **`arguments`.** It is the values of each summand's row, for each tag, written once.
  - **`__call__`.** Its type checking is written once.
  - **The `len(...) == 1` special cases.** These are scattered through both classes today, and
    they move to the boundary of `__call__`.

  The products differ, so each view keeps its own `tensor` and `trace`. ⊕ dispatches on the tag
  and iterates on it, and ⊗ splits the row and takes a fixed point. The exponentials `ev`,
  `curry` and `fix` stay on ⊗. This category is distributive and not a biproduct, so it has no
  `+`.
- **Kleisli channels.** The same merge for `kleisli.additive` and `kleisli.multiplicative`. The
  `Row` and `Tagged` encodings, with their `pack` and `unpack_value`, become the one `(tag, row)`
  encoding. Every structural channel is the unit of the monad after a python `reindex`, so
  `swap`, `merge`, `copy` and `discard` are written once, in python. Each view keeps its own
  `tensor`, `trace` and condition on the monad: commutative for ⊗, Elgot for the trace of ⊕.
- **Representations.** `hopf.Representation` has `tensor` and `direct_sum` on objects. With a
  direct sum of `Intertwiner`s on arrows, Rep(H) is a rig category, and `direct_sum` becomes the
  `oplus` of its additive view.
- **Rigs elsewhere.** The `Powerset`, `Subdistribution` and a new `Bag` monad are one
  `Monad.free_module(rig)`. `csp.Language` over `bool` and over `int` is one language over a rig.
  The sum-product of `neural.propagation` is the generalised distributive law over a rig.
  `hopf.GroupAlgebra` is the group ring R[G].
- **Polynomials elsewhere.** `lambek.cfg`'s `Operad`, `Tree` and `Algebra` are a multivariate
  polynomial, its free monad and its folds. `neural.datatype` and `neural.machine` become
  algebras and coalgebras of a polynomial, and `neural.signature`'s orbits are analytic
  monomials.

Beyond the merges:

- Apart from the removal of `CQ.__add__`, every slice is an addition that can go upstream on its
  own.
- `Dims` keeps its `*` and its `@` and loses its five axioms to `abc`.
- A sum of arrows in a biproduct runs every term. Branching on data needs a distributive
  category such as `python`.
- Laplaza's coherence conditions are too many to state as axioms. Those that are not axioms are
  cited in the docs.
- The left distributor of `RigCategory` is a classmethod, as `swap` is, until
  [#763](https://github.com/rel-int/discopy-next/pull/763) declares factories once with the rule
  they conclude, its `Generator`s, which it then becomes.

## Status

Accepted, 2026-11-30, revised 2026-12-02 and 2026-12-10.
[next#815](https://github.com/rel-int/discopy-next/pull/815) carries out its first slice,
`CMonCategory`, the scalars and `RigCategory` on finite sets; the later ones are the steps of the plan's roadmap, one per merge above.
