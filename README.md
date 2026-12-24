<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rel-int/discopy-next/486b934191f3736c693bca92ac606a4b9b359777/docs/_static/ribbon/snake-on-black.svg"><img alt="Snake equation: both ribbon bends give the same half turn" width="60%" src="https://raw.githubusercontent.com/rel-int/discopy-next/486b934191f3736c693bca92ac606a4b9b359777/docs/_static/ribbon/snake-on-white.svg"></picture>

# DisCoPy

[![build](https://github.com/discopy/discopy/actions/workflows/build.yml/badge.svg)](https://github.com/discopy/discopy/actions/workflows/build.yml)
[![readthedocs](https://readthedocs.org/projects/discopy/badge/?version=main)](https://docs.discopy.org/)
[![PyPI version](https://badge.fury.io/py/discopy.svg)](https://badge.fury.io/py/discopy)
[![DOI: 10.4204/EPTCS.333.13](http://img.shields.io/badge/DOI-10.4204/EPTCS.333.13-brightgreen.svg)](https://doi.org/10.4204/EPTCS.333.13)

DisCoPy is a Python toolkit for computing with [string diagrams](https://en.wikipedia.org/wiki/String_diagram).

* **Organisation:** <https://discopy.org>
* **Documentation:** <https://docs.discopy.org>
* **Source code:** <https://github.com/discopy/discopy>
* **Paper (for applied category theorists):** <https://doi.org/10.4204/EPTCS.333.13>
* **Paper (for quantum computer scientists):** <https://arxiv.org/abs/2205.05190>

## Features

* abstract base classes for `Category`, `MonoidalCategory` and their subclasses as classified in Selinger's [Survey of graphical languages for monoidal categories (2009)](https://arxiv.org/abs/0908.3347)
* a property-testing framework, [`discopy.testable`](https://docs.discopy.org/en/main/_api/discopy.testable.html), where each law is stated once as an `Axiom` on an abstract base class and checked with [Hypothesis](https://hypothesis.readthedocs.io) on every category that implements it
* a `Diagram` data structure for string diagrams in any (pre)monoidal category with methods for diagram composition, drawing, rewriting and `Functor` evaluation into:
  - `Function`, i.e. wires as types and boxes as functions with either disjoint union (`python.additive`) or tuples (`python.multiplicative`)
  - `Tensor`, i.e. wires as dimensions and boxes as arrays from [NumPy](https://numpy.org), [PyTorch](https://pytorch.org/), [TensorFlow](https://www.tensorflow.org/) and [JAX](https://github.com/google/jax), contracted with the backend `einsum`, [opt_einsum](https://optimized-einsum.readthedocs.io/en/stable/) or [Quimb](https://quimb.readthedocs.io/en/latest) with [cotengra](https://cotengra.readthedocs.io/en/latest/) path optimizers
  - `Matrix`, i.e. wires as natural numbers and boxes as matrices, with the direct sum as monoidal product
* an implementation of formal grammars ([Thue](https://en.wikipedia.org/wiki/Semi-Thue_system), [context-free](https://en.wikipedia.org/wiki/Context-free_grammar), [categorial](https://en.wikipedia.org/wiki/Categorial_grammar), [abstract categorial](https://aclanthology.org/P01-1033/), [pregroup](https://en.wikipedia.org/wiki/Pregroup_grammar) or [dependency](https://en.wikipedia.org/wiki/Dependency_grammar)) with interfaces to [depccg](https://github.com/masashi-y/depccg), [spaCy](https://spacy.io/) and [NLTK](https://www.nltk.org/)
* a `ProofNet` data structure for parses as axiom linkings, read back to lambda terms and decoded from the scores of a neural parser trained with [PyTorch](https://pytorch.org/)
* an implementation of [categorical quantum mechanics](https://en.wikipedia.org/wiki/Categorical_quantum_mechanics) interfacing with:
  - [tket](https://github.com/CQCL/tket) for circuit compilation and [PennyLane](https://pennylane.ai) for differentiable simulation
  - [PyZX](https://github.com/Quantomatic/pyzx) and a native graph-like simplifier by double-pushout rewriting (`quantum.zx.Hypergraph`) for optimisation with the [ZX calculus](https://zxcalculus.com/)
* [`discopy.photonic`](https://docs.discopy.org/en/main/api/photonic.html), string diagrams for networked quantum computing that mix qubits, photonic modes and classical bits, with lossy channels, heralded measurements and feed-forward
* a `drawing.string.Diagram` data structure for labeled graphs embedded in the plane
* a `Term` data structure for lambda terms in the internal language of (bi)closed monoidal categories and their translation back and forth to diagrams
* the kappa calculus, the first-order half of the lambda calculus, with terms for each module below `closed.monoidal`: in `cat` a term is a variable under a sequence of boxes, i.e. an arrow, in `monoidal` a diagram with exactly one output reads as a planar linear term with a `let` for each box but the last, which gives the output, and the term evaluates back to it, in `symmetric` a term binds its variables in any order and in `copydiscard` and `markov` it copies and discards them
* a `Hypergraph` data structure for string diagrams in hypergraph categories, with its restrictions down the hierarchy (monoidal, symmetric, feedback, Markov, compact, ...) and double-pushout rewriting, and monoidal e-graphs (`discopy.egraph`), also called e-hypergraphs, i.e. e-graphs of diagrams with sharing
* constraint satisfaction problems (`discopy.csp`): an instance is a `Hypergraph` with a variable as a spider and a constraint as a box on its scope, a language is a functor to `Tensor[bool]` that sends it to the projection of its solutions on its outputs, and over `int` counts them
* a `Map` (combinatorial map) data structure for string diagrams in compact categories and its restrictions to symmetric, (bi)closed and traced categories. The orientation on boxes can also help to enforce planarity.
* a `Stream` data structure, an implementation of [monoidal streams](https://arxiv.org/abs/2212.14494) as a [category with delayed feedback](https://doi.org/10.1051/ita:2002009)
* the `Int`-construction, also called the [geometry of interaction](https://ncatlab.org/nlab/show/Geometry+of+Interaction), i.e. the free tortile/compact closed category on a balanced/symmetric traced category
* the geometry of delayed interaction (`interaction.Semicompact`, `discopy.semicompact`), the `Int`-construction with delayed feedback in place of the trace: processes that go both ways over a symmetric feedback category, e.g. over streams, where what comes back at a time step changes what goes out at the next
* constructions on categories: the opposite (`op`), parametric maps (`para`), lenses (`lens`), the Kleisli category of a monad (`kleisli`) with free monads and their algebras (`monad`), and the ribbon category of representations of a Hopf algebra (`hopf`)

## How

DisCoPy began as an implementation of [DisCoCat](https://en.wikipedia.org/wiki/DisCoCat) (distributional compositional categorical) models and [QNLP](https://en.wikipedia.org/wiki/Quantum_natural_language_processing) (quantum natural language processing). This application now lives in [`discopy.lambek`](https://docs.discopy.org/en/main/api/lambek.html).

## Quickstart

To run these examples, install DisCoPy from this checkout:

```shell
pip install .
```

A plain `pip install discopy` installs the published release, which lacks some of the modules used below, e.g. `discopy.peirce`.

If you want to see DisCoPy in action, you can check out the following notebooks:

- [What is a diagram?](https://docs.discopy.org/en/main/notebooks/diagrams.html)
- [QNLP Tutorial](https://docs.discopy.org/en/main/notebooks/qnlp.html)

Or you can keep scrolling down, skip the theory and go straight to the examples on [cooking](#example-cooking), [natural language](#example-alice-loves-bob) and [a geometry of chatbot interaction](#a-geometry-of-chatbot-interaction).

## Theory: categories, diagrams and gotchas

- [`discopy.abc`](https://docs.discopy.org/en/main/_api/discopy.abc.html) describes the hierarchy of monoidal categories with extra structures
- each abstract base class is implemented by a concrete module e.g. [`discopy.monoidal`](https://docs.discopy.org/en/main/_api/discopy.monoidal.html) implements the class `Diagram` of morphisms in the free `MonoidalCategory` generated by:
  1) `Wire` as generating objects, i.e. a `cat.Ob` with an optional `Colour` on either side, and `Ty` as the free (coloured) monoid of composable paths of wires, with `@` as product and `Ty()` as unit
  2) `Box` as generating morphisms each with a list of objects `dom: Ty` and `cod: Ty` as input and output.
- a monoidal `Layer(*inside)` is a tensor product of boxes and plumbing, represented by non-empty `Ty`, with at least one box and no adjacent plumbing; a symmetric layer also allows `Permutation` as plumbing and may consist of a single non-identity permutation; whiskering `X @ f` and `f @ X` adds more plumbing on either side
- a `Diagram(inside, dom, cod)` is a sequence of composable layers `inside` with a designated input `dom` and output `cod`: the identity diagram is the empty sequence with `dom == cod`, composition `f >> g` is sequence concatenation
- the tensor of diagrams is decomposed in terms of composition and whiskering i.e. `f @ g = f @ g.dom >> f.cod @ g`, this is biased in the sense that `f` happens before `g` so that diagrams really live in a [premonoidal category](https://en.wikipedia.org/wiki/Premonoidal_category)
- *the first gotcha of DisCoPy:* `Box` is a subclass of `Diagram` with a cyclic reference `list(box.inside) == [Layer(box)]`
- every generator is a factory, declared once with `@Diagram.factory` above its class, e.g. `symmetric.Swap` for the symmetry of atomic types, which the method `Diagram.swap` uses for arbitrary types: each level below builds its own subclass on first access, e.g. `copydiscard.Diagram.Swap`, so that a module writes only the classes it changes
- *the second gotcha of DisCoPy:* each `C: Category` decorated with [`@category`](https://docs.discopy.org/en/main/_api/discopy.cat.category.html) has `C.ar = C`, which lets e.g. the subclass `Box` know that it lives inside a bigger `Diagram` category

## Example: Cooking

This example is inspired from Pawel Sobocinski's blog post [Crema di Mascarpone and Diagrammatic Reasoning](https://graphicallinearalgebra.net/2015/05/06/crema-di-mascarpone-rules-of-the-game-part-2-and-diagrammatic-reasoning/).

The recipe uses no feedback. We import `feedback.symmetric` because its terms can return a pair of outputs (white and yolk), whereas `symmetric` terms cannot.

```python
from discopy.feedback.symmetric import Ty, Box, Swap

egg, white, yolk = Ty("egg"), Ty("white"), Ty("yolk")
crack = Box("crack", egg, white @ yolk)
merge = lambda X: Box("merge", X @ X, X)

crack_two_eggs = (crack @ crack
    >> white @ Swap(yolk, white) @ yolk
    >> merge(white) @ merge(yolk))

crack_two_eggs.draw(doctest="docs/_static/readme/crack-eggs.svg")
```

![Two cracks, a swap and two merges in five layers](https://raw.githubusercontent.com/rel-int/discopy-next/1ee4fa07ec4abcc2fed69f42a5c3665ee56b9ca4/docs/_static/readme/crack-eggs.svg)

Why five layers? `crack @ crack` cracks the left egg first, then the right.
The two cracks use different wires, so we can do them in either order or in one layer.
This is **interchange**. DisCoPy stores the two orders as different sequences of layers.
Their `foliation()` groups the independent boxes `f` and `g` into the same `Layer(f, g)`.

```python
from discopy.monoidal import Equation
from discopy.feedback.symmetric import Diagram, Layer

A, B, C, D = Ty(*"ABCD")
f, g = Box("f", A, B), Box("g", C, D)

left, right = f @ g.dom >> f.cod @ g, f.dom @ g >> f @ g.cod
middle = Diagram(inside=(Layer(f, g), ), dom=A @ C, cod=B @ D)
assert left != right and left.foliation() == middle == right.foliation()

Equation(left, middle, right,
         symbols=["$\\rightarrow$", "$\\leftarrow$"]).draw(
    doctest="docs/_static/readme/interchanger.svg")
```

![The two orders of f and g both fold into a single layer](https://raw.githubusercontent.com/rel-int/discopy-next/1ee4fa07ec4abcc2fed69f42a5c3665ee56b9ca4/docs/_static/readme/interchanger.svg)

We can also write the recipe as a `feedback.symmetric.Term`. The decorator `@(egg @ egg)` binds the two inputs.
`Tuple.of` pairs the two cracks, so we can use all four outputs together.
`let` names the white and yolk of each egg, and the order of the arguments to `merge` tells DisCoPy where to swap the wires.

```python
from discopy.feedback.symmetric import Constant, Tuple
from discopy.monoidal import let

split = Constant(crack)
whites, yolks = Constant(merge(white)), Constant(merge(yolk))

@(egg @ egg)
def recipe(x, y):
    return let(Tuple.of(split(x), split(y)),
               lambda w1, y1, w2, y2: (whites(w1, w2), yolks(y1, y2)))
```

`foliation()` puts the two cracks in one layer and the two merges in another.
The swap stays between them. Both ways of writing the recipe give the same three layers:

```python
crack_two_eggs_at_once = crack_two_eggs.foliation()
assert recipe.eval().foliation() == crack_two_eggs_at_once
assert len(crack_two_eggs) == 5 and len(crack_two_eggs_at_once) == 3

crack_two_eggs_at_once.draw(
  doctest="docs/_static/readme/crack-two-eggs-at-once.svg")
```

![Both eggs cracked together, then a swap, then both merges together](https://raw.githubusercontent.com/rel-int/discopy-next/1ee4fa07ec4abcc2fed69f42a5c3665ee56b9ca4/docs/_static/readme/crack-two-eggs-at-once.svg)

## Theory: functors, terms, maps and hypergraphs

`Functor` is the main algorithm of DisCoPy, there is one for each module X in the hierarchy for the class of functors with domain given by the free X-category defined there.
Functors can have arbitrary categories as codomain, by default they are endofunctors on the free X-category i.e. they send diagrams to diagrams by opening up boxes.
When the codomain is a concrete category, functors can perform arbitrary computation e.g. `discopy.matrix`, `discopy.python` and `discopy.drawing` define instances of the `MonoidalCategory` abstract base class, i.e. even the diagram layout algorithm itself is a functor.

However in most applications outside of diagram layout, computing a `for` loop over a list of layers with every swap explicit is not the most elegant way to evaluate a diagram.
DisCoPy has a number of alternative data structures that can encode different layers of the hierarchy in a faithful way:

- `Term` is a simply-typed lambda term in the internal language of (bi)closed monoidal categories, it can represent any diagram with a single output wire
- each module below `closed.monoidal` has a `Term` of its own, a variant of the kappa calculus, the first-order half of the lambda calculus: a term needs no exponential, it is a sequence of boxes in `cat`, planar and linear in `monoidal`, linear in `symmetric` and with copy and discard in `copydiscard`, and it represents any diagram with a single output wire, which `Pack` gives to any closed diagram
- `Map` is a combinatorial map, it encodes diagrams in any compact closed category as a permutation on the ports of each of its boxes
- `Hypergraph` encodes any diagram in a hypergraph category, i.e. with spiders (a.k.a. special commutative Frobenius algebras)

These come with methods for converting back and forth to diagrams which allow to e.g. simplify diagrams by removing redundant swaps and to check equality of diagrams up to the axioms of (symmetric, traced, compact, etc.) monoidal categories.
They can also come with methods for evaluating them directly in a concrete category, e.g. a `Map` with a `Tensor` on each node can be compiled directly to an Einstein notation without translating it to a list of layers.

Note that while `Functor` implements only functors with free categories as domain, DisCoPy also implements instances of 2-functors i.e. with categories of categories as domain.
For instance, the `Int`-construction takes traced categories to compact categories and `Stream` takes symmetric categories to feedback categories, see [A geometry of chatbot interaction](#a-geometry-of-chatbot-interaction) and [Streams and delayed feedback](#streams-and-delayed-feedback).

## Example: Alice loves Bob

### Snakes & Sentences

Wires can be bent using two special kinds of boxes: **cups** and **caps**, which satisfy the [snake equations](https://ncatlab.org/nlab/show/triangle+identities).

```python
from discopy.rigid import Ty, Id, Cup, Cap, Equation

X = Ty("X")
left_snake = X @ Cap(X.r, X) >> Cup(X, X.r) @ X
right_snake =  Cap(X, X.l) @ X >> X @ Cup(X.l, X)
assert left_snake.normal_form() == Id(X) == right_snake.normal_form()

Equation(left_snake, Id(X), right_snake).draw(
  doctest="docs/_static/readme/typed-snake-equation.svg")
```

![Equation(left_snake, Id(X), right_snake).draw()](https://github.com/discopy/discopy/raw/main/docs/_static/readme/typed-snake-equation.svg)

In particular, DisCoPy can draw the grammatical structure of natural language sentences encoded as reductions in a [pregroup grammar](https://ncatlab.org/nlab/show/pregroup+grammar).
See Lambek, [From Word To Sentence (2008)](http://www.math.mcgill.ca/barr/lambek/pdffiles/2008lambek.pdf) for an introduction.

```python
from discopy.lambek.pregroup import Ty, Word, Cup

S, N = Ty("S"), Ty("N")  # sentence and noun
Alice, Bob = Word("Alice", N), Word("Bob", N)
loves = Word("loves", N.r @ S @ N.l)

sentence = Alice @ loves @ Bob >> Cup(N, N.r) @ S @ Cup(N.l, N)
sentence.foliation().draw(doctest="docs/_static/readme/alice-loves-bob.svg")
```

![Alice loves Bob](https://github.com/discopy/discopy/raw/main/docs/_static/readme/alice-loves-bob.svg)

Many other grammatical frameworks can be encoded as diagrams, e.g. [`cfg`](https://docs.discopy.org/en/main/_api/discopy.lambek.cfg.html) (context-free), [`categorial`](https://docs.discopy.org/en/main/_api/discopy.lambek.categorial.html) and [`dependency`](https://docs.discopy.org/en/main/_api/discopy.lambek.dependency.html) grammars.

### Functors & Rewrites

**Monoidal functors** compute the meaning of a diagram, given an interpretation for each wire and for each box.
In particular, **tensor-valued functors** evaluate a diagram as a tensor network using [numpy](https://numpy.org/), [PyTorch](https://pytorch.org/), [TensorFlow](https://www.tensorflow.org/) or [JAX](https://github.com/google/jax), contracted by the `einsum` of the backend or a `contractor`, e.g. `OptEinsum()` or `Quimb()`.

Applied to pregroup diagrams, DisCoPy implements the
**categorical compositional distributional** (_DisCoCat_) models of
[Clark, Coecke, Sadrzadeh (2008)](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.363.8703&rep=rep1&type=pdf).

```python
from discopy.lambek import pregroup
from discopy.tensor import Dim, Tensor

F = pregroup.Functor(
    ob_map={S: 1, N: 2},
    ar_map={Alice: [1, 0], loves: [[0, 1], [1, 0]], Bob: [0, 1]},
    cod=Tensor)

assert F(sentence)
```

**Diagram-valued functors** can fill each box with a complex diagram.
The result can then be simplified using `diagram.normalize()` to remove the snakes, this is called [autonomisation](https://arxiv.org/abs/1411.3827).

```python
from discopy.lambek.pregroup import Cap, Box

def wiring(word):
    if word.cod == N:  # word is a noun
        return word
    if word.cod == N.r @ S @ N.l:  # word is a transitive verb
        box = Box(word.name, N @ N, S)
        return Cap(N.r, N) @ Cap(N, N.l) >> N.r @ box @ N.l

W = pregroup.Functor(ob_map={S: S, N: N}, ar_map=wiring)

rewrite_steps = W(sentence).normalize()
sentence.to_gif(
  *rewrite_steps, doctest="docs/_static/readme/autonomisation.gif",
  timestep=1000, figsize=(4, 4))
```

![sentence.to_gif(*rewrite_steps)](https://github.com/discopy/discopy/raw/main/docs/_static/readme/autonomisation.gif)

## A geometry of chatbot interaction


The [`Int`](https://docs.discopy.org/en/main/_api/discopy.interaction.Int.html)-construction of [Joyal, Street & Verity (1996)](https://doi.org/10.1017/S0305004100074338) is

> a glorification of the construction of the integers from the natural numbers

i.e. the same we can pretend that a commutative monoid is a group so long as it is cancellative (i.e. `a + x == b + x` implies `a == b`) we can pretend that a monoidal category has cups and caps so long as it is traced, i.e. it has feedback loops:

![feedback loop](https://github.com/discopy/discopy/raw/main/docs/_static/traced/right-trace.svg)

Concretely, we get a compact category where the objects are given by pairs of objects in the traced category, morphisms are bidirectional processes with a positive and a negative direction.
Composition given by symmetric feedback, i.e. tracing out the common boundary of the two processes so they can communicate along an infinity-shaped pair of wires between them:

![](https://github.com/discopy/discopy/raw/main/docs/_static/int/symmetric-feedback.svg)

We can use this geometry of interaction to interpret words as processes rather than states:

```python
from discopy.interaction import Ty, Int
from discopy.compact import Ty as T, Diagram as D, Box, Equation

ob_map = {S: Ty[T](T("S"), T("S")), N: Ty[T](T("N"), T("N"))}
N, S = T("N"), T("S")
A, B = Box("A", N, N), Box("B", N, N)
L = Box("L", N @ S @ N, N @ S @ N)
swaps = D.permutation((2, 1, 0), N @ S @ N)
G = pregroup.Functor(
    ob_map=ob_map,
    ar_map={Alice: A, loves: swaps >> L, Bob: B},
    cod=Int(D))

ALB_trace = (A @ S @ B >> L).trace(left=True).trace(left=False).foliation()

assert Equation(G(sentence).inside, ALB_trace)

from discopy.drawing import side_by_side

side_by_side(sentence.foliation(), ALB_trace, symbol="$\\mapsto$").draw()
```

![Alice loves traces](https://github.com/discopy/discopy/raw/main/docs/_static/int/alice-loves-traces.svg)

### Streams and delayed feedback

A key axiom of traced monoidal categories which allows to simplify diagrams is the **yanking equation**:

![yanking](https://github.com/discopy/discopy/raw/main/docs/_static/traced/yanking.svg)

If we relax this assumption we get the concept of a [`feedback`](https://docs.discopy.org/en/main/_api/discopy.feedback.html) category where the objects come with a [`delay`](https://docs.discopy.org/en/main/_api/discopy.feedback.monoidal.Wire.html#discopy.feedback.monoidal.Wire.delay) operation and the feedback loops have a more restricted shape:

![feedback operator](https://github.com/discopy/discopy/raw/main/docs/_static/feedback/feedback-operator.svg)

Given a symmetric category, we can construct a feedback category of **monoidal streams** where the feedback operation is given by adding an internal state. We can use this to unroll our diagram of the previous section:

```python
from discopy.stream import Ty, Stream

N, S = Ty("N"), Ty("S")
A, B = [Stream.sequence(f, N, N) for f in "AB"]
L = Stream.sequence("L", S.head @ N.delay() @ N.delay(), N @ N)
ALB = (L >> A @ B).feedback(dom=S.head, cod=Ty(), mem=N @ N)
ALB.unroll(2).now.foliation().draw()
```

![Alice loves unrolling](https://github.com/discopy/discopy/raw/main/docs/_static/stream/alice-loves-unrolling.svg)

## Example: Existential graphs

[`discopy.peirce`](https://discopy-next.readthedocs.io/en/latest/api/peirce.html) implements Peirce's existential graphs as two-coloured string diagrams, following Bonchi et al., [Diagrammatic Algebra of First Order Logic (2024)](https://arxiv.org/abs/2401.07055): the white region is a `Tensor` of `bool`, the black region its negation, and a **cut** is where the colour changes.

- `peirce.alpha` is propositional logic, with Peirce's rules of inference (double cut, erasure, insertion, iteration) as rewrites
- `peirce.beta` is first- and higher-order logic, with lines of identity as spiders: a formula compiles to a diagram and a diagram reads back as a formula
- `peirce.gamma` adds bubbles for belief, desire, necessity and possibility, read in `Rel` over a set of worlds

For instance, "every P is Q" compiles to Peirce's scroll, a line of identity into `P` and the cut of `Q`, all inside a cut, evaluated in a model on a set of two elements:

```python
from discopy.peirce.beta import Sort, Prop, Model

X = Sort("X")
P, Q = (X >> Prop)("P"), (X >> Prop)("Q")
every_P_is_Q = X.forall(lambda x: P(x) <= Q(x))
scroll = every_P_is_Q.to_diagram()
assert str(scroll.to_formula()) == "~X.exists(lambda x0: P(x0) & ~Q(x0))"

M = Model(ob={"X": 2}, ar={"P": [1, 0], "Q": [1, 1]})
assert every_P_is_Q.eval(M) == M(scroll) and M(scroll).array.all()
scroll.draw(figsize=(3.5, 7.5), doctest="docs/_static/peirce/forall.svg")
```

![Every P is Q](https://github.com/rel-int/discopy-next/raw/main/docs/_static/peirce/forall.svg)

The drinker's paradox, "in a bar that is not empty someone is such that if they drink then everybody drinks", proved from the blank sheet in 18 steps, each sound in every model of 0 to 3 elements:

![The drinker's paradox](https://github.com/rel-int/discopy-next/raw/main/docs/_static/peirce/drinker.gif)

## References

If you use DisCoPy in the context of an academic publication, we suggest you cite:

* G. de Felice, A. Toumi & B. Coecke, _DisCoPy: Monoidal Categories in Python_, EPTCS 333, 2021, pp. 183-197, [DOI: 10.4204/EPTCS.333.13](https://doi.org/10.4204/EPTCS.333.13)

If furthermore your work is related to quantum computing, you can also cite:

* A. Toumi, G. de Felice & R. Yeung, _DisCoPy for the quantum computer scientist_, [arXiv:2205.05190](https://arxiv.org/abs/2205.05190)

If you use any of the recent features (e.g. `Hypergraph`) you could also mention:

* A. Toumi, R. Yeung, B. Poór & G. de Felice, _DisCoPy: the Hierarchy of Graphical Languages in Python_ [arXiv:2311.10608](https://arxiv.org/abs/2311.10608)

## Contribute

We're keen to welcome new contributors!

First, read the [contributing guidelines](https://github.com/discopy/discopy/blob/main/CONTRIBUTING.md) then [open an issue](https://github.com/discopy/discopy/issues/new).
