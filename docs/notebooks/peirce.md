---
title: Peirce's Graphs
marimo-version: 0.23.14
---

```python {.marimo}
import marimo as mo
```

# Peirce's graphs: logic by drawing and rewriting

C. S. Peirce's existential graphs write logic as pictures and prove by redrawing them.
[`discopy.peirce`](../_api/discopy.peirce.html) builds them as string diagrams with coloured regions, after the calculus of neo-Peircean relations of Bonchi et al., *Diagrammatic algebra of first order logic*.
This notebook draws a few graphs, proves with Peirce's rules and checks every step in finite models.

```python {.marimo}
from itertools import product

from discopy.monoidal import Equation
from discopy.peirce import alpha, beta
```

## Alpha graphs: propositions

What is written on the white page is asserted.
Writing two graphs side by side is a conjunction, and drawing a *cut* around a graph negates it.
An implication is then Peirce's *scroll*, a cut inside a cut.

```python {.marimo}
rain, wet = alpha.Box("rain"), alpha.Box("wet")
scroll = ~(rain @ ~wet)
Equation(rain @ wet, ~rain, scroll, symbol=", ")
```

The same graph is written as a formula, and reads back as one:

```python {.marimo}
implication = alpha.Prop("rain") <= alpha.Prop("wet")
assert implication.to_diagram() == scroll
str(scroll.to_formula())
```

## A proof is a rewrite

Peirce's rules change one drawing into another: add or remove a double cut, erase on the white page, insert inside a cut, and copy a graph into a deeper cut.
Here is *modus ponens*, from `rain` and `rain` implies `wet` to `wet`, in three steps:

```python {.marimo}
modus_ponens = (
    alpha.Iterating(rain, ~wet, is_dagger=True)
    >> rain @ alpha.DoubleCutting(wet)
    >> alpha.Erasing(rain) @ wet)
modus_ponens.to_gif(timestep=1200, figsize=(3, 3))
```

A proof is sound when each step holds in every model.
A model says which propositions are true, and there are four to try:

```python {.marimo}
def holds(model, diagram):
    return bool(model(diagram).array)


for _values in product((False, True), repeat=2):
    _model = alpha.Model(ar=dict(zip(("rain", "wet"), _values)))
    for _step in modus_ponens.inside:
        assert holds(_model, _step.dom) <= holds(_model, _step.cod)
```

## Beta graphs: lines of identity

Beta graphs add *lines*, each one an individual that exists.
A predicate hangs on a line, and a line that branches says that one individual has both properties.

```python {.marimo}
X = beta.Sort("X")
man, mortal = (X >> beta.Prop)("man"), (X >> beta.Prop)("mortal")
some_mortal_man = X.exists(lambda x: man(x) & mortal(x))
some_mortal_man.to_diagram()
```

Erasing on the white page works on lines too.
From "some man is mortal" we erase `man`, then drop the branch that is left loose, by counitality: a line that branches and has one branch discarded is the line itself.

```python {.marimo}
_line = beta.Ty("X")
_start, _copy = beta.Spider(0, 1, _line), beta.Spider(1, 2, _line)
_law = beta.Assertion.copy_counitality.instance(_line)
forgetting = (
    (beta.Erasing(man.to_box()) @ _line).whisker(
        left=_start >> _copy, right=mortal.to_box())
    >> _law[0].whisker(left=_start, right=mortal.to_box()))
assert forgetting.dom == some_mortal_man.to_diagram()
assert str(forgetting.cod.to_formula()) == str(
    X.exists(lambda x0: mortal(x0)))
forgetting.to_gif(timestep=1200, figsize=(3, 4))
```

## The order of quantifiers

"Everyone loves someone" and "someone is loved by everyone" nest their lines and cuts differently:

```python {.marimo}
loves = (X >> (X >> beta.Prop))("loves")
everyone_loves_someone = X.forall(
    lambda x: X.exists(lambda y: loves(x, y)))
someone_is_loved = X.exists(lambda y: X.forall(lambda x: loves(x, y)))
Equation(everyone_loves_someone.to_diagram(),
         someone_is_loved.to_diagram(), symbol=", ")
```

With two people who each love only themselves, the first is true and the second false:

```python {.marimo}
selfish = beta.Model(ob={"X": 2}, ar={"loves": [1, 0, 0, 1]})
(holds(selfish, everyone_loves_someone.to_diagram()),
 holds(selfish, someone_is_loved.to_diagram()))
```

The second still entails the first in every model, even one with nobody.
A counterexample would be a model where the second is true and the first false, and no relation over zero, one or two people gives one:

```python {.marimo}
_counterexamples = []
for _size in (0, 1, 2):
    for _bits in product((0, 1), repeat=_size ** 2):
        _model = beta.Model(ob={"X": _size}, ar={"loves": list(_bits)})
        if holds(_model, someone_is_loved.to_diagram())\
                > holds(_model, everyone_loves_someone.to_diagram()):
            _counterexamples.append((_size, _bits))
assert not _counterexamples
```

The [API of `discopy.peirce`](../_api/discopy.peirce.html) goes further, with a proof of the drinker's paradox, gamma graphs for modal logic and temporal graphs with fixed points.
