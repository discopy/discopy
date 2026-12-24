---
title: Higher Order Discocat
marimo-version: 0.23.14
---

```python {.marimo}
import marimo as mo
```

# Higher-Order DisCoCat

### (Peirce-Lambek-Montague Semantics)

[arXiv:2311.17813](https://arxiv.org/abs/2311.17813)

## 1) Define Formula as a subclass of hypergraph.Diagram

```python {.marimo}
from discopy import hypergraph
from discopy.tensor import Dim, Tensor
from discopy.cat import category

@category
class Formula(hypergraph.Diagram):
    ob = hypergraph.Nat

    def eval(self, size):
        return hypergraph.Functor(
            ob_map=lambda _: Dim(size),
            ar_map=lambda box: box.data,
            cod=Tensor[bool])(self)

class Cut(hypergraph.Box, Formula):
    serialised_attrs = ("*args", )

    def __init__(self, arg, dom=None, cod=None, **params):
        hypergraph.Box.__init__(
            self, "", arg.dom if dom is None else dom,
            arg.cod if cod is None else cod, args=(arg, ), **params)

class Ligature(hypergraph.Spider, Formula): pass
class Predicate(hypergraph.Box, Formula): pass

Id, Formula.bubble = Formula.id, lambda self, **params: Cut(self, **params)
Tensor[bool].bubble = lambda self, **_: self.map(lambda x: not x)
```

## 2) Parse natural language sentences using a categorial grammar

```python {.marimo}
from discopy.lambek.categorial import Ty, Word, Eval

n, p, s = Ty('n'), Ty('p'), Ty('s')  # noun, phrase and sentence

Alice = Word("Alice", p)
big, sleeps = Word("big", n << n), Word("sleeps", p >> s)
man, island = (Word(noun, n) for noun in ("man", "island"))
kills, w_is = (Word(verb, (p >> s) << p) for verb in ("kills", "is"))
no, every, some = (Word(det, p << n) for det in ("no", "every", "some"))

Alice_kills_a_mortal = (Alice @ kills @ some @ man
    >> p @ ((p >> s) << p) @ Eval(p << n)
    >> p @ Eval((p >> s) << p) >> Eval(p >> s))
every_big_man_sleeps = (every @ big @ man @ sleeps
    >> ((p << n) @ Eval(n << n) >> Eval(p << n))
    @ (p >> s) >> Eval(p >> s))
no_man_is_an_island = (no @ man @ w_is @ some @ island
    >> Eval(p << n) @ ((p >> s) << p) @ Eval(p << n)
    >> p @ Eval((p >> s) << p) >> Eval(p >> s))
```

```python {.marimo}
# Generating a random interpretation to test our model

from random import choice

size = 42
random_bits = lambda n=size: [choice([True, False]) for _ in range(n)]

is_killed_by = [random_bits() for _ in range(size)]
unary_predicates = is_Alice, is_man, is_island, is_big, is_sleeping = [
    random_bits() for _ in range(5)]

K = Predicate("K", 1, 1, data=is_killed_by)
A, M, I, B, S = (Predicate(P, 0, 1, data)
                 for P, data in zip("AMIBS", unary_predicates))
```

## 3) Higher-order DisCoCat as a biclosed functor into Python functions

```python {.marimo}
from typing import Callable

from discopy.lambek.categorial import Functor
from discopy.python import Function

F = Functor(
    cod=Function,
    ob_map={s: Formula, n: Formula, p: Callable[[Formula], Formula]},
    ar_map={Alice: lambda: lambda f: A >> f,
        sleeps: lambda: lambda P: P(S.dagger()),
        man: lambda: M, island: lambda: I,
        big: lambda: lambda f: f @ B >> Ligature(2, 1, hypergraph.Nat(1)),
        w_is: lambda: lambda P: lambda Q: Q(P(Id(1)).dagger()),
        kills: lambda: lambda P: lambda Q: Q(P(K).dagger()),
        no: lambda: lambda state: lambda effect: (state >> effect).bubble(),
        some: lambda: lambda state: lambda effect: state >> effect,
        every: lambda: lambda state: lambda effect: (
            state >> effect.bubble()).bubble()})

evaluate = lambda sentence: bool(F(sentence)().eval(size))

assert evaluate(Alice_kills_a_mortal) == any(
    is_man[y] and is_killed_by[y][x] and is_Alice[x]
    for x in range(size) for y in range(size))
assert evaluate(every_big_man_sleeps) == all(
    not (is_big[x] and is_man[x]) or is_sleeping[x] for x in range(size))
assert evaluate(no_man_is_an_island) == all(
    not is_man[x] or not is_island[x] for x in range(size))
```