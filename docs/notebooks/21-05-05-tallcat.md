---
title: 21 05 05 Tallcat
marimo-version: 0.23.14
---

```python {.marimo}
import marimo as mo
```

# Categories for Quantum

Alexis Toumi & Giovanni de Felice

_5th May 2021, Tallcat_

1. Categorical quantum mechanics
    * the miracle of scalars
    * the way of the dagger
    * braids and symmetry
    * compact closed categories
    * special commutative Frobenius algebras
    * bialgebras & Hopf algebras
2. Qubit quantum computing
    * the circuit model
    * the ZX-calculus
3. Applications
    * optimisation
    * compilation
    * extraction
    * natural language processing
<!---->
## Categorical quantum mechanics

The traditional formulation of quantum theory happens in $\mathbf{Hilb}$, the monoidal category of Hilbert spaces and bounded linear maps with the tensor product.

Categorical quantum mechanics (CQM) seeks to make explicit precisely what structure is needed of $\mathbf{Hilb}$ in order to recover quantum theory.

**References:**

* _A categorical semantics of quantum protocols_, Abramsky & Coecke ([arXiv:0402130](https://arxiv.org/abs/quant-ph/0402130))
* _Categorical quantum mechanics_, Abramsky & Coecke ([arXiv:0808.1023](http://arxiv.org/abs/0808.1023))
* _Picturing quantum processes: a first course in quantum theory and diagrammatic reasoning_, Coecke & Kissinger (2017)
* _Categories for quantum theory: an introduction_, Heunen & Vicary (2019)

In the process, we get a diagrammatic language for quantum processes.

We also get a new intuition for monoidal categories:

* **Systems** are objects $A, B$, composition of systems is given by their tensor product $A \otimes B$.
* **Processes** are arrows $f : A \to B$, $g : B \to C$, with their sequential and parallel compositions $g \circ f$ and $f \otimes g$.
* **States** are arrows from the unit $v : 1 \to A$.
* **Effects** are arrows into the unit $e : A \to 1$.
* **Scalars** are endomorphisms of the unit $s : 1 \to 1$.
<!---->
### The miracle of scalars

**Lemma:** Tensoring with a scalar is a natural transformation.

_Proof:_

```python {.marimo}
from discopy.monoidal import Ty, Box, Equation
from discopy.drawing import side_by_side

x, y, z = Ty(*"xyz")
f, g = Box('f', x, y), Box('g', y, z)
a, b, c, d = (Box(x, Ty(), Ty()) for x in 'abcd')

assert a @ x >> f == (f >> a @ y).normal_form()
Equation(a @ x >> f, f >> a @ y)
```

**Lemma:** In a monoidal category, scalars form a commutative monoid.

_Proof:_ Eckmann-Hilton argument.

```python {.marimo}
assert (a @ b).interchange(0, 1) == b @ a
assert (a @ b).interchange(0, 1).interchange(0, 1) == a @ b

A, B = a.to_drawing(), b.to_drawing()

side_by_side(A @ B, A >> B, B @ A, B >> A, symbol="=")
```

**Definition:** A monoidal category is enriched in commutative monoids (com.mon. enriched) if every homset is a commutative monoid such that composition and tensor are monoid homomorphisms.

$$
(f + f') \otimes (g + g') = (f \otimes g) + (f' \otimes g) + (f \otimes g') + (f' \otimes g')
$$
$$
(f + f') \circ (g + g') = (f \circ g) + (f' \circ g) + (f \circ g') + (f' \circ g')
$$
$$0 \otimes f = 0 \circ f = 0 = f \circ 0 = f \otimes 0$$

```python {.marimo}
zero = a.zero(Ty(), Ty())

assert zero + a == a.Sum((a, )) == a + zero
assert (a + b) + c == a + b + c == a + (b + c)
assert (a + b) @ (c + d) == (a @ c) + (a @ d) + (b @ c) + (b @ d)
assert (a + b) >> (c + d) == (a >> c) + (a >> d) + (b >> c) + (b >> d)
```

**Lemma:** In a com.mon. enriched monoidal category, the scalars form a commutative semiring.

**Definition:** A commutative semiring is a com.mon. enriched monoidal category with one object.

**Lemma:** Given a commutative semiring $\mathbb{S}$, the category $\mathbf{Mat}_\mathbb{S}$ of $\mathbb{S}$-valued matrices is monoidal with the Kronecker product.

**Lemma:** $\mathbf{FHilb} \simeq \mathbf{Mat}_\mathbb{C}$.

**Lemma:** $\mathbf{FRel} \simeq \mathbf{Mat}_\mathbb{B}$.

Com.mon. enrichment allows us to talk about **superposition**, **basis** and **dimension** in an abstract setting.

**Definition:** Given two states $v, w : 1 \to A$, their superposition is a linear combination $a \otimes v + b \otimes w : 1 \to A$ for two scalars $a, b : 1 \to 1$.

**Definition:** A basis for $A$ is a minimal set of states $\{\vert i \rangle : 1 \to A\}$ such that every state $w : 1 \to A$ is a linear combination $w = \sum_i a_i \otimes \vert i \rangle$ for some scalars $a_i : 1 \to 1$.

**Definition:** The dimension of a system is the cardinality of its smallest basis.
<!---->
### The way of the dagger
<!---->
**Definition:** A dagger is a contravariant involutive identity-on-objects monoidal functor.

In terms of diagrams, the dagger is the vertical reflexion.

We may draw asymmetric boxes to distinguish a generator from its dagger.

```python {.marimo}
side_by_side(f, f[::-1], symbol="$\\mapsto$")
```

```python {.marimo}
from discopy.monoidal import Id

assert Id(x)[::-1] == Id(x)
assert (f >> g)[::-1] ==  g[::-1] >> f[::-1]
assert (f @ g)[::-1].normal_form() ==  f[::-1] @ g[::-1]

Equation((f @ g)[::-1], f[::-1] @ g[::-1])
```

The dagger allows us to formulate the notion of inner product in an abstract setting.

**Definition:** The inner product of two states $w, w' : 1 \to A$ is the scalar $w^\dagger \circ w' : 1 \to 1$.

**Definition:** The squared norm of a state $w : 1 \to A$ is the scalar $w^\dagger \circ w$. It is normalised when it has norm $1$, the identity of the monoidal unit.

**Definition:** Two states $w, w' : 1 \to A$ are orthogonal when $w^\dagger \circ w' = 0$.

**Definition:** An isometry is a norm-preserving process $f : A \to B$, i.e. $f^\dagger \circ f = \text{id}_A$.

**Definition:** A unitary is an isomorphism $f : A \to B$ with inverse $f^\dagger$, i.e. $f^\dagger \circ f = \text{id}_A$ and $f \circ f^\dagger = \text{id}_B$.

**Definition:** A basis is orthonormal if $\langle i | j \rangle = \delta_{ij}$.
<!---->
It also allows us to talk about quantum measurements, the Born rule and even a simple form of Heisenberg's uncertainty principle!

**Definition:** A projector is a process $p : A \to A$ such that $p = p^\dagger$ and $p \circ p = \text{id}_A$.

**Example:** Take $w \circ w^\dagger : A \to A$ for any normalised state $w : 1 \to A$.

**Definition:** A (projection-valued) measurement is a set of projectors $\{p_i : A \to A\}$ such that $\sum p_i = \text{id}_A$.

**Example:** Take an orthonormal basis $\{\vert i \rangle\}$ then $\{\vert i \rangle \langle i \vert\}$ is a measurement.

**Lemma:** A measurement is a choice of basis and a partition of it.

**Definition (Born rule):** Given a normalised state $w : 1 \to A$ and a measurement $\{p_i : A \to A\}$, the probability of measuring outcome $i$ and getting the state $p_i(w)$ as a result is $P(i \vert w) = w^\dagger \circ p_i \circ w$.

**Example:** Take $p_i = v \circ v^\dagger$ then we get the squared amplitude $P(v \vert w) = \langle w \vert v \rangle^2$.

**Definition:** Two bases are complementary (a.k.a. mutually unbiased) if $P(i \vert j) = P(i' \vert j')$ for all $i, i'$ and $j, j'$.

**Example:** Take  $\{\vert 0 \rangle, \vert 1 \rangle\}$ and $\{\vert + \rangle, \vert - \rangle\}$ the two bases of $\mathbb{C}^2$ with:

$$\vert + \rangle = \frac{\vert 0 \rangle + \vert 1 \rangle}{\sqrt{2}}
\quad and \quad
\vert - \rangle = \frac{\vert 0 \rangle - \vert 1 \rangle}{\sqrt{2}}
$$.
<!---->
### Braids and symmetry

**Definition:** A (strict) monoidal category is braided if for every objects $A, B$ we have swaps:

```python {.marimo}
from discopy import braided, symmetric
from discopy.braided import Braid

X1, X2, X3, X4 = map(braided.Ty, "ABCD")

braided.Equation(Braid(X1, X2), Braid(X2, X1)[::-1], symbol="")
```

such that

```python {.marimo}
braid_inverse = Braid(X1, X2) >> Braid(X1, X2)[::-1]
inverse_braid = Braid(X2, X1)[::-1] >> Braid(X2, X1)
assert braid_inverse.simplify() == braided.Id(X1 @ X2)\
    == inverse_braid.simplify()

braided.Equation(braid_inverse, braided.Id(X1 @ X2), inverse_braid)
```

```python {.marimo}
f1, f2 = braided.Box("f", X1, X3), braided.Box("g", X2, X4)
inverse = lambda left, right: braided.Diagram.braid(right, left)[::-1]

braid_top = f1 @ f2 >> Braid(X3, X4)
braid_bottom = Braid(X1, X2) >> f2 @ f1
assert braid_top.naturality(1).naturality(0, left=False).normal_form()\
    == braid_bottom.normal_form()

inverse_top = f1 @ f2 >> Braid(X4, X3)[::-1]
inverse_bottom = Braid(X2, X1)[::-1] >> f2 @ f1
assert inverse_top.naturality(1, braid=inverse).naturality(
    0, left=False, braid=inverse).normal_form() == inverse_bottom.normal_form()

side_by_side(
    braided.Equation(braid_top, braid_bottom),
    braided.Equation(inverse_top, inverse_bottom))
```

```python {.marimo}
left_hexagon = Braid(X1, X2) @ X3 >> X2 @ Braid(X1, X3)
right_hexagon = X1 @ Braid(X2, X3) >> Braid(X1, X3) @ X2
assert left_hexagon == braided.Diagram.braid(X1, X2 @ X3)
assert right_hexagon == braided.Diagram.braid(X1 @ X2, X3)

side_by_side(left_hexagon, right_hexagon)
```

**Definition:** A braided monoidal category is symmetric if

```python {.marimo}
Y1, Y2 = map(symmetric.Ty, "AB")
assert symmetric.Equation(
    symmetric.Swap(Y1, Y2) >> symmetric.Swap(Y2, Y1), symmetric.Id(Y1 @ Y2))

braided.Equation(Braid(X1, X2) >> Braid(X2, X1), braided.Id(X1 @ X2))
```

or equivalently

```python {.marimo}
assert symmetric.Swap(Y1, Y2) == symmetric.Swap(Y2, Y1)[::-1]

braided.Equation(Braid(X1, X2), Braid(X2, X1)[::-1])
```

**Lemma:** In a braided monoidal category, we can prove the Yang-Baxter equation.

```python {.marimo}
yang_baxter_left = Braid(X1, X2) @ X3 >> X2 @ Braid(X1, X3)\
    >> Braid(X2, X3) @ X1
yang_baxter_right = X1 @ Braid(X2, X3) >> Braid(X1, X3) @ X2\
    >> X3 @ Braid(X1, X2)
assert braided.BraidWord(X1 @ X2 @ X3, [1, 2, 1])\
    == braided.BraidWord(X1 @ X2 @ X3, [2, 1, 2])

braided.Equation(yang_baxter_left, yang_baxter_right)
```

_Proof:_ Naturality + Hexagon.
<!---->
### Compact closed categories

**Recall:** In a right-rigid monoidal category, for every $L$ there is a right adjoint $R$ and a pair of arrows:
<!---->
![Screenshot 2021-05-04 at 18.40.32](../_static/tallcat/2021-05-04-18.40.32.png)
<!---->
such that
![Screenshot 2021-05-04 at 18.40.35](../_static/tallcat/2021-05-04-18.40.35.png)
<!---->
**Lemma:** In a braided monoidal category, left and right adjoints collapse.

_Proof:_ Define
![Screenshot 2021-05-04 at 19.09.27](../_static/tallcat/2021-05-04-19.09.27.png)
<!---->
Then from naturality we get:

![Screenshot 2021-05-04 at 19.10.04](../_static/tallcat/2021-05-04-19.10.04.png)
<!---->
**Definition:** A compact closed category is a rigid symmetric monoidal category.

**Lemma:** In a compact closed category, the following equations hold:
![Screenshot 2021-05-04 at 19.04.17](../_static/tallcat/2021-05-04-19.04.17.png)
<!---->
**Definition:** The transpose of a process is given by:
![Screenshot 2021-05-05 at 12.33.05](../_static/tallcat/2021-05-05-12.33.05.png)
<!---->
**Definition:** A $\dagger$ compact closed category is a compact closed category with a dagger, such that swaps are unitaries and![Screenshot 2021-05-04 at 19.32.04](../_static/tallcat/2021-05-04-19.32.04.png)
<!---->
In a $\dagger$ compact closed category, we get a $\mathbb{Z}_2 \times \mathbb{Z}_2$ action on processes:
![Screenshot 2021-05-05 at 12.33.44](../_static/tallcat/2021-05-05-12.33.44.png)
<!---->
Compact closed categories allow to formulate the notion of **entanglement** in an abstract setting.

**Definition:** A state $w : 1 \to A \otimes B$ is separable when it can be written as a tensor $w = v \otimes v'$ for some $v : 1 \to A$ and $v' 1 \to B$.

**Definition:** A state $w : 1 \to A \otimes B$ is entangled if it is not separable.

**Lemma:** The cup of a non-trivial system is entangled.

_Proof:_ Suppose the cup is separable, then the identity factors through the unit.

![Screenshot 2021-05-04 at 22.01.23](../_static/tallcat/2021-05-04-22.01.23.png)
<!---->
**Lemma (Teleportation):**
![Screenshot 2021-05-04 at 23.19.35](../_static/tallcat/2021-05-04-23.19.35.png)
<!---->
_Proof:_
![Screenshot 2021-05-04 at 23.20.39](../_static/tallcat/2021-05-04-23.20.39.png)
<!---->
We can also formulate an abstract version of the **no-deleting** and **no-cloning** theorem.

**Definition:** Deleting is a natural transformation $e_A : A \to 1$ with $e_1 = 1$.

**Lemma:** A monoidal category has deleting if and only if $1$ is terminal.

**Theorem:** If a compact closed category has deleting, then it is a preorder.

_Proof:_ Take two parallel arrows $f, g : A \to B$, then their coname $\hat f, \hat g : A \otimes B^\star \to 1$ are equal, hence $f = g$.

**Definition:** Copying is an commutative, associative natural transformation $d_A : A \to A \otimes A$ such that:

![Screenshot 2021-05-04 at 22.14.19](../_static/tallcat/2021-05-04-22.14.19.png)
<!---->
![Screenshot 2021-05-04 at 22.14.23](../_static/tallcat/2021-05-04-22.14.23.png)
<!---->
**Lemma:** If a braided monoidal category has copying, then:

![Screenshot 2021-05-04 at 22.24.57](../_static/tallcat/2021-05-04-22.24.57.png)
<!---->
_Proof:_
![Screenshot 2021-05-04 at 22.27.41](../_static/tallcat/2021-05-04-22.27.41.png)
<!---->
![Screenshot 2021-05-04 at 22.27.46](../_static/tallcat/2021-05-04-22.27.46.png)
<!---->
**Theorem:** If a compact closed category has copying, then:![Screenshot 2021-05-04 at 22.25.26](../_static/tallcat/2021-05-04-22.25.26.png)
<!---->
_Proof:_
![Screenshot 2021-05-04 at 22.30.17](../_static/tallcat/2021-05-04-22.30.17.png)
<!---->
### Special commutative Frobenius algebras

**Definition:** A Frobenius algebra is a pair of a monoid and comonoid such that:
![Screenshot 2021-05-04 at 22.37.18](../_static/tallcat/2021-05-04-22.37.18.png)
<!---->
**Definition:** A Frobenius algebra is dagger when the dagger of multiplication is comultiplication, and the dagger of unit is counit.

**Definition:** A $\dagger$ Frobenius algebra is commutative when its monoid is commutative.

**Definition:** A $\dagger$ Frobenius algebra is special when ![Screenshot 2021-05-04 at 22.37.28](../_static/tallcat/2021-05-04-22.37.28.png)
<!---->
**Lemma:** Frobenius algebras are self-adjoint.

_Proof:_ Define cups and caps
![Screenshot 2021-05-04 at 22.46.07](../_static/tallcat/2021-05-04-22.46.07.png)
<!---->
then![Screenshot 2021-05-04 at 22.46.04](../_static/tallcat/2021-05-04-22.46.04.png)
<!---->
**Lemma:** Homomorphisms of Frobenius algebras are isomorphisms, with inverse given by

![Screenshot 2021-05-04 at 22.49.22](../_static/tallcat/2021-05-04-22.49.22.png)
<!---->
_Proof:_ Suppose $f$ is a homomorphism of Frobenius algebras.
![Screenshot 2021-05-04 at 22.49.59](../_static/tallcat/2021-05-04-22.49.59.png)
<!---->
**Theorem (Spider Fusion):** Every connected diagram $d : A^{\otimes n} \to A^{\otimes m}$ generated by the co/monoid of a Frobenius algebra is equal to a spider-shaped diagram![Screenshot 2021-05-04 at 22.51.16](../_static/tallcat/2021-05-04-22.51.16.png)
<!---->
_Proof:_ By induction, we move all the black comonoid below the white monoid.

![Screenshot 2021-05-04 at 22.53.38](../_static/tallcat/2021-05-04-22.53.38.png)
<!---->
**Theorem (Artin–Wedderburn):** in $\mathbf{FHilb}$, $\dagger$ special commutative Frobenius algebras are in one-to-one correspondance with orthonormal bases.

_Proof:_ $C^\star$ algebra magic.

The correspondance sends a $\dagger$ SCFA to the basis of copyable states:
![Screenshot 2021-05-04 at 23.09.13](../_static/tallcat/2021-05-04-23.09.13.png)
<!---->
It sends a basis to the Frobenius algebra given by:
![Screenshot 2021-05-04 at 23.11.05](../_static/tallcat/2021-05-04-23.11.05.png)
<!---->
Frobenius algebras not only characterise bases in $\mathbf{Hilb}$, they also allow us to formulate an abstract notion of **phases**.

**Definition:** Given a $\dagger$SCFA, a phase is a state $a : 1 \to A$ such that:

![Screenshot 2021-05-05 at 03.00.05](../_static/tallcat/2021-05-05-03.00.05.png)
<!---->
It defines a phase shift map, a.k.a. diagonal unitary matrices:
![Screenshot 2021-05-05 at 03.00.14](../_static/tallcat/2021-05-05-03.00.14.png)
<!---->
**Lemma:** Phases form a group.

![Screenshot 2021-05-05 at 03.00.26](../_static/tallcat/2021-05-05-03.00.26.png)
<!---->
_Proof:_
Associativity and unit follow from that of Frobenius algebras. Define the inverse as follows.
![Screenshot 2021-05-05 at 03.06.15](../_static/tallcat/2021-05-05-03.06.15.png)
<!---->
Then we get
![Screenshot 2021-05-05 at 03.06.17](../_static/tallcat/2021-05-05-03.06.17.png)
<!---->
### Bialgebras and Hopf algebras

Now that we've characterised orthonormal bases, we can look at how they interact.

**Definition:** In a braided monoidal category, a bialgebra is a pair of monoid and comonoid such that:
![Screenshot 2021-05-05 at 00.13.53](../_static/tallcat/2021-05-05-00.13.53.png)

**Example:** In $\mathbf{Set}$, a bialgebra is a monoid.
<!---->
**Definition:** A bialgebra is Hopf when it has an antipode $s : A \to A$ such that:

![Screenshot 2021-05-05 at 00.16.53](../_static/tallcat/2021-05-05-00.16.53.png)

**Example:** In $\mathbf{Set}$, a Hopf algebra is a group.
<!---->
**Theorem:** Two bases are complementary if and only if their corresponding Frobenius algebras obey the Hopf law.

_Proof:_ Define the antipode to be a zebra-snake.
![Screenshot 2021-05-05 at 01.17.01](../_static/tallcat/2021-05-05-01.17.01.png)
<!---->
Then the Hopf law holds if and only if for all $a$ in the white basis and $b$ in the black basis:

![Screenshot 2021-05-05 at 01.15.03](../_static/tallcat/2021-05-05-01.15.03.png)
<!---->
The right-hand side is equal to $1$ and the left-hand side simplifies to:

![Screenshot 2021-05-05 at 01.15.08](../_static/tallcat/2021-05-05-01.15.08.png)

i.e. the probability $P(a \vert b)$ is constant.
<!---->
## Qubit quantum computing

### The circuit model

**Definition:** A gateset is a monoidal signature $\Sigma$ with one generating object $\Sigma_0 = \{x\}$ and a monoidal functor $[\![-]\!] : C_\Sigma \to \mathbf{Hilb}$ with $[\![x]\!] = \mathbb{C}^2$ and for all gate $g \in \Sigma_1$, its evaluation $[\![g]\!]$ is unitary.

**Example:** Universal gateset $CX, H, Rx(\theta)$.

**Example:** Approximately universal $CX, H, T$.

**Definition:** A circuit with $n$-qubits is a diagram $d : x^{\otimes n} \to x^{\otimes n}$ in $C_\Sigma$.

```python {.marimo}
from discopy.quantum import CX, H, Ket, Id as Id_q
circuit = Ket(0, 0) >> H @ Id_q(1) >> CX
circuit
```

```python {.marimo}
circuit.eval()
```

```python {.marimo}
Id_q(1).transpose()
```

```python {.marimo}
Id_q(1).transpose().eval()
```

Finding equations between unitary gates turns out to be difficult, even for two qubits.

**Reference:**
_Relations for Clifford+T operators on two qubits_, Peter Selinger and Xiaoning Bian ([slides](https://mathstat.dal.ca/~xbian/talks/slides_cliffordt2.pdf))

![Screenshot 2021-05-05 at 02.43.19](../_static/tallcat/2021-05-05-02.43.19.png)
<!---->
![Screenshot 2021-05-05 at 02.43.28](../_static/tallcat/2021-05-05-02.43.28.png)
<!---->
### ZX-calculus

It turns out that the presentation is much simpler if you axiomatize all of $\mathbf{FHilb}$ at once, rather than only unitaries. It also allows you to "open the black box" of gates.

```python {.marimo}
from discopy.quantum.zx import circuit2zx

circuit2zx(CX)
```

The axioms are not arcane combinations of black boxes anymore, they come from the interaction of our two friends: $\dagger$ special commutative Frobenius algebras and Hopf algebras.

**Reference:** _A Near-Optimal Axiomatisation of ZX-Calculus for Pure
Qubit Quantum Mechanics_, Renaud Vilmart ([arXiv:1812.09114](https://arxiv.org/abs/1812.09114))

**See also:** [https://zxcalculus.com/](https://zxcalculus.com/)
<!---->
![Screenshot 2021-05-05 at 02.53.07](../_static/tallcat/2021-05-05-02.53.07.png)
<!---->
**Theorem:** The axioms above are complete for the subcategory of $\mathbf{Hilb}$ generated by $\mathbb{C}^2$.
<!---->
## Applications

### Optimization

Quantum circuits can be simplified using the rules of the ZX calculus.

**References:**

* _Optimising Clifford Circuits with Quantomatic_, Fagan & Duncan ([arXiv:1901.10114](https://arxiv.org/abs/1901.10114))
* _Graph-theoretic Simplification of Quantum Circuits with the ZX-calculus_, Duncan et al. ([arXiv:1902.03178](https://arxiv.org/abs/1902.03178))
* _PyZX: Large Scale Automated Diagrammatic Reasoning_, Kissinger, van de Wetering ([arXiv:1904.04735](https://arxiv.org/abs/1904.04735))

The structure behind PyZX is a category of cospans of graphs.

### Compilation

We want to compile high-level circuits into low-level gates, and map logical qubits to physical qubits, subject to some architecture constraints on what pairs of qubits can interact.

**References:**

* _tket : A Retargetable Compiler for NISQ Devices_, Sivarajah et al. ([arXiv:2003.10611](http://arxiv.org/abs/2003.10611))
* _A Generic Compilation Strategy for the Unitary Coupled Cluster Ansatz_, Cowtan et al. ([arXiv:2007.10515](http://arxiv.org/abs/2007.10515))

Essentially, the data structure behind t|ket> is a free symmetric monoidal category.

### Extraction

Given a ZX diagram, which encodes a measurement-based quantum computation, we want to extract a unitary circuit.

**Reference:**

* _There and back again: A circuit extraction tale_, Backens et al. ([arXiv:2003.01664](https://arxiv.org/abs/2003.01664))

### QNLP

Given the grammar for a sentence, we map each word to circuits and compose them to solve some natural language processing task.

**Reference:**

* _Quantum Natural Language Processing on Near-Term Quantum Computers_, Meichanetzidis et al. ([arXiv:2005.04147](http://arxiv.org/abs/2005.04147))
* _Grammar-Aware Question-Answering on Quantum Computers_, Meichanetzidis et al. ([arXiv:2012.03756](http://arxiv.org/abs/2012.03756))