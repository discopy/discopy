# Optyx is photonic

## Context

Optyx, ZX-based software for networked quantum computing, moved into next as `discopy.optyx`
with its own history ([#276](https://github.com/rel-int/discopy-next/pull/276)). Every other
subpackage of DisCoPy is named after what it computes with (`quantum`, `neural`, `lambek`),
not after the project it came from, and inside `discopy.optyx` a module named `photonic` held
the modes, beam splitters, dual rail and fusions, beside `qubits` and `classical`. toumix ruled
on 2026-12-10, live: `discopy.optyx` is `discopy.photonic`, and its module `photonic` is
`modes` ("yes rename to modes").

## Decision

- The package is `discopy.photonic`, with `qubits`, `modes` and `classical` over `channel`
  and `core`. There is no alias: `import discopy.optyx` fails, as `discopy.grammar` and
  `discopy.axioms` did once renamed.
- Its tests are `test/photonic/`, its notebooks `docs/notebooks/photonic/`, its pictures
  `docs/_static/photonic/` and its API page `api/photonic`; the extra and the dependency
  group are `photonic`.
- The package keeps its Apache-2.0 `LICENSE` and `NOTICE` in its directory, and its docstring
  credits Optyx as the project it began as.

## Consequences

- The string of a box names its module: `optyx.core.zw.ZBox(1, 1, [1, 2])` is now
  `photonic.core.zw.ZBox(1, 1, [1, 2])`, so a string or a tree written before the rename does
  not read back.
- `uv sync --group optyx` and `pip install 'discopy[optyx]'` fail; `photonic` replaces both.
- A name that still says optyx inside the package, such as `channel.Ty.from_optyx`, is left
  to the names pull request of the package
  ([#939](https://github.com/rel-int/discopy-next/issues/939)).

## Status

Accepted, 2026-12-10, carried out by [#1055](https://github.com/rel-int/discopy-next/pull/1055).
