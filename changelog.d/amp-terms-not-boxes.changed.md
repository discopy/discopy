`Let` is a term of its own from `monoidal` up, which `let` builds and `normal_form` inlines when its expression has one output, keeping a `let` of several outputs. A term of `cat` is a kappa of one variable around a sequence of applications: `cat.let` and `cat.Application.contractible` are gone, see the ADR "Terms are not diagrams"
([next#837](https://github.com/rel-int/discopy-next/pull/837)).
