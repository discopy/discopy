`interaction.Diagram` is split, laid out as `para`, into `interaction.Ribbon[C]`, the free ribbon
category on a balanced traced `C`, and its subclass `interaction.Compact[C]`, the free compact
category on a symmetric traced `C`, each declaring only the structure `C` gives it.
`interaction.Int(C)` dispatches to one or the other and raises `TypeError` on any other `C`.
`interaction.Diagram` and `Diagram.is_symmetric` are removed, with no alias
([next#933](https://github.com/rel-int/discopy-next/pull/933)).
