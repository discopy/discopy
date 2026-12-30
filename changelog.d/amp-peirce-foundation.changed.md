`alpha.Cut` is a factory of `alpha.Diagram`, so that a subclass of
`beta.Diagram` cuts its own diagrams; `str(~p)` is `~p`, which reads back; a
cut is its own dagger up to its argument's (`(~R)[::-1] == ~R[::-1]`) and its
tree holds its `arg` once; `alpha.Ty` holds only the empty type of a region and
`beta.Ty()` is white; `&`, `|`, `relative_sum` and `par` in the black region
add no cut; the axioms of `beta.Model` are `@axiom` methods, four of them
renamed after Fig. 3 of BonchiEtAl24 (`black_merge_unit`, `black_merge_counit`,
`black_start_unit`, `black_start_counit`); `beta.Box.flags` is removed; and
the alpha and beta diagrams are enrolled in the property matrix
([next#954](https://github.com/rel-int/discopy-next/pull/954)).
