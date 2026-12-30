A layer whose types are of its level already no longer casts each of them,
which had slowed the tensor of diagrams since every module got a `Ty` of
its own. `Layer.level` gives the level a layer reads its types at, from the
classes of its components, and is cached; `Ty.tensor` tensors types of one
class in one pass
([next#832](https://github.com/rel-int/discopy-next/pull/832)).
