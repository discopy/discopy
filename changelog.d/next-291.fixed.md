`optyx.channel.Sum` without terms keeps its types in `get_kraus` and
`double`, and evaluates to the zero tensor, so a gradient with respect to an
absent variable can be doubled and evaluated ([next#291](https://github.com/rel-int/discopy-next/issues/291)).
