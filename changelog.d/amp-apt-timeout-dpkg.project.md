The setup action and the `paper` workflow put their apt timeout on the
download and no longer on dpkg: a slow mirror took 90 of the 120 seconds to
download Graphviz, `timeout` then killed apt while dpkg configured, and the
retry failed with `dpkg was interrupted`
([next#852](https://github.com/rel-int/discopy-next/pull/852)).
