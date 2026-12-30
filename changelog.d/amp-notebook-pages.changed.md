The marimo notebooks are pages of the docs in the Sphinx theme, rendered by
myst-nb from their `.ipynb` export, instead of marimo's HTML export in an
iframe: prose and highlighted code, with their outputs inline once `main`
has run them, and no note on how the build got them. The pages are static:
marimo's "Run or edit" banner is gone, so to run or edit a notebook, open its
`.md` source in `docs/notebooks/` with marimo. The `rendered-notebooks`
branch, which Read the Docs reads, holds the executed `.ipynb`
([next#929](https://github.com/rel-int/discopy-next/pull/929)).
