# michaelyliu6.github.io

Source for <https://michaelyliu6.github.io/>, built with [Hugo](https://gohugo.io/) (extended, 0.137.1) and a [PaperMod fork](https://github.com/michaelyliu6/hugo-PaperMod).

```bash
git clone --recurse-submodules https://github.com/michaelyliu6/michaelyliu6.github.io.git
hugo server   # preview at http://localhost:1313
```

Pushing to `main` builds and deploys through GitHub Actions. `public/` is build output and is not committed.

- `content/_index.md`: the home page. `content/learning-resources.md`: the links page.
- `drafts/`: unfinished writing. Not built or published.
- `hugo.yaml`: site settings.
- `layouts/`, `assets/`: overrides on top of the theme.
