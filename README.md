# michaelyliu6.github.io

Source for <https://michaelyliu6.github.io/>, built with [Hugo](https://gohugo.io/) (extended, 0.137.1) and a [PaperMod fork](https://github.com/michaelyliu6/hugo-PaperMod).

```bash
git clone --recurse-submodules https://github.com/michaelyliu6/michaelyliu6.github.io.git
hugo server   # preview at http://localhost:1313
```

Pushing to `main` builds and deploys through GitHub Actions. `public/` is build output and is not committed.

- `content/`: pages. Set `math: true` in a page's front matter to load MathJax.
- `drafts/`: unfinished writing. Not built or published.
- `static/assets/images/`: images, referenced as `/assets/images/...`.
- `data/projects.yaml`: project cards on the home page.
- `hugo.yaml`: home page intro, menu and social links.
- `layouts/`, `assets/`: overrides on top of the theme.
