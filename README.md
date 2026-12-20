# My Book Title

An online book built with [Quarto](https://quarto.org) and published on GitHub Pages.

## Preview locally

1. Install Quarto: https://quarto.org/docs/get-started/
2. In this folder, run:

   ```bash
   quarto preview
   ```

## Project layout

| File | What it does |
|:--|:--|
| `_quarto.yml` | Book settings: title, chapter order, theme, fonts, layout |
| `index.qmd` | Landing page (preface) |
| `pre-title.html` | Title banner shown at the top of the landing page |
| `part_*.qmd` | Part introduction pages |
| `chapter_*.qmd` | Chapters |
| `references.bib` | Bibliography (BibTeX) |
| `styles.css` | Custom styling |
| `figures/` | Images |
| `demos/` | Interactive HTML demos, copied to the site as-is |
| `.github/workflows/publish.yml` | Rebuilds and publishes the site on every push to `main` |

## Adding a chapter

1. Create `chapter_something.qmd` starting with `# Chapter Title {#sec-something}`.
2. Add it under `chapters:` in `_quarto.yml`.

## Publishing on GitHub Pages

1. Push this folder to a new GitHub repository (branch `main`).
2. The workflow builds the site and pushes it to a `gh-pages` branch.
3. In the repo, go to **Settings → Pages** and set the source to
   **Deploy from a branch → `gh-pages` / root**.
4. Update `repo-url` and `site-url` in `_quarto.yml`.
