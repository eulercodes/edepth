# Releasing

edepth follows [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

| Bump | When |
|---|---|
| MAJOR | Breaking change to the Python API, CLI, config keys or checkpoint format |
| MINOR | New backwards-compatible feature (new loss, dataset, CLI option) |
| PATCH | Bug fix, docs, CI, refactor with no behaviour change |

The single source of truth is `src/edepth/_version.py`; `pyproject.toml` reads it.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `type(scope): summary`, imperative, under 72 characters.

Types: `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`, `chore`. Scopes follow the package layout:
`model`, `losses`, `metrics`, `data`, `train`, `predict`, `export`, `cli`, `config`.
Mark breaking changes with `!` (`feat(config)!: rename optim.lr`) and a `BREAKING CHANGE:` footer.

## Cutting a release

1. Make sure `CHANGELOG.md` has your changes under `## [Unreleased]` and CI is green on `main`.
2. `scripts/release.sh 2.0.1` bumps the version, dates the changelog, commits and creates the annotated tag `v2.0.1`.
3. `git push origin HEAD && git push origin v2.0.1`.
4. `gh release create v2.0.1 --title "edepth 2.0.1" --notes-from-tag` (or paste the changelog section).
