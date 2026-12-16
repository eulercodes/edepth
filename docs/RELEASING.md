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
2. `scripts/release.sh 2.0.1` bumps the version (in `_version.py`, `CITATION.cff` and the README BibTeX entry), dates the changelog (the Unreleased notes become the 2.0.1 section),
   commits, and creates the annotated tag `v2.0.1`.
3. `git push origin HEAD && git push origin v2.0.1`.

Pushing the tag starts `.github/workflows/release.yml`, which:

- fails if the tag, `src/edepth/_version.py` and the `CHANGELOG.md` section do not all agree,
- runs the test suite,
- builds the sdist and wheel (`twine check`),
- creates the GitHub Release with the changelog section as the notes and the build files attached.

A stable tag (`v2.0.1`) is marked **Latest**. A tag with a suffix (`v2.1.0-rc1`) is published as a **pre-release**
and never becomes Latest. To release a pre-release, put the base version in `_version.py` (`2.1.0`) and tag `v2.1.0-rc1`.

If the workflow fails, fix the problem, delete the tag (`git push --delete origin v2.0.1 && git tag -d v2.0.1`),
and tag again.
