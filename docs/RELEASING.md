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

## Publishing to PyPI (one-time setup)

The release workflow can publish to PyPI with *trusted publishing* (OpenID Connect), so no API token is stored in
GitHub. It is **off until you set it up**; the GitHub Release works without it.

1. On pypi.org, create an account and open *Your projects > Publishing > Add a new pending publisher*:
   project name `edepth`, owner `eulercodes`, repository `edepth`, workflow `release.yml`, environment `pypi`.
   (When this was written the name `edepth` was unclaimed; check again before relying on it.)
2. On GitHub, create an environment named `pypi` (Settings > Environments). Adding yourself as a required reviewer
   gives you a manual approval step before every upload.
3. Set the repository variable `PUBLISH_TO_PYPI` to `true` (Settings > Secrets and variables > Actions > Variables).
4. Push a stable tag as usual. The `pypi` job runs after the GitHub Release job succeeds, using the same built files.

Rules baked into the workflow:

- Pre-release tags (`v2.1.0-rc1`) are **never** uploaded: their wheel would carry the plain `2.1.0` version and claim the
  final release's number on PyPI.
- PyPI refuses to re-upload a version, so a failed or wrong release is fixed by releasing the next patch version, not by
  re-tagging.
- The README is the PyPI page, so it uses absolute URLs (`tests/test_readme_links.py` enforces this).
- CI's `package` job builds the wheel, runs `twine check --strict` and installs it in a clean virtualenv on every push.

Until the first upload, do not put `pip install edepth` in the README or add a PyPI badge.
