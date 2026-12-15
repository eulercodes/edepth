# Resetting the commit history without losing stars

**Short answer:** keep the *same* GitHub repository and replace the history of its default branch with a single new
root commit. Stars, watchers, forks, issues, discussions, the repo URL and its settings belong to the repository, not to
commits, so they all survive. **Do not delete and recreate the repo** - that is the one action that loses your stars.

The commit count, the contributors graph and the `git blame` history *do* reset. That is the point, but decide
consciously (see "What you give up").

## Recommended procedure (about 10 minutes)

```bash
# 0. Preconditions: you can push to main; branch protection allows force-push (Settings -> Branches), or is off.

# 1. Fresh clone, so nothing local is lost
git clone https://github.com/eulercodes/edepth.git edepth-work && cd edepth-work

# 2. Replace the working tree with the 2.0 files (keep .git; remove everything else, copy the new tree in)
git rm -rq . && git clean -fdxq
cp -r /path/to/edepth-v2/. .          # the new project, without a .git directory

# 3. Collapse history into one commit - the script makes a mirror backup first, adds
#    Co-authored-by trailers for everyone in the old history, and pushes only if you ask it to
scripts/reset_history.sh                # builds the single commit locally, pushes nothing
git log --stat                          # inspect: exactly one commit, the tree you expect
scripts/reset_history.sh --push         # (re-run on a fresh clone if you already built it) asks you to type 'reset'

# 4. Clean up what still points at the old history
gh release list ; gh release delete <tag> --cleanup-tag --yes     # old releases / tags
git push origin --delete legacy-x 2>/dev/null || true              # any other long-lived branches you do not want

# 5. Tag the new start
git tag -a v2.0.0 -m "edepth 2.0" && git push origin v2.0.0
scripts/github_setup.sh                                             # description, topics, labels
```

If you prefer doing it by hand, the core of the script is:

```bash
git checkout --orphan fresh
git add -A
git commit -m "edepth 2.0" -m "Co-authored-by: Name <id+login@users.noreply.github.com>"
git branch -M main
git push --force-with-lease origin main
```

## What survives and what does not

| Survives | Does not |
|---|---|
| Stars (43), watchers, forks, the URL, description, topics, social preview | Commit count and `git log` / `git blame` history on `main` |
| Issues, discussions, labels, milestones | Contributor graph (rebuilt from the new commit; use `Co-authored-by` trailers for credit) |
| Closed pull requests as pages (#1-#11) | Their commits on `main`; PR pages still render but "merged commit" links lead to commits no branch contains |
| Releases and tags *if you keep them* | Tags that point at old commits are misleading - delete or recreate them |
| Stars-based rankings, "used by" links | Existing clones and forks keep the old history; they will have an unrelated history from yours, and a `git pull` for them needs `git fetch && git reset --hard origin/main` |

## Caveats you should know about

1. **The old commits are not instantly gone.** GitHub keeps unreachable commits that are still referenced, in
   particular by the hidden `refs/pull/N/head` refs of your 11 merged PRs. Anyone with an old SHA can still open it
   at `github.com/eulercodes/edepth/commit/<sha>`, and forks keep a full copy. For ordinary "clean slate" purposes
   that is fine. To make old commits unreachable (for example because a secret was committed) you must contact
   GitHub Support and ask them to remove cached views and run garbage collection - and **rotate the secret anyway**,
   because rewriting history never un-leaks it.
2. **Git LFS.** 1.x routed `checkpoints/*.pt` through LFS. LFS objects live in separate storage and keep counting
   against your quota after a history rewrite; they are removed only through Settings or Support. The 2.0 tree has no
   LFS rules (checkpoints belong in Releases or the Hugging Face Hub).
3. **Credit.** The old history includes other people (for example the `Hosseinsolymanzadeh` pull requests). Squashing
   removes their authorship from the graph. The script adds `Co-authored-by:` trailers using the addresses in the old
   history; if you do not want to publish those e-mails, replace them with GitHub no-reply addresses
   (`<id>+<login>@users.noreply.github.com`) before pushing. It is also good manners to tell them first.
4. **License.** The 1.x repository had no LICENSE file; 2.0 adds MIT. Code written by collaborators was contributed
   without a stated license, so confirm they are fine with it (a short comment on a PR or issue is enough), or
   choose another license before publishing.
5. **Branch protection** can block force-pushes. Disable it for the push, then re-enable it.
6. **Open pull requests** against the old `main` will no longer have a common base and cannot be merged; close them.

## Keeping the old history for yourself

- The script writes a full mirror (`../<repo>-backup-<timestamp>.git`). Keep it somewhere safe.
- If you want it public but out of the way, push the old tip to a branch (`git push origin <old-sha>:refs/heads/legacy/v1`
  before you force-push). The default branch's commit count then shows 1 while the history stays reachable. This
  gives up the "really gone" property from caveat 1.

## Alternatives

- **Squash only the noisy part**: `git rebase -i --root` keeps meaningful commits and keeps authorship. Slower, and
  with 130 mostly mechanical commits and merge commits not worth it.
- **Do nothing and add a `v2` branch**: keeps everything, but then the count stays at 130 on the default branch.
