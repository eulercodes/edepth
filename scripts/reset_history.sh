#!/usr/bin/env bash
# Collapse a repository's history into ONE commit while keeping the same GitHub repo
# (so stars, watchers, forks, issues and settings survive).
#
#   scripts/reset_history.sh [--push] [--branch main] [--message "..."]
#
# Run it inside a clone whose working tree already holds the files you want to keep.
# Without --push nothing leaves your machine: you get a local branch to inspect first.
set -euo pipefail

PUSH=0; BRANCH=""; MSG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --push) PUSH=1 ;;
    --branch) BRANCH="$2"; shift ;;
    --message) MSG="$2"; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac; shift
done

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "not a git repository" >&2; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo "working tree is not clean - commit or stash first" >&2; exit 1; }
BRANCH="${BRANCH:-$(git symbolic-ref --short HEAD)}"
REMOTE="$(git remote | head -n1 || true)"
OLD_COUNT="$(git rev-list --count HEAD)"
STAMP="$(date +%Y%m%d-%H%M%S)"

# 1) Safety net: a full mirror of the current repository (all branches, tags, PR refs we can see)
if [[ -n "$REMOTE" ]]; then
  BACKUP="../$(basename "$PWD")-backup-$STAMP.git"
  git clone --mirror "$(git remote get-url "$REMOTE")" "$BACKUP" >/dev/null 2>&1 \
    || git clone --mirror . "$BACKUP" >/dev/null
else
  BACKUP="../$(basename "$PWD")-backup-$STAMP.git"; git clone --mirror . "$BACKUP" >/dev/null
fi
echo "backup written to $BACKUP  ($OLD_COUNT commits)"

# 2) Credit everyone who committed: Co-authored-by trailers from the old history
CO="$(git log --format='%aN <%aE>' | sort -u | grep -v -i 'noreply@github.com>$' || true)"
CO+=$'\n'"$(git log --format='%aN <%aE>' | sort -u | grep -i 'noreply@github.com>$' || true)"
TRAILERS="$(printf '%s\n' "$CO" | sed '/^$/d' | sort -u | sed 's/^/Co-authored-by: /')"

if [[ -z "$MSG" ]]; then
  MSG="edepth 2.0: DINOv2 + DPT monocular depth estimation

Clean-slate release. The 1.x prototype history (${OLD_COUNT} commits) was collapsed into this
commit; see docs/REVIEW.md for what changed and why."
fi

# 3) New root commit with the current tree
TMP="fresh-$STAMP"
git checkout --orphan "$TMP" >/dev/null 2>&1
git add -A
git commit -q -m "$MSG" -m "$TRAILERS"
git branch -M "$BRANCH"
echo "created single commit on '$BRANCH' (was $OLD_COUNT commits): $(git rev-parse --short HEAD)"
git log --stat --oneline -1 | tail -3

if [[ $PUSH -eq 1 ]]; then
  [[ -n "$REMOTE" ]] || { echo "no remote configured" >&2; exit 1; }
  read -r -p "Force-push '$BRANCH' to $REMOTE and DISCARD its old history? type 'reset' to continue: " ans
  [[ "$ans" == "reset" ]] || { echo "aborted - nothing pushed"; exit 1; }
  git push --force-with-lease "$REMOTE" "$BRANCH"
  echo "pushed. Next: delete/recreate old tags & releases, see docs/HISTORY_RESET.md"
else
  echo "nothing pushed. Inspect it, then:  git push --force-with-lease origin $BRANCH"
fi
