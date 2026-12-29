#!/usr/bin/env bash
# Existing forecast job only. Never deploy models or research files.
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true && ${GITHUB_REF_TYPE:-} == branch ]] || {
  echo "Publishing is restricted to the forecast job." >&2
  exit 2
}
[[ $# == 5 && $2 == README.md && $3 == assets && $4 == data/predictions && $5 == data/monitoring_history ]] || {
  echo "Unexpected forecast paths." >&2
  exit 2
}
message=$1
shift
branch=${GITHUB_REF_NAME:?}
git check-ref-format --branch "$branch" >/dev/null
[[ $message =~ ^weather:\ predictions\ run\ [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}Z\ \[ci\ skip\]$ ]] || exit 2
email=${SAMORADC_GIT_EMAIL:?Set a verified address for SamoraDC in repository variables}
[[ $email =~ ^[^[:space:]@\<\>]+@[^[:space:]@\<\>]+$ ]] || exit 2
export GIT_AUTHOR_NAME=SamoraDC GIT_COMMITTER_NAME=SamoraDC
export GIT_AUTHOR_EMAIL="$email" GIT_COMMITTER_EMAIL="$email"

git diff --cached --quiet || { echo "Unexpected staged changes." >&2; exit 2; }
git add -- "$@"
if git diff --cached --quiet; then
  echo "Nothing changed."
  exit 0
fi
git commit --quiet -m "$message"
# Keep a newer run or an independent edit intact on conflict.
for attempt in 1 2 3; do
  [[ $(git show -s --format='%an %cn' HEAD) == 'SamoraDC SamoraDC' ]] || exit 2
  [[ $(git show -s --format='%ae %ce' HEAD) == "$email $email" ]] || exit 2
  if git show -s --format='%B' HEAD | grep -qi '^Co-authored-by:'; then exit 2; fi
  if git push origin "HEAD:$branch"; then
    exit 0
  fi
  if [[ $attempt == 3 ]]; then break; fi
  git fetch --deepen=100 origin "$branch"
  if ! git rebase FETCH_HEAD; then
    git rebase --abort
    echo "Remote forecast changed. Schedule a fresh forecast." >&2
    exit 1
  fi
  sleep "${PUBLISH_PAUSE:-5}"
done
echo "Could not push after 3 attempts." >&2
exit 1
