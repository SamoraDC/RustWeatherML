#!/usr/bin/env bash
# Run only after the forecast, from the exact main revision used for inference.
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true && ${GITHUB_REPOSITORY:-} == SamoraDC/RustWeatherML &&
   ${GITHUB_REF:-} == refs/heads/main && $(git rev-parse HEAD) == "${GITHUB_SHA:-}" ]] || {
  echo "Only a main forecast can publish." >&2
  exit 2
}
git diff --cached --quiet || { echo "Unexpected staged changes." >&2; exit 2; }
model=$(python3 -I -B production/gate.py active)
case "$model" in
  v2)
    python3 -I -B production/v2_check.py
    git add -- README.md data/predictions data/monitoring_history
    git add -u -- docs/dashboard
    ;;
  v3|v4)
    python3 -I -B production/gate.py validate
    git add -- README.md assets/outlook-brazil.svg assets/outlook-world.svg "data/releases/$model"
    ;;
  *) exit 2 ;;
esac
if git diff --cached --quiet; then
  echo "Nothing changed."
  exit 0
fi
export GIT_AUTHOR_NAME=SamoraDC GIT_COMMITTER_NAME=SamoraDC
email=${SAMORADC_GIT_EMAIL:-134973627+SamoraDC@users.noreply.github.com}
[[ $email =~ ^[^[:space:]@\<\>]+@[^[:space:]@\<\>]+$ ]] || exit 2
export GIT_AUTHOR_EMAIL="$email" GIT_COMMITTER_EMAIL="$email"
git commit --quiet -m "weather: $model predictions run $(date -u +%Y-%m-%dT%HZ) [ci skip]"
[[ $(git show -s --format='%an %cn' HEAD) == 'SamoraDC SamoraDC' ]]
[[ $(git show -s --format='%ae %ce' HEAD) == "$email $email" ]]
if git show -s --format='%B' HEAD | grep -qi '^Co-authored-by:'; then exit 2; fi
# A concurrent deployment or a newer forecast must never receive this run's outputs.
git push origin HEAD:refs/heads/main
