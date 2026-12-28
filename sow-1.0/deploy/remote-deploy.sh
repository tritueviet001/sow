#!/usr/bin/env bash
# Run ON the server by the deploy job, piped in over ssh with the target sha as $1.
#
# Ordered so that a failure leaves the previous version serving: the new code is fetched
# and checked before the service is touched, and if the restarted service does not come
# back healthy the checkout is rolled back and restarted on the old commit.
set -euo pipefail

APP_DIR=/opt/sow-v1.1
TARGET_SHA="${1:-origin/main}"
HEALTH=http://127.0.0.1:8080/api/health

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

cd "$APP_DIR"
PREVIOUS_SHA=$(git rev-parse HEAD)
say "deploying $TARGET_SHA (currently $PREVIOUS_SHA)"

say "fetching"
git fetch --quiet origin main
git -c advice.detachedHead=false checkout --quiet --force "$TARGET_SHA"
git rev-parse HEAD

say "dependencies"
# Only reinstall when the requirements actually moved: a no-op pip run on this box costs
# most of a minute and the service is down for that whole time otherwise.
if ! git diff --quiet "$PREVIOUS_SHA" "$TARGET_SHA" -- requirements.txt 2>/dev/null; then
  echo "requirements.txt changed — reinstalling"
  .venv/bin/pip install -q "fastapi>=0.110" "uvicorn[standard]>=0.27"
  .venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch numpy
  # For deploy/takeover_from_kaggle.py. Pinned out of the torch index on purpose: that
  # index does not carry them.
  .venv/bin/pip install -q "huggingface_hub>=0.24" hf_transfer
else
  echo "requirements.txt unchanged — skipping"
fi

say "compile check before restarting"
.venv/bin/python -m compileall -q app engines

say "restarting"
sudo systemctl restart sow

say "waiting for health"
for i in $(seq 1 30); do
  body=$(curl -fsS --max-time 5 "$HEALTH" 2>/dev/null || true)
  if [ -n "$body" ] && printf '%s' "$body" | grep -q "${TARGET_SHA:0:12}"; then
    echo "healthy on ${TARGET_SHA:0:12}: $body"
    exit 0
  fi
  sleep 2
done

say "FAILED — rolling back to $PREVIOUS_SHA"
git -c advice.detachedHead=false checkout --quiet --force "$PREVIOUS_SHA"
sudo systemctl restart sow
sleep 5
curl -fsS --max-time 5 "$HEALTH" || true
echo
echo "deploy failed and was rolled back; last 40 log lines:"
sudo systemctl status sow --no-pager -n 40 || true
exit 1
