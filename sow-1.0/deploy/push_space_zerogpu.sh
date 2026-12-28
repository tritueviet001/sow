#!/usr/bin/env bash
# Push the ZeroGPU Gradio Space (deploy/space/) to Hugging Face.
#
# Not `hf upload`: its CLI always calls create_repo(space_sdk="gradio", exist_ok=True)
# before touching any files (see huggingface_hub/cli/upload.py), and that 402-gates on
# the Docker/Gradio cpu-basic paywall even against a Space that already exists — the same
# pitfall deploy/push_space_static.sh works around. This script uses
# HfApi().upload_folder() directly, which has no such forced-create step.
#
# deploy/space/ ships its own engine/ copy (unlike deploy/space-docker/, which is staged
# from engines/ at push time) — see deploy/space/app.py's docstring — so this script just
# uploads the folder as-is, minus the Dockerfile (that one is for self-hosting outside
# Spaces, per its own comment, and ZeroGPU needs the Gradio SDK, not Docker) and any
# __pycache__ left over from a local test run.
#
# The checkpoint is NOT uploaded: the Space downloads it from the relay repo at startup
# (see MODEL_REPO in app.py), so a restart is enough to serve a newer one.
#
#   deploy/push_space_zerogpu.sh                      push to the default Space
#   SPACE=me/other deploy/push_space_zerogpu.sh       push somewhere else
#   SQUASH=1 deploy/push_space_zerogpu.sh             also squash Space history to one commit
set -euo pipefail

SPACE="${SPACE:-tritueviet/sow-ternary-mini-chat}"
SQUASH="${SQUASH:-0}"

cd "$(dirname "$0")/.."
SRC="deploy/space"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

find "$SRC" -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

say "uploading to $SPACE"
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
url = api.upload_folder(
    repo_id='$SPACE', repo_type='space', folder_path='$SRC',
    ignore_patterns=['Dockerfile', '**/__pycache__/**'],
    commit_message='sow-ternary ZeroGPU Space from $(git rev-parse --short HEAD)',
)
print(url)
if $SQUASH:
    api.super_squash_history(repo_id='$SPACE', repo_type='space')
    print('squashed history to one commit')
"

say "done"
echo "https://huggingface.co/spaces/$SPACE"
