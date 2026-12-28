#!/usr/bin/env bash
# Push the WebGPU static Space (deploy/space-static/) to Hugging Face.
#
# Unlike deploy/push_space.sh / the Docker Space, this one is sdk: static — plain HTML/
# JS, no server, so no torch, no Dockerfile, no ZeroGPU. That also means it does not hit
# the Docker/Gradio cpu-basic paywall: static Spaces stay free to create.
#
# Weights are NOT part of this upload — js/chat.js fetches sow-ternary-web.bin and
# sow_vocab.json straight from the model repo (tritueviet/sow-ternary-mini-identity-relay)
# at runtime. Run deploy/export_web_weights.py separately (and upload its output to that
# model repo by hand) to publish a new checkpoint; this script only ever touches the
# Space's own static files.
#
#   deploy/push_space_static.sh                      push to the default Space, private
#   SPACE=me/other deploy/push_space_static.sh       push somewhere else
#   PRIVATE=0 deploy/push_space_static.sh             create it public instead
set -euo pipefail

SPACE="${SPACE:-tritueviet/sow-ternary-chat-webgpu}"
PRIVATE="${PRIVATE:-1}"

cd "$(dirname "$0")/.."
SRC="deploy/space-static"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

command -v hf >/dev/null || { echo "hf CLI not found — pip install 'huggingface_hub[cli]'" >&2; exit 1; }

# `hf upload` on a brand-new space repo creates it via the same create_repo call the
# Docker/Gradio Space hits the PRO paywall on, defaulting the SDK before it ever reads
# this folder's README front-matter — so a static Space has to be created explicitly
# with --space-sdk static first. --exist-ok makes this a no-op once the Space is there.
say "ensuring $SPACE exists (sdk: static)"
create=(hf repo create "$SPACE" --repo-type space --space-sdk static --exist-ok)
[ "$PRIVATE" = "1" ] && create+=(--private)
"${create[@]}"

say "uploading to $SPACE"
# Not `hf upload`: its CLI always calls create_repo(space_sdk="gradio", exist_ok=True)
# first (see huggingface_hub/cli/upload.py), and the 402 paywall check runs before the
# exist_ok short-circuit — so it 402s even against a Space that already exists as
# static. HfApi().upload_folder() skips that forced-gradio create_repo call entirely.
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
url = api.upload_folder(
    repo_id='$SPACE', repo_type='space', folder_path='$SRC',
    ignore_patterns=['tools/*'],
    commit_message='sow-ternary WebGPU static Space from $(git rev-parse --short HEAD)',
)
print(url)
"

say "done"
echo "https://huggingface.co/spaces/$SPACE"
