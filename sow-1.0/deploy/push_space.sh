#!/usr/bin/env bash
# Assemble and push the chat Space to Hugging Face.
#
# The Space needs the inference engine and the tokenizer, but keeping a second copy of
# them under deploy/space-docker/ would let the Space drift away from what the trainer and
# the CLI actually run. So deploy/space-docker/ holds only what is Space-specific (app.py,
# Dockerfile, requirements.txt, README.md) and this script stages it together with the
# engine sources copied straight out of engines/ at push time.
#
# deploy/space/ next to it is a different app — the ZeroGPU Space, which runs on the Gradio
# SDK and carries its own trimmed engine. This script does not touch it.
#
# The checkpoint is NOT uploaded: the Space downloads it from the relay repo at startup,
# so a restart is enough to serve a newer one (see deploy/space-docker/README.md).
#
#   deploy/push_space.sh                        push to the default Space, creating it private
#   SPACE=me/other deploy/push_space.sh         push somewhere else
#   PRIVATE=0 deploy/push_space.sh              create it public instead (ignored if it exists)
set -euo pipefail

SPACE="${SPACE:-tritueviet/sow-ternary-chat}"
HARDWARE="${HARDWARE:-cpu-basic}"
PRIVATE="${PRIVATE:-1}"

cd "$(dirname "$0")/.."
ROOT=$(pwd)
SRC=$ROOT/engines

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

command -v hf >/dev/null || { echo "hf CLI not found — pip install 'huggingface_hub[cli]'" >&2; exit 1; }

say "staging"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

cp "$ROOT"/deploy/space-docker/{app.py,Dockerfile,requirements.txt,README.md} "$STAGE/"
# Everything the engine needs at inference time. sow_ternary_train.py is deliberately not
# here: it pulls in the training stack and the Space never calls it.
cp "$SRC"/sow_ternary/sow_ternary_{infer,chat_session,packed_io,quant}.py "$STAGE/"
mkdir -p "$STAGE/tokenizer"
# The vocab is parsed by character offset and every line ends CRLF (see .gitattributes) —
# cp keeps the bytes verbatim, which is the whole requirement.
cp "$SRC"/tokenizer/sow_tokenizer.py "$SRC"/tokenizer/sow_vocab.txt "$STAGE/tokenizer/"

say "compile check"
python3 -m compileall -q "$STAGE"
find "$STAGE" -name __pycache__ -type d -exec rm -rf {} +
( cd "$STAGE" && ls -la && du -sh . )

# `hf upload` creates the Space when it is missing (honouring --private) and commits into
# it when it already exists, so there is no separate create step to keep in sync.
#
# Only creation is behind the paywall: since mid-2026 a Docker or Gradio Space on free
# cpu-basic needs PRO on a user account, or Team/Enterprise on an org, while committing to
# a Space that already exists stays free. A new Space therefore comes up on cpu-basic (the
# free default) and $HARDWARE is only worth setting by hand for a paid flavour.
say "uploading to $SPACE"
upload=(hf upload "$SPACE" "$STAGE" . --repo-type space
        --commit-message "sow-ternary chat Space from $(git rev-parse --short HEAD)"
        --commit-description "engine copied from engines/ at $(git rev-parse HEAD)")
[ "$PRIVATE" = "1" ] && upload+=(--private) || upload+=(--no-private)

if ! "${upload[@]}"; then
  cat >&2 <<'MSG'

Upload failed. If the error above is HTTP 402, the Space does not exist yet and the
account cannot create one: a Docker or Gradio Space on free cpu-basic now requires PRO on
a user account, or a Team/Enterprise plan on an organisation. Static Spaces are still
free, but this app needs a server-side torch process, so static is not an option.

Three ways forward:
  * push into a Space that already exists:  SPACE=owner/existing-space deploy/push_space.sh
  * subscribe, then re-run this script unchanged
  * skip HF and run the image anywhere that takes a container — the Dockerfile is the
    same one the Space builds:
        cp -r <staged files> ./ctx && docker build -t sow-chat-cpu ./ctx
        docker run -p 7860:7860 sow-chat-cpu
MSG
  exit 1
fi

say "done"
echo "https://huggingface.co/spaces/$SPACE"
echo "build log: https://huggingface.co/spaces/$SPACE?logs=build"
