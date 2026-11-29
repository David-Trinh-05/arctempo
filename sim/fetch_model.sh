#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=79a68d43c43bf2a2b281495be4c0fe7759506db2
repo=.vendor/menagerie
if [[ ! -d "$repo/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git "$repo"
fi
git -C "$repo" sparse-checkout set franka_emika_panda
if [[ "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]]; then
    git -C "$repo" fetch --depth=1 origin "$revision"
fi
git -C "$repo" checkout --detach "$revision"
