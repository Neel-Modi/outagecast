#!/usr/bin/env bash
# v2: copy the committed code tree to Delta through the bridge (until a GitHub remote exists).
# Sends a tar.gz as base64, unpacks into /scratch/YOUR_ACCOUNT/$USER/v2/code, writes COMMIT.
# The v1 copy in /scratch/YOUR_ACCOUNT/$USER/code is never touched (Checkpoint A, DECISIONS D-015).
set -e
cd "$(dirname "$0")/.."
h=$(git rev-parse --short HEAD)
b=$(git archive --format=tar.gz HEAD | base64 -w0)
tools/dsend.sh "mkdir -p /scratch/YOUR_ACCOUNT/\$USER/v2/code && cd /scratch/YOUR_ACCOUNT/\$USER/v2/code && echo $b | base64 -d | tar -xzf - && echo $h > COMMIT && echo pushed $h to v2/code" 180
