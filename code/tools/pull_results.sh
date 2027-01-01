#!/usr/bin/env bash
# v2: copy small result files from Delta (/scratch/YOUR_ACCOUNT/$USER/v2/<path> ...) into the local folder results/v2/
# through the bridge (tar.gz as base64). Usage (from the project folder): code/tools/pull_results.sh results/labels figs ...
# Paths are relative to v2/; "results/x" lands in results/v2/x, anything else in results/v2/<path>.
set -e
cd "$(dirname "$0")/../.."
tmp="${TMPDIR:-/tmp}/pull_$$"
mkdir -p "$tmp"
args=""
for p in "$@"; do args="$args $p"; done
code/tools/dsend.sh "cd /scratch/YOUR_ACCOUNT/\$USER/v2 && echo B64START && tar -czf - $args | base64 -w0 && echo && echo B64END" 300 > "$tmp/out"
sed -n '/^B64START$/,/^B64END$/p' "$tmp/out" | sed '1d;$d' | tr -d '\n\r' | base64 -d > "$tmp/x.tgz"
mkdir -p "$tmp/x" results/v2
tar --force-local -xzf "$tmp/x.tgz" -C "$tmp/x"
if [ -d "$tmp/x/results" ]; then cp -r "$tmp/x/results/." results/v2/; rm -rf "$tmp/x/results"; fi
cp -r "$tmp/x/." results/v2/ 2>/dev/null || true
rm -rf "$tmp"
echo "pulled:$args"
