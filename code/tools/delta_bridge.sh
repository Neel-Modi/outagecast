#!/usr/bin/env bash
# One interactive Delta login (password + Duo typed by the user), then a command queue.
# Commands appended to ~/.delta_bridge/in run in a single login shell on Delta;
# all output goes to ~/.delta_bridge/out. Close the window (or Ctrl-C) to end it.
# Needed because neither Git Bash OpenSSH nor Windows OpenSSH supports ControlMaster
# on this machine (see docs/00_ENVIRONMENT.md).
#
# Only ONE bridge may run at a time. Two bridges both read ~/.delta_bridge/in, so every
# command runs twice on Delta (this happened on 2026-10-10: a PowerShell and a Git Bash
# bridge were open together). A lock file stops a second copy before it touches the queue.
set -u
B="$HOME/.delta_bridge"
LOCK="$B/bridge.pid"
mkdir -p "$B"
if [ -f "$LOCK" ]; then
  old="$(cat "$LOCK" 2>/dev/null)"
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    echo "A Delta bridge is already running (pid $old). Use that window, or close it first."
    echo "If you are sure no bridge is open, delete $LOCK and try again."
    exit 1
  fi
  echo "Removing a stale lock from an earlier bridge (pid $old)."
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT INT TERM HUP
: > "$B/in"
: > "$B/out"
echo "Delta bridge: log in below (password, then Duo). Leave this window open."
echo "After Duo the window stays quiet. That is normal: output goes to $B/out."
tail -n0 -F "$B/in" 2>/dev/null | ssh -o ControlMaster=no -o ControlPath=none \
    -o ServerAliveInterval=60 -o RequestTTY=no delta 'cd ~ && echo __BRIDGE_READY__ $(hostname) $(pwd); exec bash -l' >> "$B/out" 2>&1
echo "Delta bridge closed (ssh exit $?)."
