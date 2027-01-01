#!/usr/bin/env bash
# Usage: dsend.sh 'command' [timeout_seconds]
# Sends one command through the open delta_bridge session and prints its output.
# Exits 3 (and prints a warning) if the command ran more than once, which means more
# than one bridge is reading the queue. Do not submit jobs until only one bridge is left.
B="$HOME/.delta_bridge"
if [ -f "$B/bridge.pid" ] && ! kill -0 "$(cat "$B/bridge.pid" 2>/dev/null)" 2>/dev/null; then
  echo "dsend: the bridge recorded in $B/bridge.pid is not running. Start code/tools/delta_bridge.sh in ONE terminal." >&2; exit 2
fi
id="$(date +%s%N)"
start=$(wc -c < "$B/out")
t=${2:-60}
# The command runs in the background on Delta with its output in ~/.dsend (home is not on /work/hdd), and the
# bridge shell waits at most t-5 seconds. A command stuck on a hung file system (NCSA /work/hdd outage,
# 2026-10-16) then no longer blocks every later command; it is reported as TIMEOUT and left running.
w=$(( t > 10 ? t - 5 : t ))
L="~/.dsend/$id.log"
printf 'mkdir -p ~/.dsend; ( { %s\n} </dev/null > %s 2>&1; echo "__RC $?" >> %s ) & for _i in $(seq 1 %s); do grep -q "^__RC" %s 2>/dev/null && break; sleep 1; done; cat %s; grep -q "^__RC" %s || echo "dsend: TIMEOUT after %ss, command left running on Delta"; echo "__END_%s"\n' \
  "$1" "$L" "$L" "$w" "$L" "$L" "$L" "$w" "$id" >> "$B/in"
for ((i=0; i<t*4; i++)); do
  if tail -c +$((start+1)) "$B/out" | grep -q "__END_$id"; then
    sleep 1   # give a duplicate run time to show up
    tail -c +$((start+1)) "$B/out" | sed -n "1,/__END_$id/p"
    n=$(tail -c +$((start+1)) "$B/out" | grep -c "__END_$id")
    if [ "$n" -gt 1 ]; then
      echo "dsend: WARNING the command ran $n times. More than one bridge is reading the queue. Close the extra one before sending anything else." >&2
      exit 3
    fi
    exit 0
  fi
  sleep 0.25
done
echo "dsend: no END marker after ${t}s (command may still be running)"; tail -c +$((start+1)) "$B/out"; exit 1
