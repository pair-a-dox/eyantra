#!/usr/bin/env bash
# Pre-evaluation rehearsal, CAMERA ONLY. Run it by hand in the lab terminal BEFORE pressing Start in the
# Evaluation tab. It never touches the portal and never presses anything; it only runs our own launch
# file for about 25 s and reads /tf. It ends with PASS or FAIL.
#
#   bash ~/ws/src/sc_task4a/tools/pre_eval_check.sh
#
# Checks: (1) our workspace is sourced and the package is built, (2) no old ore node is running,
# (3) the launch starts and prints the v10c start line, (4) all six frames reach /tf, (5) every
# one is at the same height 0.10-0.22 m (one flat plane), (6) the six positions are stable
# over the last seconds, (7) the node log has no 'still waiting' warning.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$HERE/notes/pre_eval_$(date +%H%M%S).txt"
mkdir -p "$HERE/notes"
NAMES="azurite_ore_1 azurite_ore_2 malachite_ore_1 malachite_ore_2 vanadinite_ore_1 vanadinite_ore_2"
fail=0
say() { echo "$*" | tee -a "$LOG"; }
bad() { say "FAIL: $*"; fail=1; }

say "pre_eval_check $(date)  commit: $(git -C "$HERE" log -1 --oneline 2>/dev/null || echo unknown)"

# (1) package built and sourced
if ! ros2 pkg executables sc_task4a 2>/dev/null | grep -q ore_perception_4a; then
  say "STOP: package sc_task4a not found. Run:  cd ~/ws && colcon build --packages-select sc_task4a && source install/setup.bash"
  exit 1
fi

# (2) no old node
if ros2 node list 2>/dev/null | grep -q ore_perception_node; then
  say "STOP: an ore_perception_node is already running (a Ctrl+Z job?). Stop it with Ctrl+C (or: kill -9 %1 %2) and run this again."
  exit 1
fi

# (3) start our launch exactly as the Evaluation tab does
NODELOG="$HERE/notes/pre_eval_node_$(date +%H%M%S).txt"
ros2 launch sc_task4a task4a.launch.py >"$NODELOG" 2>&1 </dev/null &
LPID=$!
say "launch started (pid $LPID), waiting 15 s ..."
sleep 15
grep -q "Task 4A ore perception v10" "$NODELOG" && grep -q "flatten=True" "$NODELOG" \
  || bad "the v10 start line (flatten=True) is missing: this is not the v10 build. Rebuild: cd ~/ws && colcon build --packages-select sc_task4a && source install/setup.bash"

# (4)+(5) read each frame from /tf
declare -A Z
for n in $NAMES; do
  OUTP=$(timeout --foreground -s INT -k 5 6 ros2 run tf2_ros tf2_echo base_link "$n" 2>&1 </dev/null | grep -m1 "Translation")
  if [ -z "$OUTP" ]; then bad "frame $n is not on /tf"; continue; fi
  say "$n  $OUTP"
  Z[$n]=$(echo "$OUTP" | sed -E 's/.*\[([-0-9.]+), *([-0-9.]+), *([-0-9.]+)\].*/\3/')
done
ZLIST="${Z[@]:-}"
if [ -n "$ZLIST" ]; then
  python3 - "$ZLIST" <<'PY' || bad "heights are not one flat plane 0.10-0.22 m: $ZLIST"
import sys
z=[float(x) for x in sys.argv[1].split()]
ok=len(z)==6 and all(0.10<=v<=0.22 for v in z) and max(z)-min(z)<0.01
sys.exit(0 if ok else 1)
PY
fi

# (6) stability: last two log lines (5 s apart) must agree within 1 cm on every ore
sleep 6
python3 - "$NODELOG" <<'PY' | tee -a "$LOG"
import re,sys
lines=[l for l in open(sys.argv[1],errors='ignore') if ' ores |' in l]
if len(lines)<2: print('FAIL: fewer than two status lines in the node log'); sys.exit(1)
def parse(l):
    return {k:(float(x),float(y)) for k,x,y in re.findall(r'(\w+_ore_\d)=\(([-\d.]+),([-\d.]+),',l)}
a,b=parse(lines[-2]),parse(lines[-1])
if len(b)!=6: print('FAIL: last status line has',len(b),'ores, want 6'); sys.exit(1)
d=max(((a[k][0]-b[k][0])**2+(a[k][1]-b[k][1])**2)**.5 for k in b if k in a)
print('max change of any ore between the last two log lines: %.1f mm'%(d*1e3))
if d>0.01: print('FAIL: positions not stable'); sys.exit(1)
PY
[ ${PIPESTATUS[0]} -eq 0 ] || fail=1

# (7) warnings
if grep -q "still waiting for" <(tail -n 6 "$NODELOG"); then bad "node still waiting for camera_info/depth/tf"; fi
if grep -q "no usable colour frame" "$NODELOG"; then bad "the camera stream went quiet during the check (tell the lab staff if it repeats)"; fi

# stop with Ctrl+C equivalent
kill -INT "$LPID" 2>/dev/null; sleep 3; kill -0 "$LPID" 2>/dev/null && { kill -TERM "$LPID"; sleep 2; }
wait "$LPID" 2>/dev/null
if ros2 node list 2>/dev/null | grep -q ore_perception_node; then bad "ore_perception_node is still running after the check: stop it before pressing Start"; fi

if [ $fail -eq 0 ]; then say "PASS: six frames on /tf, one flat plane, stable, nothing left running. Safe to press Start in the Evaluation tab."
else say "FAIL: do NOT start the evaluation yet. Send me $NODELOG and $LOG. Fallback: git checkout v9-live, rebuild, run this script again."; fi
say "log files: $LOG  $NODELOG"
exit $fail
