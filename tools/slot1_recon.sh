#!/usr/bin/env bash
# Slot 1 reconnaissance, CAMERA ONLY. A team member runs it by hand in the lab terminal after
# joining the slot and accepting the safety rules. It only reads topics; nothing moves.
#
#   bash tools/slot1_recon.sh [bag_name] [seconds]      e.g.  bash tools/slot1_recon.sh slot1_a 8
#
# Order: (1) wait for the camera topics, (2) RECORD THE BAG FIRST (it is the one thing we cannot
# lose), (3) write down the camera facts. The facts go to notes/<bag_name>_facts.txt (small, kept
# between slots). The bag goes to ~/ws/ros2bag/ (wiped at the end of the slot: download it from
# VS Code first).
set -u
NAME=${1:-slot1_a}
SECS=${2:-8}
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$HERE/notes"
FACTS="$OUT/${NAME}_facts.txt"
BAG="$HOME/ws/ros2bag/$NAME"
COLOR=/camera/camera/color/image_raw
DEPTH=/camera/camera/aligned_depth_to_color/image_raw
INFO=/camera/camera/color/camera_info
mkdir -p "$OUT" "$HOME/ws/ros2bag"

# The camera topics only exist after Join + the safety rules (lab) or once the world is running
# (simulator). Wait up to 20 s for them, then stop with a clear message instead of wasting the slot.
ok=0
for i in $(seq 1 10); do
  LIST=$(timeout 5 ros2 topic list 2>/dev/null)
  if echo "$LIST" | grep -qx "$COLOR" && echo "$LIST" | grep -qx "$DEPTH"; then ok=1; break; fi
  echo "waiting for the camera topics ($i/10) ..."; sleep 2
done
if [ "$ok" -ne 1 ] && [ "${FORCE:-0}" != 1 ]; then
  echo
  echo "STOP: the camera topics are not visible."
  echo "  Lab: press Join slot and accept the safety rules, then run this again."
  echo "  Simulator: start the world first (ros2 launch eyantra_kepler_colony task0.launch.py)."
  echo "  To run anyway:  FORCE=1 bash tools/slot1_recon.sh $NAME $SECS"
  exit 1
fi

# 1. The bag first.
echo; echo "Recording $SECS s to $BAG (do not move anything in the scene) ..."
# -k 10: if the recorder ignores the stop signal it is killed 10 s later, so this step can never hang.
mkdir -p "$(dirname "$BAG")" "$(dirname "$0")/../notes"
# --foreground and --disable-keyboard-controls: under plain `timeout` the recorder sits in a background
# process group and is frozen by the terminal when it listens for the pause key (this was the hang).
timeout --foreground -s INT -k 10 "$SECS" ros2 bag record --disable-keyboard-controls -o "$BAG" --topics $COLOR $DEPTH $INFO /tf_static /tf </dev/null 2>&1 \
  | tee "$(dirname "$0")/../notes/${NAME}_record_log.txt"
echo; echo "recorder finished. Contents of $BAG:"; ls -la "$BAG" 2>&1
if [ -d "$BAG" ] && ls "$BAG" | grep -q -e '\.db3$' -e '\.mcap$'; then
  echo; echo "BAG DONE: $BAG   ->  VS Code tab > ros2bag > right-click $NAME > Download   (do it now)"
else
  echo; echo "No bag was written: read the recorder messages above (also saved in notes/${NAME}_record_log.txt)."
fi

# 2. The facts.
step() { echo; echo "=== $* ==="; }
{
  echo "slot facts, $NAME, $(date)"
  step "topic list";                 timeout 10 ros2 topic list
  step "colour topic info (QoS)";    timeout 10 ros2 topic info -v $COLOR
  step "depth topic info (QoS)";     timeout 10 ros2 topic info -v $DEPTH
  step "camera_info";                timeout 10 ros2 topic echo --once $INFO
  step "colour message (no data)";   timeout 10 ros2 topic echo --once --no-arr $COLOR
  step "depth message (no data)";    timeout 10 ros2 topic echo --once --no-arr $DEPTH
  step "colour rate";                timeout 8 ros2 topic hz $COLOR
  step "depth rate";                 timeout 8 ros2 topic hz $DEPTH
  step "static transform base_link <- camera_color_optical_frame"
  timeout 15 ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame
  if [ -d "$BAG" ]; then
    step "bag info"; ros2 bag info "$BAG"
    step "bag size"; du -sh "$BAG"
  fi
} 2>&1 | tee "$FACTS"

echo
echo "Facts saved in $FACTS"
echo "Download the bag and this facts file from VS Code before the slot ends."
