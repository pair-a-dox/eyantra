# sc_task4a — Task 4A ore perception (Team 2199, eYRC 2026-27)

Finds the six ores with the real RealSense camera and publishes each ore's top face as a TF
child of `base_link`: `azurite_ore_1/2`, `malachite_ore_1/2`, `vanadinite_ore_1/2`.
Camera only; no robot moves in 4A.

**Status (9 Dec 2026): tested on a synthetic scene, on a real simulator frame, with a stand-in for ROS and live in the simulator (6/6 ores).
It has not been run on the real camera.** Every colour range and gate in
`config/ore_perception.yaml` marked SIM is a placeholder from Stage 1. `config/sim.yaml` is the same
file with the tight height band that is only valid in the simulator. Nothing here is tuned to
real data until the Slot 1 bag has been analysed.

## Layout

| Path | What it is |
| --- | --- |
| `sc_task4a/core.py` | All decisions: colour detection, depth to 3D, identity tracking. No ROS in it. |
| `sc_task4a/ore_perception_4a.py` | The ROS node: topics, depth pairing, TF broadcast. |
| `config/ore_perception.yaml` | Every tunable number. |
| `launch/task4a.launch.py` | `ros2 launch sc_task4a task4a.launch.py` (real camera; `use_sim_time:=true` for the simulator). |
| `tools/slot1_recon.sh` | Slot 1: print the camera facts and record the bag. |
| `tools/extract_frames.py` | Bag to PNG + NPY + `meta.json` (run at home, needs ROS). |
| `tools/hsv_report.py` | HSV numbers of pixels you point at. |
| `tools/replay_check.py` | Runs the real code over the extracted frames and reports the experiments. |
| `test/` | `python3 -m pytest test` (synthetic scene, no ROS needed). |

## How it works (read this before the viva)

1. **Pairing.** Each colour frame is matched with the depth frame closest in time stamp; if they
   differ by more than `max_dt` (0.1 s) the frame is skipped.
2. **Colour.** Convert to HSV, keep pixels in the range of each ore colour, remove speckle, take each
   blob. A real ore top is ringed by the black body, so the ring around the blob must be dark.
3. **Depth to 3D.** Shrink the blob (depth is worst at the edges), take every pixel with valid depth,
   turn each into a 3D point with the intrinsics from `camera_info`, move it to `base_link` with the
   static transform. Keep the points at the median height (the top is flat). Reject by size, height and
   workspace bounds. The ore position is the mean x, y and median z of those points.
4. **Identity.** A detection joins the nearest track of its colour within 4 cm, else starts a new one.
   A track is shown after 5 detections. The two best-supported tracks of a colour are the ores. They are
   named `_1`, `_2` by y in `base_link` (smaller y first) and the names are fixed after 30 detections each.
5. **Publishing.** A 10 Hz timer broadcasts every confirmed ore from the track's median over its last
   25 measurements, so a bad frame or a missed frame does not change or stop the output.

## What a real simulator frame taught us (test/data/sim3b_*)

- With the ring check off, orange rocks and the conveyor's orange stripes pass the 2D checks, and several
  also pass the depth and size checks. The dark ring and a tight height band are what reject them. A false
  blob that never moves is seen as often as a real ore, so counting detections cannot reject it.
- One real blue ore had ring brightness 64. The Stage 1 limit of 60 rejected it, so the default is now 100
  (the Task 1A value). The right number for the lab comes from `replay_check.py`.
- Camera pose used in that test is approximate; the four ore tops come out within 2 mm of one height
  (about -0.068 m), which is why we trust it for this test only.

## Run

```bash
# build (home or lab)
cd ~/ws && colcon build --packages-select sc_task4a && source install/setup.bash

# unit tests, no ROS needed
cd ~/ws/src/sc_task4a && python3 -m pytest -q test

# simulator (Task 1A/3A world running; stop our older perception node first, it publishes the same names)
ros2 launch sc_task4a task4a.launch.py use_sim_time:=true \
    params_file:=$HOME/ros2_ws/src/sc_task4a/config/sim.yaml

# real camera (what the Evaluation tab runs)
ros2 launch sc_task4a task4a.launch.py
ros2 run tf2_ros tf2_echo base_link azurite_ore_1          # check one transform
```

## Slot 1 (recording only)

```bash
cd ~/ws/src && git clone <our repo>        # or git pull
bash ~/ws/src/sc_task4a/tools/slot1_recon.sh slot1_a 8
```

Then in the VS Code tab: `ros2bag` > right-click `slot1_a` > Download. Also open the camera view and RViz,
and write down what the arena looks like: how the six ores are placed, any tape, cables or shiny parts,
the room light. Photograph or screenshot it if the portal allows. If time is left, record `slot1_b`.
Size of the bag is unknown until the camera rate and image size are seen: if it is large, record fewer seconds.

## Tuning order (at home, on the bag)

```bash
python3 tools/extract_frames.py ~/slot1_a frames/ --every 3
python3 tools/replay_check.py frames/ --params config/ore_perception.yaml --save-debug out/
python3 tools/hsv_report.py frames/0000_color.png --box azurite X0 Y0 X1 Y1 --bg X0 Y0 X1 Y1
```

1. Look at `frames/0000_color.png` and the depth statistics. Does the depth encoding match what the
   node assumes (16UC1 or 32FC1)? Are colour and depth the same size?
2. **Colour first.** Use `hsv_report.py` on boxes inside each ore face and on background. Choose each range from
   the numbers, write the numbers in the log, then re-run `replay_check.py`.
3. **Ring.** Read the ring brightness table of `replay_check.py`; set `ring_v_max` between real ores and
   the nearest false blob, or turn the ring off if it separates nothing.
4. **Depth.** Read the raw noise table. If it is large, raise `erode_px` and check `top_z_tol`.
5. **3D gates.** Read the final heights and positions. Tighten `z_min/z_max` and the x, y bounds around
   the arena. Set `size_min/size_max` around the measured face extent.
6. **Identity.** Want: all six names present, `name jumps` = 0 on every recorded bag.

Change one thing at a time. After each change, re-run on **all** bags, not only the one you tuned on.

## Experiment log (copy this block for every change; keep in `notes/`)

```
Date / who ran it:
Bag used:
Question:
What we looked at (numbers, plot, picture file):
Old value -> new value, and why:
Result on all bags (ores found, jumps, noise):
Decision:
```

## Before an evaluated slot (all must be true)

- [ ] `pytest` passes; `replay_check.py` on every bag shows six ores, zero jumps
- [ ] No placeholder (SIM) value is left that we did not look at on real data
- [ ] Everything is pushed to GitHub and `git pull && colcon build` works from a clean clone
- [ ] `ros2 launch sc_task4a task4a.launch.py` starts with no arguments and all six TF frames appear within a few seconds
- [ ] Manual runs are stopped before pressing Start; a new log name is used for each evaluation
- [ ] Each team member can answer the viva questions below

## Viva sheet (each member should answer without the code open)

1. Why is the image converted to HSV, and what do H, S and V mean? How did we choose the ranges?
2. What is the dark ring for, and what does it reject?
3. How does a pixel with a depth value become a point in `base_link`? Which numbers come from `camera_info`
   and which from `/tf_static`?
4. Why shrink the blob before reading depth? Why take the median height and not the mean?
5. How are colour and depth frames matched, and why does it matter?
6. What makes `azurite_ore_1` and `azurite_ore_2` different, and when are the names fixed for good?
7. Why does the node publish from a timer instead of from the image callback?
8. What happens if one ore is hidden for a few seconds? If a blue tape strip appears?
9. Which parameters did we change after Slot 1, why, and what did the data show?
10. What does `use_sim_time` do and why is it false on the real camera?

## What is not verified

- The node has not run under ROS 2 Jazzy. A stand-in for ROS was used only to check the wiring.
- The camera's real QoS, encodings, frame rate, image size, intrinsics and mounting are unknown until Slot 1.
- The 4A bonus conditions are not in the files read so far.
- **Reference point (open question):** the 4A page says "the ore's top face". The official Task 1A starter file says
  "the camera sees the ore's top face, and the ore is named by its middle". That is a 38.1 mm difference in z if the
  ore is 76.2 mm tall. The node publishes the top face (`z_offset: 0.0`); set `z_offset: -0.0381` for the middle.
  Ask on the Discussion Forum; if two evaluated slots are available, the run summaries can show which one scores.
