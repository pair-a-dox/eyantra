# sc_task4a — Task 4A ore perception (Team 2199, eYRC 2026-27)

Finds the six ores with the real RealSense camera and publishes each ore's top face as a TF
child of `base_link`: `azurite_ore_1/2`, `malachite_ore_1/2`, `vanadinite_ore_1/2`.
Camera only; no robot moves in 4A.

**v10c (14 Dec 2026):** `ros2 run sc_task4a ore_perception_4a` (no launch file, no params file) now loads
`config/ore_perception.yaml` from the installed package by default, so it gives the same numbers as `ros2 launch`.
Before v10c a bare `ros2 run` used the old simulation colour ranges and no size gates. The start line now ends with
`defaults from: <path>`; if it says `NONE`, the yaml was not found and the node is on simulation values: do not evaluate.

**Status (v10, 12 Dec 2026): ran live on the real RealSense in Slot 1 (10 Dec): 6/6 ores in about 5 s, with `ros2 run` and
with `ros2 launch`. v10 is tuned offline on 67 real colour + 68 real depth frames from that slot. It has NOT yet been
re-run in the lab, and no evaluated run has happened.** Colour ranges, height gates and the flat-plane step in
`config/ore_perception.yaml` come from that real data (see "Slot 1 results"). `config/sim.yaml` keeps the simulator values.

## Layout

| Path | What it is |
| --- | --- |
| `sc_task4a/core.py` | All decisions: colour detection, depth to 3D, identity tracking. No ROS in it. |
| `sc_task4a/ore_perception_4a.py` | The ROS node: topics, depth pairing, TF broadcast. |
| `config/ore_perception.yaml` | Every tunable number. |
| `launch/task4a.launch.py` | `ros2 launch sc_task4a task4a.launch.py` (real camera; `use_sim_time:=true` for the simulator). |
| `tools/slot1_recon.sh` | Slot 1: print the camera facts and record the bag. |
| `tools/pre_eval_check.sh` | **Run before pressing Start in the Evaluation tab.** Runs our launch for ~25 s, reads all six frames from `/tf`, ends with PASS or FAIL. |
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

# real camera (same numbers as: ros2 run sc_task4a ore_perception_4a)
ros2 launch sc_task4a task4a.launch.py
ros2 run tf2_ros tf2_echo base_link azurite_ore_1          # check one transform
```

## Slot 1 results (10 Dec 2026, real camera)

Camera facts (read from the topics, never hard-coded in the node): 1280x720, colour `rgb8`, aligned depth `32FC1`
in metres, both 15 Hz, `camera_color_optical_frame`, intrinsics fx 915.3 fy 914.0 cx 642.7 cy 362.0, static TF
`base_link` -> camera at (1.254, -0.070, 1.233) m, camera looks about 46 degrees down. Publisher QoS is RELIABLE,
so the best-effort subscribers of the node connect.

What the real frames showed, and what v10 does about it:

| Finding (numbers from the recording) | Change in v10 |
| --- | --- |
| Depth over one flat cube top is not flat: it ripples by about +-3 cm and the pattern changes every frame. Per-frame ore height noise: blue/green 10-16 mm std (range up to 8 cm), orange 4-6 mm. Noise is independent per ore, not shared. | Flat ore-top plane: every detection is moved along its own viewing ray to the median height of all faces seen (`flatten`). |
| The colour centre of a face is very exact: 0.2-0.5 px std. | Direction comes from the image, only the height comes from depth. |
| Old tracker split one ore into up to 8-10 tracks and once swapped a name (v9, 10 min). Replay of 3000 frames: v9 12 tracks, up to 16 name jumps; v10 exactly 6 tracks, 0 jumps. | Same replay, same frames; published spread fell from up to 7 mm std (32 mm range) to under 1 mm std (5 mm range). |
| Real green reaches H 84 (old range ended at 85); real orange reaches H 5 (old range started at 5); blue H 104-109. | New ranges, see `config/ore_perception.yaml`. |
| Ring brightness (V): real ores 29-55; the blue cap of the robot arm 140-150. | `ring_v_max` 100 stays; z gate 0.0-0.35 m also removes the arm. |
| Top face heights 0.156-0.167 m, extent 6-11 cm. Black mat plane + 76.2 mm agrees within about 1 cm (0.16-0.18 m). | Height gates z 0.0-0.35, size 0.04-0.14. |
| Staff (Help panel, 10 Dec 17:41): position is the centre of the top face, where the arm picks it up. | `z_offset: 0.0` stays. |

Limits that remain: the true ore height is not confirmed by e-Yantra (76.2 mm is from the Task 1A starter file); the
plane height is the median of what the camera measured, and blue/green faces read about 8 mm lower than orange ones,
so a per-ore bias of up to about 1 cm cannot be excluded; absolute accuracy against the scorer is unknown.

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
- [ ] `bash ~/ws/src/sc_task4a/tools/pre_eval_check.sh` ends with PASS (it runs `ros2 launch sc_task4a task4a.launch.py` with no arguments, checks all six TF frames, one flat height, stable positions, and that nothing is left running)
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
11. Why is the depth of one face not trusted, and how does the flat plane use the six ores together? What does it
    assume, and what happens if that is wrong (`flatten: false`)?
12. Why is nothing tracked for the first few frames (`flat_min`)? Why is a detection far from the plane thrown away?

## What is not verified

- No evaluated run has happened; the scorer's tolerance and the 4A bonus conditions are not in the files read so far.
- v10 (flat plane, new colour ranges) has been tested on recorded real frames and unit tests, not yet live in the lab.
- The node ran under ROS 2 Jazzy live in Slot 1 (v8/v9: 6/6, clean shutdown with Ctrl+C).
- Only 4.4 s (67 frames) of the real arena survived the download, so the colour ranges rest on one lighting condition.
- Reference point: answered by staff (top face centre, see above); the ore height they were asked about was not answered.
