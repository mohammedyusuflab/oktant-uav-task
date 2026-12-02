# OKTANT Ortak Task - Handover

## What was delivered (all verified by running it)
- Part 1: ArduCopter SITL + Gazebo Harmonic, script `sim/takeoff_hover_land.py`:
  takeoff to 5 m, hover, land. Verified: max 5.06 m, landed and disarmed (PASS).
  Logs: `docs/flight_log.csv`, `docs/flight_log_landing_verified.csv`.
- Part 2: car detection and tracking on the given video, code in `vision/`.
  Final video shows 3 cars: target (red box), dune car and ridge car (green).

## Run Part 1 (Ubuntu 22.04 Codespace)
1. Gazebo (headless): `gz sim -s -r iris_runway.sdf` with GZ_SIM_SYSTEM_PLUGIN_PATH
   and GZ_SIM_RESOURCE_PATH pointing to `~/ardupilot_gazebo/build`, `models`, `worlds`.
2. SITL: `sim_vehicle.py -v ArduCopter -f gazebo-iris --model JSON --no-rebuild`
   (wait for "EKF3 IMU0 is using GPS").
3. Flight: `python3 sim/takeoff_hover_land.py --log flight.csv`.
Visual view (slow, software rendering): Xvfb :1 + openbox + x11vnc + websockify
(noVNC, port 6080), then `DISPLAY=:1 LIBGL_ALWAYS_SOFTWARE=1 gz sim -r iris_runway.sdf`.
Camera: `gz service -s /gui/move_to` / `/gui/follow` with `data: "iris_with_gimbal"`.

## Run Part 2
See `vision/README.md`. Pipeline: `detect_dump.py` (tiled YOLOv8n, saves
`detections.json`) then `link_tracks.py --render --keep 0 7 22 --max-gap 60`.

## Why these choices (for the team)
- YOLOv8n: free, pretrained on COCO (car class), runs on CPU.
- Tiling: far cars are only 20-60 px; downscaling the full frame loses them.
- ByteTrack keeps IDs frame to frame; offline tracklet linking (constant velocity +
  Hungarian matching + interpolation) bridges frames where the ridge car is missed.
- Bigger models (s, m) did not detect the ridge car, so they were not used.

## Honest limitations
- Ridge car is detected only at low confidence (0.02-0.09), partly interpolated (`~`).
- Tracklets to keep were chosen by eye against the video (`--keep`), because the
  automatic choice also keeps false tracks (balloons, road arrows).
- Detection speed is about 0.3 FPS on 2 CPU cores (offline processing).
- After LAND, the drone holds ~18-41 s at 5 m before descending (grows when the
  simulation is slower); exact cause not measured.
- The 3D view is slow (no GPU); the numeric logs are the main evidence.
