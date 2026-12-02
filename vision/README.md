# Part 2 - Computer Vision (OKTANT UAV task)

Goal: detect the target in the given video, draw a bounding box with label and
confidence, show FPS, and (bonus) track the target while it moves.

## Target
The car driving on the road in the centre of the frame (the car the drone follows).
The video also contains two more cars, treated as non-targets (green boxes):
a white car on the dunes at the left, and a very small white car on the ridge
under the power pylons.

## Method
- **Model:** YOLOv8n (Ultralytics), pretrained on COCO (class "car"). No training needed.
- **Tiled inference:** the frame is 2560x1440 and far cars are only 20-60 px wide,
  so downscaling the whole frame loses them. We run the detector on overlapping
  640x640 tiles at native resolution, plus one full-frame pass at 2560, and merge
  with NMS (same idea as SAHI).
- **Tracking (bonus):** ByteTrack (built into Ultralytics) keeps one ID per car.
  The target is the track nearest the image centre in the first frame; if its ID is
  lost we re-pick the closest track to its last position.
- **Display:** red thick box = target, green = other cars; label, track id,
  confidence and processing FPS drawn on every frame.

## Why these choices
- YOLO: fast, accurate on cars, ByteTrack included, runs on CPU.
- RT-DETR: heavier on CPU with no clear gain for small objects.
- Plain OpenCV: no modern detector, much weaker on a small car in a desert.
- Larger YOLO models (s, m) were measured and were NOT better: they did not detect
  the tiny ridge car at all, while the nano model did (low confidence).

## Run
    python3 detect_track.py --video 1572378-uhd_2560_1440_24fps.mp4 --out result.mp4

## Results (CPU only, 2 cores, no GPU)
- Target found in: 346 / 346 frames
- Processing speed: about 0.3 FPS (tiled inference on CPU is slow; the original
  non-tiled run reached about 3.5 FPS)
- All 3 cars boxed in the final video: target (red), dune car and ridge car (green)

## Known limitation (measured, not hidden)
The ridge car (~20x10 px) is detected by YOLOv8n only at confidence 0.02-0.09 and
not in every frame, so ByteTrack cannot keep a stable track on it and it appears
intermittently or not at all. Possible fixes: a detector trained on small aerial
vehicles, or a higher-resolution source video.

## Final pipeline (used for the delivered video)
1. `detect_dump.py` - tiled YOLOv8n once over the whole video, saves every raw
   detection (conf >= 0.02) to `detections.json` (about 18 min on 2 CPU cores).
2. `link_tracks.py` - links detections over time with a constant-velocity model
   and Hungarian matching, fills missed frames by interpolation (marked `~`),
   and draws the video. Tracklets are listed with `--report`; the real cars are
   chosen with `--keep 0 7 22` after checking them against the video.
3. Result: target #0 in 346/346 frames, dune car #7 in 240 detected frames,
   ridge car #22 in 116 detected frames (rest interpolated).

## Honest notes
- Automatic selection also keeps false tracks (balloons on the target roof, white
  road arrows), so the final selection was verified by eye against the video.
- Interpolated boxes carry `~` in their label; detection FPS is about 0.3 on CPU.
