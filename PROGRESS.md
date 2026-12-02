# Project Progress

| Phase | Status |
|---|---|
| 0. GitHub repo and structure | Tested and verified |
| 1. Codespace on Ubuntu 22.04, 2 cores, budget guard | Tested and verified |
| 2. ArduPilot SITL (copter built, EKF and GPS OK) | Tested and verified |
| 3. Gazebo Harmonic + ArduPilot link (headless) | Tested and verified |
| 4. Takeoff to 5 m, hover, land (sim/takeoff_hover_land.py) | Tested and verified |
| 5. Video detection (tiled YOLOv8n, all 3 cars) | Tested and verified |
| 6. Box + label + confidence + FPS | Tested and verified |
| 7. Bonus: tracking (ByteTrack + offline tracklet linking) | Tested and verified |
| 8. Documentation, drone visual view, final handover | In progress |

## Open items
- Phase 4: about 18 s held at ~5 m before descent started; cause not yet investigated.
- Phase 4: PASS check only verifies climb, not landing.
- Phase 3: visual view of the drone (noVNC) not yet tried.
