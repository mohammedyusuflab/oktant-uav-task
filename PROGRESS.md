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
- Phase 4: a 18-41 s hold at ~5 m after LAND is accepted (mode confirmed at 0.0 s; delay grows when the simulation is slower, so it is simulation-time, exact cause not measured).
- Phase 4: PASS now also requires landing and disarm (verified, see docs/flight_log_landing_verified.csv).
- Phase 3: visual view of the drone works through Xvfb + noVNC (slow, software rendering; verified by eye).
