# OKTANT UAV Software Team - Ortak Task

Simulated UAV flight and car detection/tracking on a video, built with free tools
only (GitHub Codespaces, ArduPilot, Gazebo Harmonic, YOLOv8).

## Özet (Türkçe)
Bu depo, OKTANT UAV yazılım ekibi Ortak Görev'i için hazırlanmıştır; yalnızca
ücretsiz araçlar kullanılmıştır.
- **Bölüm 1 - Simülasyon:** ArduCopter SITL + Gazebo Harmonic (Ubuntu 22.04).
  Script 5 m'ye havalanır, kısa süre havada kalır, iner ve motorları kapatır.
  Doğrulandı: maksimum irtifa 5,06 m, iniş ve disarm başarılı (PASS).
- **Bölüm 2 - Görüntü işleme:** YOLOv8n ile videodaki 3 araç tespit edilir
  (hedef kırmızı kutu, diğer ikisi yeşil kutu); araç adı, güven skoru ve FPS
  gösterilir; ByteTrack ile takip yapılır. Hedef araç 346 / 346 karede bulunmuştur.
- **Sınırlılık:** Elektrik direklerinin altındaki uzak araç yalnızca düşük güvenle
  ve aralıklı tespit edilir; kutularının bir kısmı interpolasyonla doldurulmuştur
  (etiketlerde `~` işareti). Tespit hızı 2 CPU çekirdeğinde yaklaşık 0,3 FPS'tir.

## Results
- **Part 1 - Simulation:** ArduCopter SITL + Gazebo Harmonic on Ubuntu 22.04.
  The script takes off to 5 m, hovers, lands and disarms.
  Verified: max altitude 5.06 m, landed and disarmed (PASS).
- **Part 2 - Vision:** YOLOv8n detects the 3 cars in the video (target in a red box,
  the other two in green) with name, confidence and FPS, plus tracking.
  The target is found in 346 / 346 frames.

## Repository**Result video:** [result_linked_h264.mp4](https://github.com/mohammedyusuflab/oktant-uav-task/releases/tag/v1.0) (Releases, v1.0)| Folder | Content |
|---|---|
| `sim/` | `takeoff_hover_land.py` (pymavlink flight script) |
| `vision/` | detection and tracking code, `detections.json` |
| `docs/` | `HANDOVER.md` (how to run + method explanation), flight logs |
| `.devcontainer/` | Ubuntu 22.04 Codespace setup |
| `PROGRESS.md` | phase-by-phase status |

## Method (short)
- YOLOv8n (COCO "car"), run on tiles because far cars are only 20-60 px.
- ByteTrack, then offline tracklet linking (constant velocity + Hungarian matching)
  with interpolation for missed frames (labels marked `~`).

## Limitations
- The far car under the power pylons is detected only at low confidence and
  intermittently; part of its boxes are interpolated.
- Detection runs at about 0.3 FPS on 2 CPU cores (offline processing).
- After the LAND command the drone holds at 5 m for a while before descending.

## How to run
See [`docs/HANDOVER.md`](docs/HANDOVER.md) and [`vision/README.md`](vision/README.md).
