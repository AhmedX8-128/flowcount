# FlowCount · People In & Out

[الدليل العربي](README.ar.md) · [Demo video](docs/demo.mp4) · [Interactive example](docs/demo.html) · [Portfolio summary](docs/portfolio.md)

Count directional crossings at a single doorway from a fixed camera. Draw a line on the floor, point to the inside and review each event in a local report. The system uses temporary track IDs. It counts crossings, including return trips, without identifying individual people.

![Interactive session report using synthetic events](docs/dashboard.png)

## Try the report first

Open **docs/demo.html** in a browser after downloading the repository. It includes 84 synthetic events, a time slider, an English/Arabic switch, a direction filter and CSV export. No video, weights or Python installation is required for the example. Its figures illustrate the interface only.

To serve this example with Docker, run `docker compose up --build` and visit [localhost:8503](http://127.0.0.1:8503). Stop with `docker compose down`. The container serves only the synthetic report. Camera processing runs on the host.

## Run the counter

Use **Python 3.12** with Tkinter, a writable project directory and an authorized video source. Windows users can run **Start.cmd** to create a virtual environment, install packages, check or fetch YOLO11n and launch the English desktop application. Internet is required for initial installation. Check the model terms below before downloading.

Manual installation from the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe weights.py yolo11n
.\\.venv\\Scripts\\python.exe dashboard.py
```

Linux users with Tk and the OpenCV system libraries installed can use:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python weights.py yolo11n
python dashboard.py
```

Use the environment's Python for all commands below. To try the larger model, run `python weights.py yolo11s`. The downloader checks both files against SHA-256 values before installation. Load only trusted model files.

1. Open a constant-frame-rate recording, select camera 0, or set INOUT_RTSP locally and choose RTSP. Keep credentials out of shell history, screenshots and logs.
2. Click the two ends of the doorway at floor level, then a point on the **IN** side. Click **Reset line** if the camera moves. The counter uses the bottom center of each box.
3. Choose ByteTrack or BoT-SORT. Enter a verified starting count or leave it blank to track net movement only.
4. Press **Start**, then **Stop** when done. **Session report** opens the latest completed result in a browser. **Export Excel** exports saved sessions. Only live inputs enter the combined hourly and daily totals. Use one deployment directory per site.
5. A gap may hide crossings. Verify occupancy manually after any interruption. Recovery uses a source-specific key. Changing the stream URL creates a new key, and a reused camera index can refer to a different device. Pre-V5 balances lack an endpoint key and require manual entry.

### Headless video processing

```bash
python run_video.py clip.mp4 --gate 80 160 80 215 40 185 --initial 4 --model yolo11n --tracker bytetrack
```

The six numbers are two endpoints and one inside point in **source pixels** (x, y). The example fits the original 384×288 development clip. Recalibrate for your own scene. Both interfaces use the same engine.

## How it works

```mermaid
flowchart LR
  A[OpenCV] --> B[YOLO11 person boxes]
  B --> C[ByteTrack or BoT-SORT]
  C --> D[Foot point and line margin]
  D --> E[Crossing confirmation]
  E --> F[SQLite]
  F --> G[Excel]
  F --> H[CSV and offline HTML]
```

The engine retains short track gaps, transfers an unfinished crossing only to an unambiguous overlapping replacement and suppresses short same-track reversals within 0.2 seconds. A live source uses elapsed time for these decisions and actual frame indices for exports. Provisional counts may change before commit.

Local outputs include `outputs/counter.sqlite3` and `outputs/runs/<session>/` with `run.json`, `events.csv` and `report.html`. Rebuild a report with `python report.py outputs/runs/SESSION_ID`. Reports contain event times and temporary track numbers. Treat them as private operational data. The desktop and headless counter do not save raw video. Legacy research scripts may write annotated clips and detection files.

## Evidence and limits

Replaying previously saved YOLO11n tracks produced the following event-level results. A correct event requires both direction and reference timing. The shop scenes helped develop the ID handoff rule.

| Saved tracks | Tracker | Correct | Extra | Missed | F1 |
|---|---|---:|---:|---:|---:|
| CAVIAR shop | Both, evaluated separately | 22 | 1 | 1 | 95.7% |
| External scenes | ByteTrack | 42 | 3 | 2 | 94.4% |
| External scenes | BoT-SORT | 42 | 2 | 2 | 95.5% |

Fresh inference on one 390-frame development clip found the two expected crossings. YOLO11n with ByteTrack recorded OUT at 4.52 s and IN at 9.52 s. YOLO11s with BoT-SORT recorded OUT at 4.56 s and IN at 9.52 s. These two configurations change both detector and tracker. This short check cannot isolate a model effect or predict deployment accuracy.

For a new site, freeze the gate, independently annotate a separate clip with CSV headers `seconds,direction`, and run:

```bash
python validate_site.py outputs/runs/SESSION_ID reference.csv --tolerance 0.48
python -m unittest -v
```

Inspect site_review.csv and verify crowded crossings manually. Occlusion, lighting, tracking swaps, variable frame rates and camera movement can change results. Live-camera reliability and Windows behavior require testing on the target machine.

## Repository and rights

- `engine.py`, `crossing.py` and `counting.py` implement the shared pipeline. `dashboard.py` and `run_video.py` provide the desktop and CLI entry points. `journal.py` and `report.py` manage exports.
- The source edition excludes input recordings, weights, operational logs and research fixtures. Two tests skip when private fixtures are absent. Research utilities including replay.py and benchmark.py require those fixtures. Only use the source edition for a public repository.
- [Ultralytics](https://www.ultralytics.com/license) provides YOLO11 and tracking components under its licensing options. Review applicable AGPL-3.0 obligations or commercial terms before publishing or deploying. No Enterprise rights are supplied. [Model assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
- The original shop recordings and annotations come from [EC Funded CAVIAR project, IST 2001 37540](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA1/). Keep third-party footage and private site data out of public commits. Obtain authorization and follow local privacy, retention and notice requirements. No new license for the project author's code is asserted here.
