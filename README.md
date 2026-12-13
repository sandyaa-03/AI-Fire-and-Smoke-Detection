# PyroWatch AI — Fire & Smoke Detection Dashboard (Frontend)

Modern, responsive monitoring dashboard frontend for an **AI-Based Fire and Smoke Detection System using YOLO (Ultralytics) and OpenCV**.

> **Note:** This frontend currently runs in **Sample Data Mode** for demonstration. It does **not** perform or fake client-side AI detection; camera/video inputs run in local preview mode and `js/api.js` is pre-structured for future Python Flask + YOLO + OpenCV backend integration.

## Project Structure

```text
fireandsmokedetection/
├── index.html          # Application shell & 6 monitoring views
├── css/
│   └── styles.css      # Dark theme (black, charcoal, orange, red) & responsive layout
├── js/
│   ├── data.js         # Sample demonstration dataset (metrics, detections, alerts)
│   ├── api.js          # Flask REST API integration layer with demo fallback
│   ├── charts.js       # Canvas timeline chart & YOLO bounding-box frame renderer
│   └── app.js          # Navigation, Live Monitoring controls, filters, CSV export
└── README.md
```

## Features Included

1. **Dashboard** — System status, total detections, fire detections, smoke detections, hourly activity chart, and pipeline readiness.
2. **Live Monitoring** — 16:9 video viewport, Start/Stop local webcam preview, drag-and-drop video upload preview, sample annotated frame preview, and YOLO threshold controls.
3. **Detection Results** — Sample `FIRE` and `SMOKE` bounding boxes with confidence scores, class/confidence filters, and a JSON payload inspector.
4. **Alerts** — Timestamped fire/smoke warnings with severity badges, filtering, and acknowledge/reset controls.
5. **Detection History** — Searchable, filterable table of sample detections with CSV export and direct jump-to-inspector links.
6. **About** — Project overview, technology stack, processing pipeline, and planned Flask API contract.

## Running the Frontend Locally

From the project folder:

```powershell
python -m http.server 8000
```

Then open `http://localhost:8000` in your browser.
