/**
 * Sample demonstration dataset for PyroWatch AI.
 * Used strictly for frontend demonstration until the Flask + YOLO + OpenCV backend is connected.
 */
window.PyroSampleData = {
  systemStatus: {
    mode: "demo",
    statusLabel: "Standby (Demo)",
    model: "YOLOv8n (fire-smoke-v2.pt)",
    opencvVersion: "4.10.x (Backend Target)",
    fpsTarget: 30
  },

  timeline: [
    { hour: "08:00", fire: 1, smoke: 3 },
    { hour: "10:00", fire: 2, smoke: 5 },
    { hour: "12:00", fire: 0, smoke: 4 },
    { hour: "14:00", fire: 4, smoke: 7 },
    { hour: "16:00", fire: 3, smoke: 6 },
    { hour: "18:00", fire: 5, smoke: 9 },
    { hour: "20:00", fire: 2, smoke: 4 }
  ],

  detections: [
    {
      id: "DET-1048",
      timestamp: "2026-12-13 18:54:12",
      camera: "CAM-02 • Boiler Room",
      sourceType: "Sample Frame",
      sceneTheme: "boiler",
      label: "FIRE",
      confidence: 0.94,
      bbox: { x: 420, y: 215, w: 185, h: 165 },
      frameSize: { width: 960, height: 540 },
      extraBoxes: [
        { label: "SMOKE", confidence: 0.81, bbox: { x: 375, y: 90, w: 250, h: 145 } }
      ],
      alertState: "ACTIVE",
      notes: "Open flame signature detected near auxiliary valve manifold (sample)."
    },
    {
      id: "DET-1047",
      timestamp: "2026-12-13 18:41:05",
      camera: "CAM-01 • Warehouse North",
      sourceType: "Sample Frame",
      sceneTheme: "warehouse",
      label: "SMOKE",
      confidence: 0.88,
      bbox: { x: 250, y: 110, w: 290, h: 190 },
      frameSize: { width: 960, height: 540 },
      extraBoxes: [],
      alertState: "ACTIVE",
      notes: "Rising gray smoke plume detected above storage aisle B (sample)."
    },
    {
      id: "DET-1046",
      timestamp: "2026-12-13 18:19:47",
      camera: "CAM-03 • Loading Bay",
      sourceType: "Sample Frame",
      sceneTheme: "loading",
      label: "FIRE",
      confidence: 0.91,
      bbox: { x: 540, y: 260, w: 170, h: 155 },
      frameSize: { width: 960, height: 540 },
      extraBoxes: [
        { label: "SMOKE", confidence: 0.76, bbox: { x: 495, y: 120, w: 220, h: 155 } }
      ],
      alertState: "ACTIVE",
      notes: "Pallet ignition signature near dock gate 4 (sample)."
    },
    {
      id: "DET-1045",
      timestamp: "2026-12-13 17:52:33",
      camera: "CAM-04 • Perimeter East",
      sourceType: "Sample Frame",
      sceneTheme: "perimeter",
      label: "SMOKE",
      confidence: 0.83,
      bbox: { x: 165, y: 150, w: 265, h: 175 },
      frameSize: { width: 960, height: 540 },
      extraBoxes: [],
      alertState: "ACKNOWLEDGED",
      notes: "Light haze drifting across east fence corridor (sample)."
    },
    {
      id: "DET-1044",
      timestamp: "2026-12-13 17:14:20",
      camera: "CAM-02 • Boiler Room",
      sourceType: "Sample Frame",
      sceneTheme: "electrical",
      label: "FIRE",
      confidence: 0.89,
      bbox: { x: 340, y: 230, w: 150, h: 140 },
      frameSize: { width: 960, height: 540 },
      extraBoxes: [],
      alertState: "ACKNOWLEDGED",
      notes: "Localized thermal flare at junction panel C (sample)."
    },
    {
      id: "DET-1043",
      timestamp: "2026-12-13 16:38:09",
      camera: "CAM-01 • Warehouse North",
      sourceType: "Sample Frame",
      sceneTheme: "warehouse",
      label: "SMOKE",
      confidence: 0.72,
      bbox: { x: 520, y: 135, w: 215, h: 150 },
      frameSize: { width: 960, height: 540 },
      extraBoxes: [],
      alertState: "RESOLVED",
      notes: "Dispersing vapor cloud near ceiling vent 2 (sample)."
    },
    {
      id: "DET-1042",
      timestamp: "2026-12-13 15:47:51",
      camera: "CAM-03 • Loading Bay",
      sourceType: "Sample Frame",
      sceneTheme: "loading",
      label: "SMOKE",
      confidence: 0.64,
      bbox: { x: 300, y: 175, w: 195, h: 135 },
      frameSize: { width: 960, height: 540 },
      extraBoxes: [],
      alertState: "RESOLVED",
      notes: "Brief exhaust plume near bay shutter (sample)."
    },
    {
      id: "DET-1041",
      timestamp: "2026-12-13 14:22:18",
      camera: "CAM-04 • Perimeter East",
      sourceType: "Sample Frame",
      sceneTheme: "perimeter",
      label: "FIRE",
      confidence: 0.96,
      bbox: { x: 460, y: 245, w: 190, h: 170 },
      frameSize: { width: 960, height: 540 },
      extraBoxes: [
        { label: "SMOKE", confidence: 0.86, bbox: { x: 420, y: 80, w: 260, h: 175 } }
      ],
      alertState: "RESOLVED",
      notes: "Controlled burn test in perimeter zone (sample)."
    }
  ],

  alerts: [
    {
      id: "ALT-309",
      detectionId: "DET-1048",
      timestamp: "2026-12-13 18:54:12",
      camera: "CAM-02 • Boiler Room",
      label: "FIRE",
      severity: "CRITICAL",
      confidence: 0.94,
      message: "High-confidence FIRE detection near auxiliary valve manifold (Sample Alert).",
      acknowledged: false
    },
    {
      id: "ALT-308",
      detectionId: "DET-1047",
      timestamp: "2026-12-13 18:41:05",
      camera: "CAM-01 • Warehouse North",
      label: "SMOKE",
      severity: "WARNING",
      confidence: 0.88,
      message: "Persistent SMOKE plume detected above storage aisle B (Sample Alert).",
      acknowledged: false
    },
    {
      id: "ALT-307",
      detectionId: "DET-1046",
      timestamp: "2026-12-13 18:19:47",
      camera: "CAM-03 • Loading Bay",
      label: "FIRE",
      severity: "CRITICAL",
      confidence: 0.91,
      message: "FIRE signature flagged at loading dock gate 4 (Sample Alert).",
      acknowledged: false
    },
    {
      id: "ALT-306",
      detectionId: "DET-1045",
      timestamp: "2026-12-13 17:52:33",
      camera: "CAM-04 • Perimeter East",
      label: "SMOKE",
      severity: "WARNING",
      confidence: 0.83,
      message: "Smoke drift observed along east perimeter fence (Sample Alert).",
      acknowledged: true
    },
    {
      id: "ALT-305",
      detectionId: "DET-1044",
      timestamp: "2026-12-13 17:14:20",
      camera: "CAM-02 • Boiler Room",
      label: "FIRE",
      severity: "CRITICAL",
      confidence: 0.89,
      message: "Thermal flare detected at electrical junction panel C (Sample Alert).",
      acknowledged: true
    }
  ]
};
