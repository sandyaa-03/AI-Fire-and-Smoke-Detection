/**
 * PyroWatchAPI — Frontend-to-Flask API integration layer.
 *
 * Probes `/api/health` on initialization:
 * - When the Flask backend is reachable, switches to live backend mode (`demoMode = false`)
 *   and never mixes sample data with real YOLO inference results.
 * - When opened statically without Flask running, uses `PyroSampleData` in demo mode.
 */
(function (global) {
  const DEFAULT_CONFIG = {
    BASE_URL: "",
    DEMO_MODE: true
  };

  async function requestJson(url, options) {
    const response = await fetch(url, options);
    let data = null;
    try {
      data = await response.json();
    } catch (_err) {
      data = null;
    }
    if (!response.ok) {
      const msg = (data && data.message) || `HTTP ${response.status}: ${response.statusText}`;
      const error = new Error(msg);
      error.status = response.status;
      error.payload = data;
      throw error;
    }
    return data;
  }

  class PyroWatchAPI {
    constructor(config = {}) {
      this.baseUrl = config.BASE_URL ?? DEFAULT_CONFIG.BASE_URL;
      this.demoMode = config.DEMO_MODE ?? DEFAULT_CONFIG.DEMO_MODE;
      this.backendConnected = false;
      this.health = null;
    }

    async initConnection() {
      try {
        const health = await requestJson(`${this.baseUrl}/api/health`);
        if (health && health.flask === "running") {
          this.demoMode = false;
          this.backendConnected = true;
          this.health = health;
          return { connected: true, health };
        }
      } catch (_err) {
        // Flask backend unreachable; fall back to offline demo mode
      }
      this.demoMode = true;
      this.backendConnected = false;
      this.health = null;
      return { connected: false, health: null };
    }

    async getDashboardData() {
      if (this.demoMode) {
        return this.#buildSampleDashboard();
      }
      return requestJson(`${this.baseUrl}/api/status`);
    }

    async getDetections() {
      if (this.demoMode) {
        return { source: "demo", items: [...global.PyroSampleData.detections] };
      }
      const data = await requestJson(`${this.baseUrl}/api/detections`);
      return { source: "backend", items: data.items || [] };
    }

    async getAlerts() {
      if (this.demoMode) {
        return { source: "demo", items: global.PyroSampleData.alerts.map((a) => ({ ...a })) };
      }
      const data = await requestJson(`${this.baseUrl}/api/alerts`);
      return { source: "backend", items: data.items || [] };
    }

    async toggleAlertAck(alertId) {
      if (this.demoMode) return null;
      return requestJson(`${this.baseUrl}/api/alerts/${encodeURIComponent(alertId)}/ack`, {
        method: "POST"
      });
    }

    async acknowledgeAllAlerts() {
      if (this.demoMode) return null;
      return requestJson(`${this.baseUrl}/api/alerts/ack-all`, {
        method: "POST"
      });
    }

    async uploadMedia(file, params = {}) {
      if (this.demoMode) {
        return {
          accepted: false,
          mode: "demo",
          filename: file.name,
          sizeBytes: file.size,
          params,
          message: "Media loaded locally in preview mode. Start the Flask + YOLO/OpenCV backend on port 5000 for real detection."
        };
      }

      const formData = new FormData();
      formData.append("video", file);
      formData.append("conf_threshold", String(params.conf ?? 0.45));
      formData.append("iou_threshold", String(params.iou ?? 0.50));
      formData.append("zone", params.zone ?? "CAM-01");

      return requestJson(`${this.baseUrl}/api/upload`, {
        method: "POST",
        body: formData
      });
    }

    async uploadVideo(file, params = {}) {
      return this.uploadMedia(file, params);
    }

    async detectFrame(frameBlob, params = {}) {
      if (this.demoMode) {
        return { detections: [] };
      }
      const formData = new FormData();
      formData.append("frame", frameBlob, "frame.jpg");
      formData.append("conf_threshold", String(params.conf ?? 0.45));
      formData.append("iou_threshold", String(params.iou ?? 0.50));
      formData.append("zone", params.zone ?? "CAM-01");
      if (params.record) {
        formData.append("record", "1");
      }
      return requestJson(`${this.baseUrl}/api/detect/frame`, {
        method: "POST",
        body: formData
      });
    }

    async notifyCameraStart(params = {}) {
      if (this.demoMode) {
        return {
          mode: "demo",
          streamUrl: null,
          message: "Local browser webcam preview active. Start the Flask + OpenCV/YOLO backend for live AI detection."
        };
      }
      return requestJson(`${this.baseUrl}/api/camera/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params)
      });
    }

    async notifyCameraStop() {
      if (this.demoMode) return null;
      return requestJson(`${this.baseUrl}/api/camera/stop`, { method: "POST" });
    }

    #buildSampleDashboard() {
      const detections = global.PyroSampleData.detections;
      const fireCount = detections.filter((d) => d.label === "FIRE").length;
      const smokeCount = detections.filter((d) => d.label === "SMOKE").length;
      const avgConfidence = detections.length
        ? detections.reduce((sum, d) => sum + d.confidence, 0) / detections.length
        : 0;

      return {
        source: "demo",
        systemStatus: global.PyroSampleData.systemStatus,
        totals: {
          total: detections.length,
          fire: fireCount,
          smoke: smokeCount,
          avgConfidence
        },
        timeline: global.PyroSampleData.timeline
      };
    }
  }

  global.PyroAPI = new PyroWatchAPI();
})(window);
