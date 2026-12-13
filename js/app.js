/**
 * PyroWatch AI — Main Frontend Controller
 * Manages navigation, Dashboard telemetry, Live Monitoring (image/video/camera),
 * Detection Results, Alerts, Detection History, and About views.
 */
(function () {
  const PAGE_META = {
    dashboard: {
      title: "Dashboard",
      subtitle: "System status, detection metrics, and pipeline health"
    },
    monitoring: {
      title: "Live Monitoring",
      subtitle: "Image upload, video processing, live camera, and YOLO parameters"
    },
    results: {
      title: "Detection Results",
      subtitle: "FIRE & SMOKE bounding boxes and confidence scores"
    },
    alerts: {
      title: "Alerts",
      subtitle: "Timestamped fire and smoke warning feed"
    },
    history: {
      title: "Detection History",
      subtitle: "Searchable log of previous detections"
    },
    about: {
      title: "About",
      subtitle: "Project overview, technologies, and Flask integration contract"
    }
  };

  const state = {
    currentPage: "dashboard",
    dashboard: null,
    detections: [],
    alerts: [],
    resultFilter: "ALL",
    resultMinConf: 0.25,
    selectedResultId: null,
    alertFilter: "ALL",
    historyQuery: "",
    historyClass: "ALL",
    cameraStream: null,
    cameraTimerId: null,
    cameraBusy: false,
    lastCameraRecordAt: 0,
    uploadedObjectUrl: null,
    videoFrameDetections: []
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function $(id) {
    return document.getElementById(id);
  }

  function isBackendLive() {
    return Boolean(window.PyroAPI && !window.PyroAPI.demoMode);
  }

  function isModelLoaded() {
    return Boolean(
      isBackendLive() &&
      state.dashboard &&
      state.dashboard.systemStatus &&
      state.dashboard.systemStatus.yoloModelLoaded
    );
  }

  // ---- Navigation & Clock ----
  function switchPage(pageId) {
    if (!PAGE_META[pageId]) return;
    state.currentPage = pageId;

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === pageId);
    });

    document.querySelectorAll(".page-view").forEach((view) => {
      view.classList.toggle("active", view.id === `page-${pageId}`);
    });

    $("page-title").textContent = PAGE_META[pageId].title;
    $("page-subtitle").textContent = PAGE_META[pageId].subtitle;

    closeMobileSidebar();

    if (pageId === "dashboard" && state.dashboard) {
      requestAnimationFrame(() => {
        window.PyroCharts.drawTimelineChart($("timeline-chart"), state.dashboard.timeline);
      });
    }
  }

  function openMobileSidebar() {
    $("sidebar").classList.add("open");
    $("sidebar-backdrop").classList.add("open");
  }

  function closeMobileSidebar() {
    $("sidebar").classList.remove("open");
    $("sidebar-backdrop").classList.remove("open");
  }

  function updateClock() {
    const now = new Date();
    $("topbar-clock").textContent = now.toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit"
    });
  }

  // ---- System Mode & Pipeline Status UI ----
  function updateConnectionIndicators() {
    const dot = $("sidebar-backend-dot");
    const label = $("sidebar-backend-label");
    const desc = $("sidebar-backend-desc");
    const modelMeta = $("sidebar-model-meta");
    const cvMeta = $("sidebar-cv-meta");
    const pillText = $("mode-pill-text");
    const noticeText = $("dashboard-notice-text");

    const flaskBadge = $("health-flask-badge");
    const yoloBadge = $("health-yolo-badge");
    const yoloMeta = $("health-yolo-meta");
    const opencvBadge = $("health-opencv-badge");
    const opencvMeta = $("health-opencv-meta");

    if (!isBackendLive()) {
      dot.className = "status-dot status-demo";
      label.textContent = "Demo Mode";
      desc.textContent = "Flask backend not detected. Showing isolated sample data.";
      pillText.textContent = "SAMPLE DATA MODE";
      noticeText.innerHTML =
        "<strong>Demonstration Mode:</strong> Flask backend is unreachable, so sample data is shown. Start <code>python app.py</code> on port 5000 for live YOLO inference.";
      return;
    }

    const health = (state.dashboard && state.dashboard.health) || window.PyroAPI.health || {};
    const modelLoaded = Boolean(health.yoloModelLoaded);

    flaskBadge.className = "badge badge-ok";
    flaskBadge.textContent = "ONLINE";

    opencvMeta.textContent = `OpenCV ${health.opencvVersion || "installed"}`;
    opencvBadge.className = health.opencvAvailable ? "badge badge-ok" : "badge badge-fire";
    opencvBadge.textContent = health.opencvAvailable ? "READY" : "UNAVAILABLE";

    modelMeta.textContent = `Model: ${health.yoloModelName || "YOLOv8"}`;
    cvMeta.textContent = `CV: ${health.opencvVersion || "OpenCV"}`;

    $("kpi-status-badge").textContent = "Flask Connected";
    $("kpi-status-sub").textContent = modelLoaded ? "Real Inference" : "Model Error";
    $("kpi-dataset-badge").textContent = "Real Detections";
    $("timeline-panel-title").textContent = "Detection Activity Timeline";
    $("recent-alerts-title").textContent = "Latest Alerts";
    $("recent-history-title").textContent = "Recent Detections";
    $("inspector-subtitle").textContent = "YOLO detection output schema";

    if (modelLoaded) {
      dot.className = "status-dot status-online";
      label.textContent = "YOLO Backend Online";
      desc.textContent = `${health.yoloModelSource || health.yoloModelName} loaded and ready.`;
      pillText.textContent = "LIVE YOLO BACKEND";

      yoloBadge.className = "badge badge-ok";
      yoloBadge.textContent = "LOADED";
      yoloMeta.textContent = `${health.yoloModelName} (fire, smoke)`;

      noticeText.innerHTML =
        `<strong>Live AI Backend Connected:</strong> Using <code>${escapeHtml(health.yoloModelName)}</code> (${escapeHtml(health.yoloModelSource || "Ultralytics YOLO")}) + OpenCV ${escapeHtml(health.opencvVersion)}. Upload an image or video in <strong>Live Monitoring</strong> to run real detection.`;
    } else {
      dot.className = "status-dot status-demo";
      label.textContent = "Model Unavailable";
      desc.textContent = health.modelError || "YOLO weights failed to load.";
      pillText.textContent = "MODEL UNAVAILABLE";

      yoloBadge.className = "badge badge-fire";
      yoloBadge.textContent = "UNAVAILABLE";
      yoloMeta.textContent = health.modelError || "Model weights missing";

      noticeText.innerHTML =
        `<strong>Model Unavailable:</strong> ${escapeHtml(health.modelError || "YOLO model could not be loaded.")} No fake predictions will be generated.`;
    }
  }

  // ---- Dashboard Rendering ----
  function renderDashboard() {
    if (!state.dashboard) return;
    updateConnectionIndicators();

    const { systemStatus, totals, timeline } = state.dashboard;

    $("kpi-system-status").textContent = systemStatus.statusLabel;
    $("kpi-total-detections").textContent = String(totals.total);
    $("kpi-fire-detections").textContent = String(totals.fire);
    $("kpi-smoke-detections").textContent = String(totals.smoke);
    $("kpi-avg-conf").textContent = totals.total
      ? `Avg Conf: ${(totals.avgConfidence * 100).toFixed(1)}%`
      : "Avg Conf: --%";

    const firePct = totals.total ? Math.round((totals.fire / totals.total) * 100) : 0;
    const smokePct = totals.total ? Math.round((totals.smoke / totals.total) * 100) : 0;
    $("kpi-fire-share").textContent = `${firePct}% of total`;
    $("kpi-smoke-share").textContent = `${smokePct}% of total`;

    window.PyroCharts.drawTimelineChart($("timeline-chart"), timeline);

    const recentAlertsEl = $("dashboard-recent-alerts");
    const topAlerts = state.alerts.slice(0, 4);
    recentAlertsEl.innerHTML = topAlerts.length
      ? topAlerts
          .map(
            (a) => `
          <div class="mini-row">
            <div class="mini-row-main">
              <span class="mini-row-title">${escapeHtml(a.camera)}</span>
              <span class="mini-row-sub">${escapeHtml(a.timestamp)} • ${(a.confidence * 100).toFixed(0)}% conf</span>
            </div>
            <span class="badge ${a.label === "FIRE" ? "badge-fire" : "badge-smoke"}">${escapeHtml(a.label)}</span>
          </div>`
          )
          .join("")
      : `<div class="empty-state">${isBackendLive() ? "No real alerts triggered yet." : "No alerts available."}</div>`;

    const recentHistoryEl = $("dashboard-recent-history");
    const topDetections = state.detections.slice(0, 4);
    recentHistoryEl.innerHTML = topDetections.length
      ? topDetections
          .map(
            (d) => `
          <div class="mini-row">
            <div class="mini-row-main">
              <span class="mini-row-title">${escapeHtml(d.id)} — ${escapeHtml(d.camera)}</span>
              <span class="mini-row-sub">${escapeHtml(d.timestamp)} • [${d.bbox.x}, ${d.bbox.y}, ${d.bbox.w}, ${d.bbox.h}]</span>
            </div>
            <span class="badge ${d.label === "FIRE" ? "badge-fire" : "badge-smoke"}">${escapeHtml(d.label)} ${(d.confidence * 100).toFixed(0)}%</span>
          </div>`
          )
          .join("")
      : `<div class="empty-state">${isBackendLive() ? "No real detections yet. Upload an image or video in Live Monitoring." : "No detections available."}</div>`;
  }

  async function refreshBackendData() {
    const [dashData, detData, alertData] = await Promise.all([
      window.PyroAPI.getDashboardData(),
      window.PyroAPI.getDetections(),
      window.PyroAPI.getAlerts()
    ]);

    state.dashboard = dashData;
    state.detections = detData.items;
    state.alerts = alertData.items;

    renderDashboard();
    renderResults();
    renderAlerts();
    renderHistory();
  }

  // ---- Live Monitoring & Overlay Rendering ----
  function hideAllVideoLayers() {
    $("video-placeholder").classList.add("hidden");
    $("live-video").classList.add("hidden");
    $("uploaded-video").classList.add("hidden");
    $("annotated-image").classList.add("hidden");
    $("sample-frame-canvas").classList.add("hidden");
    $("overlay-canvas").classList.add("hidden");
  }

  function clearOverlayCanvas() {
    const canvas = $("overlay-canvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function drawOverlayBoxes(mediaEl, boxes, sourceW, sourceH) {
    const canvas = $("overlay-canvas");
    if (!mediaEl || !canvas) return;

    const stageRect = $("video-stage").getBoundingClientRect();
    const cw = Math.max(1, Math.round(stageRect.width));
    const ch = Math.max(1, Math.round(stageRect.height));
    canvas.width = cw;
    canvas.height = ch;

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);
    if (!boxes || !boxes.length || !sourceW || !sourceH) return;

    // Account for `object-fit: contain` letterboxing
    const scale = Math.min(cw / sourceW, ch / sourceH);
    const drawnW = sourceW * scale;
    const drawnH = sourceH * scale;
    const offsetX = (cw - drawnW) / 2;
    const offsetY = (ch - drawnH) / 2;

    boxes.forEach((b) => {
      const bx = offsetX + b.bbox.x * scale;
      const by = offsetY + b.bbox.y * scale;
      const bw = b.bbox.w * scale;
      const bh = b.bbox.h * scale;
      const color = b.label === "FIRE" ? "#ef4444" : "#f97316";

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(bx, by, bw, bh);

      const labelText = `${b.label} ${(b.confidence * 100).toFixed(1)}%`;
      ctx.font = "700 12px 'JetBrains Mono', Consolas, monospace";
      const textW = ctx.measureText(labelText).width;
      const pillH = 20;
      const pillY = by - pillH - 2 > 2 ? by - pillH - 2 : by + 2;

      ctx.fillStyle = color;
      ctx.fillRect(bx, pillY, textW + 12, pillH);
      ctx.fillStyle = "#ffffff";
      ctx.textBaseline = "middle";
      ctx.fillText(labelText, bx + 6, pillY + pillH / 2);
    });
  }

  function setStreamBadges(sourceLabel, resLabel, streamStatePill, aiBadgeText) {
    $("hud-source-label").textContent = `SOURCE: ${sourceLabel}`;
    $("hud-resolution-label").textContent = `RES: ${resLabel}`;
    $("stream-source-badge").textContent = sourceLabel;
    $("stream-ai-badge").textContent = aiBadgeText;

    const pill = $("nav-stream-pill");
    pill.textContent = streamStatePill;
    pill.classList.toggle("active-stream", streamStatePill === "LIVE" || streamStatePill === "PREVIEW");
  }

  async function sendLiveCameraFrame() {
    if (state.cameraBusy || !state.cameraStream || !isModelLoaded()) return;
    const videoEl = $("live-video");
    if (!videoEl.videoWidth || !videoEl.videoHeight) return;

    state.cameraBusy = true;
    try {
      const capCanvas = document.createElement("canvas");
      capCanvas.width = videoEl.videoWidth;
      capCanvas.height = videoEl.videoHeight;
      capCanvas.getContext("2d").drawImage(videoEl, 0, 0, capCanvas.width, capCanvas.height);

      const blob = await new Promise((resolve) => capCanvas.toBlob(resolve, "image/jpeg", 0.85));
      if (!blob) return;

      const now = Date.now();
      const shouldRecord = now - state.lastCameraRecordAt > 5000;
      const res = await window.PyroAPI.detectFrame(blob, {
        conf: Number($("param-conf").value),
        iou: Number($("param-iou").value),
        zone: $("param-zone").value,
        record: shouldRecord
      });

      const boxes = res.detections || [];
      drawOverlayBoxes(videoEl, boxes, res.frameSize.width, res.frameSize.height);
      setStreamBadges(
        "LIVE WEBCAM",
        `${res.frameSize.width}x${res.frameSize.height}`,
        "LIVE",
        `YOLO: ${boxes.length} DET (${res.inferenceMs} ms)`
      );

      if (boxes.length && res.recordId) {
        state.lastCameraRecordAt = now;
        $("monitoring-feedback").textContent =
          `Live YOLO detected ${boxes.map((b) => `${b.label} ${(b.confidence * 100).toFixed(1)}%`).join(", ")} (logged as ${res.recordId}).`;
        await refreshBackendData();
      }
    } catch (err) {
      $("monitoring-feedback").textContent = `Live inference error: ${err.message}`;
    } finally {
      state.cameraBusy = false;
    }
  }

  async function startCameraPreview() {
    stopCameraPreview(false);
    clearUploadedMedia(false);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("monitoring-feedback").textContent =
        "Camera access is not supported in this browser context (requires HTTPS or localhost). Use 'Upload Image / Video' instead.";
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      state.cameraStream = stream;
      const videoEl = $("live-video");
      videoEl.srcObject = stream;

      hideAllVideoLayers();
      videoEl.classList.remove("hidden");
      $("overlay-canvas").classList.remove("hidden");
      clearOverlayCanvas();

      $("btn-start-camera").disabled = true;
      $("btn-stop-camera").disabled = false;

      if (!isBackendLive()) {
        setStreamBadges("LOCAL WEBCAM", "--", "PREVIEW", "AI: BACKEND REQUIRED");
        $("stream-status-text").textContent = "Local webcam preview active (no backend connected)";
        $("monitoring-feedback").textContent =
          "Local camera preview active. Start Flask on port 5000 for live YOLO inference.";
        return;
      }

      const apiRes = await window.PyroAPI.notifyCameraStart({
        conf: Number($("param-conf").value),
        iou: Number($("param-iou").value),
        zone: $("param-zone").value
      });

      setStreamBadges("LIVE WEBCAM", "--", "LIVE", "YOLO: STREAMING");
      $("stream-status-text").textContent = "Live webcam connected to YOLO + OpenCV backend";
      $("monitoring-feedback").textContent = apiRes.message;

      state.cameraTimerId = setInterval(sendLiveCameraFrame, 800);
    } catch (err) {
      $("monitoring-feedback").textContent =
        err.status === 503
          ? `Model Unavailable: ${err.message}`
          : `Unable to start camera (${err.message || err.name || "Permission/Device unavailable"}).`;
      if (err.status === 503) {
        stopCameraPreview(true);
        $("monitoring-feedback").textContent = `Model Unavailable: ${err.message}`;
      }
    }
  }

  function stopCameraPreview(resetToIdle = true) {
    if (state.cameraTimerId) {
      clearInterval(state.cameraTimerId);
      state.cameraTimerId = null;
    }
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    const videoEl = $("live-video");
    videoEl.srcObject = null;
    $("btn-start-camera").disabled = false;
    $("btn-stop-camera").disabled = true;

    if (isBackendLive()) {
      window.PyroAPI.notifyCameraStop().catch(() => {});
    }

    if (resetToIdle) {
      hideAllVideoLayers();
      clearOverlayCanvas();
      $("video-placeholder").classList.remove("hidden");
      setStreamBadges("NO SOURCE", "--", "IDLE", isModelLoaded() ? "YOLO: READY" : "AI: CHECK STATUS");
      $("stream-status-text").textContent = "Feed idle — Upload an image or video, or start camera";
      $("monitoring-feedback").textContent = "Camera stopped.";
    }
  }

  async function handleMediaUpload(file) {
    if (!file) return;
    const isImage = file.type.startsWith("image/") || /\.(jpg|jpeg|png|webp|bmp)$/i.test(file.name);
    const isVideo = file.type.startsWith("video/") || /\.(mp4|webm|mov|avi|mkv)$/i.test(file.name);

    if (!isImage && !isVideo) {
      $("monitoring-feedback").textContent =
        `Unsupported file "${file.name}". Upload an image (JPG, PNG, WEBP, BMP) or video (MP4, WebM, MOV, AVI).`;
      return;
    }

    stopCameraPreview(false);
    clearUploadedMedia(false);

    const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
    $("uploaded-file-meta").textContent = `${file.name} (${sizeMb} MB)`;
    $("btn-clear-upload").classList.remove("hidden");

    const params = {
      conf: Number($("param-conf").value),
      iou: Number($("param-iou").value),
      zone: $("param-zone").value
    };

    if (isImage) {
      const localUrl = URL.createObjectURL(file);
      state.uploadedObjectUrl = localUrl;
      const imgEl = $("annotated-image");
      imgEl.src = localUrl;
      hideAllVideoLayers();
      imgEl.classList.remove("hidden");
      $("stream-status-text").textContent = `Running YOLO + OpenCV inference on image: ${file.name}`;
      $("monitoring-feedback").textContent = "Uploading image to Flask backend for YOLO detection...";
      setStreamBadges("IMAGE UPLOAD", "--", "PREVIEW", "YOLO: PROCESSING");

      try {
        const result = await window.PyroAPI.uploadMedia(file, params);
        if (result.annotatedImageUrl) {
          imgEl.src = `${result.annotatedImageUrl}?t=${Date.now()}`;
        }
        const resLabel = result.frameSize ? `${result.frameSize.width}x${result.frameSize.height}` : "--";
        const detCount = (result.detections || []).length;
        setStreamBadges(
          "IMAGE • YOLO",
          resLabel,
          "DONE",
          isBackendLive() ? `YOLO: ${detCount} DETECTION(S)` : "PREVIEW ONLY"
        );
        $("stream-status-text").textContent = `Image result: ${file.name}`;
        $("monitoring-feedback").textContent = result.message;

        if (isBackendLive()) {
          await refreshBackendData();
        }
      } catch (err) {
        setStreamBadges("IMAGE • ERROR", "--", "ERROR", "MODEL / SERVER ERROR");
        $("monitoring-feedback").textContent = `Detection failed: ${err.message}`;
      }
      return;
    }

    // Video upload flow
    const videoUrl = URL.createObjectURL(file);
    state.uploadedObjectUrl = videoUrl;
    const uploadedVideo = $("uploaded-video");
    uploadedVideo.src = videoUrl;
    hideAllVideoLayers();
    uploadedVideo.classList.remove("hidden");
    $("overlay-canvas").classList.remove("hidden");
    clearOverlayCanvas();

    $("stream-status-text").textContent = `Processing video with YOLO + OpenCV: ${file.name}`;
    $("monitoring-feedback").textContent = "Uploading and running YOLO frame-by-frame video detection (this may take a few seconds on CPU)...";
    setStreamBadges("VIDEO UPLOAD", "--", "PREVIEW", "YOLO: PROCESSING");

    try {
      const result = await window.PyroAPI.uploadMedia(file, params);
      state.videoFrameDetections = result.frameDetections || [];

      const meta = result.videoMetadata || {};
      const resLabel = meta.width && meta.height ? `${meta.width}x${meta.height}` : "--";
      const totalDetFrames = state.videoFrameDetections.length;

      setStreamBadges(
        "VIDEO • YOLO",
        resLabel,
        "DONE",
        isBackendLive() ? `YOLO: ${totalDetFrames} HIT FRAME(S)` : "PREVIEW ONLY"
      );
      $("stream-status-text").textContent = `Video analyzed: ${file.name}`;
      $("monitoring-feedback").textContent = result.message;

      // Sync detected bounding boxes to playback time
      uploadedVideo.ontimeupdate = () => {
        if (!state.videoFrameDetections.length) {
          clearOverlayCanvas();
          return;
        }
        const t = uploadedVideo.currentTime;
        let closest = null;
        let bestDiff = 0.65;
        for (const f of state.videoFrameDetections) {
          const diff = Math.abs(f.timestampSec - t);
          if (diff <= bestDiff) {
            bestDiff = diff;
            closest = f;
          }
        }
        drawOverlayBoxes(
          uploadedVideo,
          closest ? closest.boxes : [],
          meta.width || uploadedVideo.videoWidth,
          meta.height || uploadedVideo.videoHeight
        );
      };

      if (isBackendLive()) {
        await refreshBackendData();
      }
    } catch (err) {
      setStreamBadges("VIDEO • ERROR", "--", "ERROR", "MODEL / SERVER ERROR");
      $("monitoring-feedback").textContent = `Video detection failed: ${err.message}`;
    }
  }

  function clearUploadedMedia(resetToIdle = true) {
    if (state.uploadedObjectUrl) {
      URL.revokeObjectURL(state.uploadedObjectUrl);
      state.uploadedObjectUrl = null;
    }
    state.videoFrameDetections = [];

    const uploadedVideo = $("uploaded-video");
    uploadedVideo.pause();
    uploadedVideo.ontimeupdate = null;
    uploadedVideo.removeAttribute("src");
    uploadedVideo.load();

    $("annotated-image").removeAttribute("src");
    clearOverlayCanvas();

    $("video-upload-input").value = "";
    $("uploaded-file-meta").textContent = "No file selected";
    $("btn-clear-upload").classList.add("hidden");

    if (resetToIdle) {
      hideAllVideoLayers();
      $("video-placeholder").classList.remove("hidden");
      setStreamBadges("NO SOURCE", "--", "IDLE", isModelLoaded() ? "YOLO: READY" : "AI: CHECK STATUS");
      $("stream-status-text").textContent = "Feed idle — Upload an image or video, or start camera";
      $("monitoring-feedback").textContent = "Uploaded media cleared.";
    }
  }

  function previewSampleAnnotatedFrame() {
    stopCameraPreview(false);
    clearUploadedMedia(false);

    const sample = window.PyroSampleData && window.PyroSampleData.detections[0];
    if (!sample) return;

    const canvas = $("sample-frame-canvas");
    hideAllVideoLayers();
    canvas.classList.remove("hidden");
    window.PyroCharts.drawAnnotatedFrame(canvas, sample);

    setStreamBadges("SAMPLE DEMO FRAME", "960x540", "SAMPLE", "STATIC SAMPLE DATA");
    $("stream-status-text").textContent = `Displaying static sample frame (${sample.id} — ${sample.camera})`;
    $("monitoring-feedback").textContent =
      "Showing static sample demonstration frame with pre-labeled bounding boxes. Upload an image or video for real YOLO detection.";
  }

  // ---- Detection Results ----
  function getFilteredResults() {
    return state.detections.filter((d) => {
      const matchesClass = state.resultFilter === "ALL" || d.label === state.resultFilter;
      const matchesConf = d.confidence >= state.resultMinConf;
      return matchesClass && matchesConf;
    });
  }

  function renderResults() {
    const filtered = getFilteredResults();
    const grid = $("results-grid");

    if (!filtered.length) {
      const msg = isBackendLive() && !state.detections.length
        ? "No real YOLO detections recorded yet. Upload an image or video in Live Monitoring to run inference."
        : "No detections match the current class and confidence filters.";
      grid.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
      $("result-inspector-body").innerHTML = `<div class="empty-state">Select a detection card to inspect its bounding box and YOLO JSON payload.</div>`;
      return;
    }

    if (!filtered.some((d) => d.id === state.selectedResultId)) {
      state.selectedResultId = filtered[0].id;
    }

    grid.innerHTML = filtered
      .map((d) => {
        const pct = (d.confidence * 100).toFixed(1);
        const cls = d.label === "FIRE" ? "fire" : "smoke";
        const isSelected = d.id === state.selectedResultId;
        const mediaHtml = d.annotatedImageUrl
          ? `<img src="${escapeHtml(d.annotatedImageUrl)}" alt="${escapeHtml(d.label)} detection" style="width:100%;height:100%;object-fit:cover;display:block;" />`
          : `<canvas width="480" height="270" data-canvas-id="${escapeHtml(d.id)}"></canvas>`;

        return `
          <article class="result-card ${isSelected ? "selected" : ""}" data-result-id="${escapeHtml(d.id)}" tabindex="0">
            <div class="result-canvas-wrap">
              ${mediaHtml}
            </div>
            <div class="result-card-body">
              <div class="result-card-top">
                <span class="badge ${d.label === "FIRE" ? "badge-fire" : "badge-smoke"}">${escapeHtml(d.label)} ${pct}%</span>
                <span class="mono muted">${escapeHtml(d.id)}</span>
              </div>
              <div class="result-zone">${escapeHtml(d.camera)}</div>
              <div class="confidence-bar">
                <div class="confidence-fill ${cls}" style="width: ${pct}%"></div>
              </div>
              <div class="result-meta">
                <span>Box: [${d.bbox.x}, ${d.bbox.y}, ${d.bbox.w}, ${d.bbox.h}]</span>
                <span>${escapeHtml(d.timestamp.split(" ")[1] || d.timestamp)}</span>
              </div>
            </div>
          </article>`;
      })
      .join("");

    // Render sample canvas only for demo items without a real annotatedImageUrl
    filtered.forEach((d) => {
      if (!d.annotatedImageUrl) {
        const canvas = grid.querySelector(`canvas[data-canvas-id="${d.id}"]`);
        if (canvas) {
          window.PyroCharts.drawAnnotatedFrame(canvas, d);
        }
      }
    });

    const selected = filtered.find((d) => d.id === state.selectedResultId) || filtered[0];
    renderResultInspector(selected);
  }

  function renderResultInspector(item) {
    if (!item) return;
    const allBoxes = [
      { label: item.label, confidence: item.confidence, bbox: item.bbox },
      ...(item.extraBoxes || [])
    ];

    const isDemoItem = item.isDemo !== undefined ? Boolean(item.isDemo) : !isBackendLive();
    const payload = {
      id: item.id,
      timestamp: item.timestamp,
      source: item.camera,
      demo_data: isDemoItem,
      detections: allBoxes.map((b) => ({
        class: b.label,
        confidence: Number(b.confidence.toFixed(4)),
        bbox_xywh: [b.bbox.x, b.bbox.y, b.bbox.w, b.bbox.h]
      }))
    };

    $("result-inspector-body").innerHTML = `
      <div class="inspector-kv">
        <div class="kv-row"><span>Detection ID</span><strong class="mono">${escapeHtml(item.id)}</strong></div>
        <div class="kv-row"><span>Primary Class</span><span class="badge ${item.label === "FIRE" ? "badge-fire" : "badge-smoke"}">${escapeHtml(item.label)}</span></div>
        <div class="kv-row"><span>Confidence</span><strong class="mono">${(item.confidence * 100).toFixed(1)}%</strong></div>
        <div class="kv-row"><span>Camera Zone</span><strong>${escapeHtml(item.camera)}</strong></div>
        <div class="kv-row"><span>Timestamp</span><span class="mono">${escapeHtml(item.timestamp)}</span></div>
        <div class="kv-row"><span>Bounding Box</span><span class="mono">x:${item.bbox.x}, y:${item.bbox.y}, w:${item.bbox.w}, h:${item.bbox.h}</span></div>
      </div>
      <div>
        <div class="muted" style="margin-bottom: 6px;">Inference Notes</div>
        <p style="margin: 0; font-size: 13px;">${escapeHtml(item.notes)}</p>
      </div>
      <div>
        <div class="muted" style="margin-bottom: 6px;">YOLO Output JSON</div>
        <pre class="json-preview">${escapeHtml(JSON.stringify(payload, null, 2))}</pre>
      </div>`;
  }

  // ---- Alerts ----
  function updateAlertBadge() {
    const activeCount = state.alerts.filter((a) => !a.acknowledged).length;
    const badge = $("nav-alert-badge");
    badge.textContent = String(activeCount);
    badge.style.display = activeCount > 0 ? "inline-flex" : "none";
  }

  function renderAlerts() {
    updateAlertBadge();

    const filtered = state.alerts.filter((a) => {
      if (state.alertFilter === "ACTIVE") return !a.acknowledged;
      if (state.alertFilter === "FIRE") return a.label === "FIRE";
      if (state.alertFilter === "SMOKE") return a.label === "SMOKE";
      return true;
    });

    const listEl = $("alerts-list");
    if (!filtered.length) {
      const msg = isBackendLive() && !state.alerts.length
        ? "No real fire or smoke alerts triggered yet."
        : "No alerts match the selected filter.";
      listEl.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map((a) => {
        const isFire = a.label === "FIRE";
        return `
          <article class="alert-card ${isFire ? "severity-fire" : ""} ${a.acknowledged ? "acknowledged" : ""}">
            <div class="alert-main">
              <div class="alert-title-row">
                <span class="badge ${isFire ? "badge-fire" : "badge-smoke"}">${escapeHtml(a.severity)} • ${escapeHtml(a.label)}</span>
                <span class="alert-title">${escapeHtml(a.camera)}</span>
                <span class="badge ${a.acknowledged ? "badge-neutral" : "badge-standby"}">${a.acknowledged ? "ACKNOWLEDGED" : "ACTIVE"}</span>
              </div>
              <p class="alert-desc">${escapeHtml(a.message)}</p>
              <div class="alert-meta">
                <span>Alert ID: ${escapeHtml(a.id)}</span>
                <span>Timestamp: ${escapeHtml(a.timestamp)}</span>
                <span>Confidence: ${(a.confidence * 100).toFixed(1)}%</span>
                <span>Ref: ${escapeHtml(a.detectionId)}</span>
              </div>
            </div>
            <div>
              ${
                a.acknowledged
                  ? `<button class="btn btn-ghost btn-sm" data-ack-id="${escapeHtml(a.id)}" type="button">Mark Active</button>`
                  : `<button class="btn btn-secondary btn-sm" data-ack-id="${escapeHtml(a.id)}" type="button">Acknowledge</button>`
              }
            </div>
          </article>`;
      })
      .join("");
  }

  // ---- Detection History ----
  function getFilteredHistory() {
    const q = state.historyQuery.trim().toLowerCase();
    return state.detections.filter((d) => {
      const matchesClass = state.historyClass === "ALL" || d.label === state.historyClass;
      const matchesQuery =
        !q ||
        d.id.toLowerCase().includes(q) ||
        d.camera.toLowerCase().includes(q) ||
        d.alertState.toLowerCase().includes(q) ||
        d.timestamp.toLowerCase().includes(q);
      return matchesClass && matchesQuery;
    });
  }

  function renderHistory() {
    const rows = getFilteredHistory();
    const tbody = $("history-table-body");

    if (!rows.length) {
      const msg = isBackendLive() && !state.detections.length
        ? "No real detections logged yet."
        : "No matching detection records found.";
      tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; padding: 28px; color: var(--text-secondary);">${escapeHtml(msg)}</td></tr>`;
      $("history-count-label").textContent = "Showing 0 records";
      return;
    }

    tbody.innerHTML = rows
      .map((d) => {
        const pct = (d.confidence * 100).toFixed(1);
        const stateClass =
          d.alertState === "ACTIVE"
            ? "badge-standby"
            : d.alertState === "RESOLVED"
            ? "badge-ok"
            : "badge-neutral";
        return `
          <tr>
            <td class="mono"><strong>${escapeHtml(d.id)}</strong></td>
            <td class="mono">${escapeHtml(d.timestamp)}</td>
            <td>${escapeHtml(d.camera)}</td>
            <td><span class="badge ${d.label === "FIRE" ? "badge-fire" : "badge-smoke"}">${escapeHtml(d.label)}</span></td>
            <td class="mono">${pct}%</td>
            <td class="mono">[${d.bbox.x}, ${d.bbox.y}, ${d.bbox.w}, ${d.bbox.h}]</td>
            <td><span class="badge ${stateClass}">${escapeHtml(d.alertState)}</span></td>
            <td>
              <button class="btn btn-ghost btn-sm" data-inspect-id="${escapeHtml(d.id)}" type="button">Inspect</button>
            </td>
          </tr>`;
      })
      .join("");

    const labelSuffix = isBackendLive() ? "real records" : "sample records";
    $("history-count-label").textContent = `Showing ${rows.length} of ${state.detections.length} ${labelSuffix}`;
  }

  function exportHistoryCsv() {
    const rows = getFilteredHistory();
    if (!rows.length) return;

    const header = ["ID", "Timestamp", "Camera", "Class", "Confidence", "BBox_X", "BBox_Y", "BBox_W", "BBox_H", "AlertState"];
    const lines = [
      header.join(","),
      ...rows.map((r) =>
        [
          r.id,
          `"${r.timestamp}"`,
          `"${r.camera.replace(/"/g, '""')}"`,
          r.label,
          r.confidence.toFixed(4),
          r.bbox.x,
          r.bbox.y,
          r.bbox.w,
          r.bbox.h,
          r.alertState
        ].join(",")
      )
    ];

    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = isBackendLive()
      ? "pyrowatch_detection_history.csv"
      : "pyrowatch_sample_detection_history.csv";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  // ---- Event Wiring ----
  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchPage(btn.dataset.page));
    });

    document.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => switchPage(btn.dataset.goto));
    });

    $("sidebar-open-btn").addEventListener("click", openMobileSidebar);
    $("sidebar-close-btn").addEventListener("click", closeMobileSidebar);
    $("sidebar-backdrop").addEventListener("click", closeMobileSidebar);

    $("btn-start-camera").addEventListener("click", startCameraPreview);
    $("btn-stop-camera").addEventListener("click", () => stopCameraPreview(true));
    $("btn-load-sample-frame").addEventListener("click", previewSampleAnnotatedFrame);
    $("btn-clear-upload").addEventListener("click", () => clearUploadedMedia(true));

    $("video-upload-input").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleMediaUpload(e.target.files[0]);
      }
    });

    const dropzone = $("upload-dropzone");
    dropzone.addEventListener("click", () => $("video-upload-input").click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        $("video-upload-input").click();
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleMediaUpload(e.dataTransfer.files[0]);
      }
    });

    $("param-conf").addEventListener("input", (e) => {
      $("param-conf-val").textContent = Number(e.target.value).toFixed(2);
    });
    $("param-iou").addEventListener("input", (e) => {
      $("param-iou-val").textContent = Number(e.target.value).toFixed(2);
    });

    document.querySelectorAll("[data-result-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-result-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.resultFilter = btn.dataset.resultFilter;
        renderResults();
      });
    });

    $("results-min-conf").addEventListener("input", (e) => {
      state.resultMinConf = Number(e.target.value);
      $("results-min-conf-val").textContent = `${Math.round(state.resultMinConf * 100)}%`;
      renderResults();
    });

    $("results-grid").addEventListener("click", (e) => {
      const card = e.target.closest(".result-card");
      if (!card) return;
      state.selectedResultId = card.dataset.resultId;
      renderResults();
    });

    document.querySelectorAll("[data-alert-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-alert-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.alertFilter = btn.dataset.alertFilter;
        renderAlerts();
      });
    });

    $("alerts-list").addEventListener("click", async (e) => {
      const ackBtn = e.target.closest("[data-ack-id]");
      if (!ackBtn) return;
      const alertId = ackBtn.dataset.ackId;
      if (isBackendLive()) {
        await window.PyroAPI.toggleAlertAck(alertId);
        await refreshBackendData();
        return;
      }
      const alertObj = state.alerts.find((a) => a.id === alertId);
      if (alertObj) {
        alertObj.acknowledged = !alertObj.acknowledged;
        renderAlerts();
      }
    });

    $("btn-ack-all").addEventListener("click", async () => {
      if (isBackendLive()) {
        await window.PyroAPI.acknowledgeAllAlerts();
        await refreshBackendData();
        return;
      }
      state.alerts.forEach((a) => {
        a.acknowledged = true;
      });
      renderAlerts();
    });

    $("btn-reset-alerts").addEventListener("click", async () => {
      const res = await window.PyroAPI.getAlerts();
      state.alerts = res.items;
      renderAlerts();
    });

    $("history-search").addEventListener("input", (e) => {
      state.historyQuery = e.target.value;
      renderHistory();
    });

    $("history-class-filter").addEventListener("change", (e) => {
      state.historyClass = e.target.value;
      renderHistory();
    });

    $("btn-export-csv").addEventListener("click", exportHistoryCsv);

    $("history-table-body").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-inspect-id]");
      if (!btn) return;
      state.selectedResultId = btn.dataset.inspectId;
      state.resultFilter = "ALL";
      state.resultMinConf = 0.30;
      $("results-min-conf").value = "0.30";
      $("results-min-conf-val").textContent = "30%";
      document.querySelectorAll("[data-result-filter]").forEach((b) => {
        b.classList.toggle("active", b.dataset.resultFilter === "ALL");
      });
      switchPage("results");
      renderResults();
    });

    window.addEventListener("resize", () => {
      if (state.currentPage === "dashboard" && state.dashboard) {
        window.PyroCharts.drawTimelineChart($("timeline-chart"), state.dashboard.timeline);
      }
    });
  }

  // ---- Init ----
  async function init() {
    updateClock();
    setInterval(updateClock, 1000);
    bindEvents();

    // Sync initial min-confidence slider label
    $("results-min-conf").value = String(state.resultMinConf);
    $("results-min-conf-val").textContent = `${Math.round(state.resultMinConf * 100)}%`;

    await window.PyroAPI.initConnection();
    await refreshBackendData();

    if (isBackendLive()) {
      $("monitoring-feedback").textContent = isModelLoaded()
        ? "YOLO + OpenCV backend connected. Upload an image or video (or start camera) for real fire/smoke detection."
        : `Model Unavailable: ${state.dashboard.systemStatus.modelError || "YOLO model failed to load."}`;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
