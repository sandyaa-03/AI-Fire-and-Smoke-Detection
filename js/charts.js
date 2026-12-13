/**
 * Canvas visualizers for PyroWatch AI:
 * 1. Hourly Fire vs Smoke sample timeline chart
 * 2. Sample annotated detection frames with YOLO-style bounding boxes
 */
(function (global) {
  function drawTimelineChart(canvas, timeline) {
    if (!canvas || !timeline || !timeline.length) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(rect.width || 600, 320);
    const height = 240;

    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);

    ctx.clearRect(0, 0, width, height);

    const pad = { top: 20, right: 20, bottom: 34, left: 38 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxVal = Math.max(
      4,
      ...timeline.map((p) => Math.max(p.fire, p.smoke))
    );
    const yTicks = 4;

    // Grid & Y-axis labels
    ctx.font = "11px 'JetBrains Mono', Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let i = 0; i <= yTicks; i++) {
      const val = Math.round((maxVal / yTicks) * i);
      const y = pad.top + plotH - (plotH * i) / yTicks;

      ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();

      ctx.fillStyle = "#9ca3af";
      ctx.fillText(String(val), pad.left - 10, y);
    }

    const xStep = plotW / Math.max(timeline.length - 1, 1);

    // X-axis labels
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    timeline.forEach((pt, idx) => {
      const x = pad.left + idx * xStep;
      ctx.fillStyle = "#9ca3af";
      ctx.fillText(pt.hour, x, height - pad.bottom + 10);
    });

    function drawSeries(key, strokeColor, fillTop) {
      const coords = timeline.map((pt, idx) => ({
        x: pad.left + idx * xStep,
        y: pad.top + plotH - (pt[key] / maxVal) * plotH
      }));

      // Area fill
      const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
      grad.addColorStop(0, fillTop);
      grad.addColorStop(1, "rgba(0, 0, 0, 0)");

      ctx.beginPath();
      coords.forEach((c, i) => (i === 0 ? ctx.moveTo(c.x, c.y) : ctx.lineTo(c.x, c.y)));
      ctx.lineTo(coords[coords.length - 1].x, pad.top + plotH);
      ctx.lineTo(coords[0].x, pad.top + plotH);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      // Line
      ctx.beginPath();
      coords.forEach((c, i) => (i === 0 ? ctx.moveTo(c.x, c.y) : ctx.lineTo(c.x, c.y)));
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2.5;
      ctx.stroke();

      // Points
      coords.forEach((c) => {
        ctx.beginPath();
        ctx.arc(c.x, c.y, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#111318";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = strokeColor;
        ctx.stroke();
      });
    }

    drawSeries("smoke", "#f97316", "rgba(249, 115, 22, 0.25)");
    drawSeries("fire", "#ef4444", "rgba(239, 68, 68, 0.25)");
  }

  function drawAnnotatedFrame(canvas, detection) {
    if (!canvas || !detection) return;
    const w = canvas.width || 960;
    const h = canvas.height || 540;
    const ctx = canvas.getContext("2d");

    // 1. Dark CCTV / Industrial backdrop
    const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
    bgGrad.addColorStop(0, "#0b0d12");
    bgGrad.addColorStop(0.65, "#141821");
    bgGrad.addColorStop(1, "#090a0d");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Subtle perspective grid floor
    ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= w; x += 64) {
      ctx.beginPath();
      ctx.moveTo(x, h * 0.62);
      ctx.lineTo(w / 2 + (x - w / 2) * 1.6, h);
      ctx.stroke();
    }
    for (let y = h * 0.62; y <= h; y += 36) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Industrial silhouettes
    ctx.fillStyle = "rgba(255, 255, 255, 0.03)";
    if (detection.sceneTheme === "warehouse") {
      ctx.fillRect(70, 90, 120, 290);
      ctx.fillRect(760, 100, 130, 280);
    } else if (detection.sceneTheme === "boiler") {
      ctx.fillRect(110, 140, 180, 240);
      ctx.fillRect(670, 120, 150, 260);
    } else if (detection.sceneTheme === "loading") {
      ctx.fillRect(80, 110, 230, 260);
      ctx.fillRect(710, 150, 170, 220);
    } else {
      ctx.fillRect(90, 160, 140, 210);
      ctx.fillRect(730, 140, 130, 230);
    }

    // 2. Render visual cue inside each bounding box (purely illustrative sample)
    const boxes = [
      { label: detection.label, confidence: detection.confidence, bbox: detection.bbox },
      ...(detection.extraBoxes || [])
    ];

    const scaleX = w / (detection.frameSize?.width || 960);
    const scaleY = h / (detection.frameSize?.height || 540);

    boxes.forEach((boxObj) => {
      const bx = boxObj.bbox.x * scaleX;
      const by = boxObj.bbox.y * scaleY;
      const bw = boxObj.bbox.w * scaleX;
      const bh = boxObj.bbox.h * scaleY;
      const cx = bx + bw / 2;
      const cy = by + bh / 2;

      const isFire = boxObj.label === "FIRE";
      const glow = ctx.createRadialGradient(
        cx,
        cy + bh * 0.1,
        bw * 0.08,
        cx,
        cy,
        Math.max(bw, bh) * 0.65
      );

      if (isFire) {
        glow.addColorStop(0, "rgba(254, 240, 138, 0.85)");
        glow.addColorStop(0.35, "rgba(249, 115, 22, 0.72)");
        glow.addColorStop(0.7, "rgba(239, 68, 68, 0.42)");
        glow.addColorStop(1, "rgba(239, 68, 68, 0)");
      } else {
        glow.addColorStop(0, "rgba(209, 213, 219, 0.45)");
        glow.addColorStop(0.55, "rgba(156, 163, 175, 0.25)");
        glow.addColorStop(1, "rgba(107, 114, 128, 0)");
      }
      ctx.fillStyle = glow;
      ctx.fillRect(bx - 16, by - 16, bw + 32, bh + 32);
    });

    // 3. Draw YOLO Bounding Boxes & Confidence Tags
    boxes.forEach((boxObj) => {
      const bx = boxObj.bbox.x * scaleX;
      const by = boxObj.bbox.y * scaleY;
      const bw = boxObj.bbox.w * scaleX;
      const bh = boxObj.bbox.h * scaleY;
      const isFire = boxObj.label === "FIRE";
      const color = isFire ? "#ef4444" : "#f97316";

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, w / 360);
      ctx.strokeRect(bx, by, bw, bh);

      // Corner ticks
      const tick = Math.min(18, bw * 0.22, bh * 0.22);
      ctx.lineWidth = Math.max(3, w / 240);
      ctx.beginPath();
      // Top-left
      ctx.moveTo(bx, by + tick); ctx.lineTo(bx, by); ctx.lineTo(bx + tick, by);
      // Top-right
      ctx.moveTo(bx + bw - tick, by); ctx.lineTo(bx + bw, by); ctx.lineTo(bx + bw, by + tick);
      // Bottom-left
      ctx.moveTo(bx, by + bh - tick); ctx.lineTo(bx, by + bh); ctx.lineTo(bx + tick, by + bh);
      // Bottom-right
      ctx.moveTo(bx + bw - tick, by + bh); ctx.lineTo(bx + bw, by + bh); ctx.lineTo(bx + bw, by + bh - tick);
      ctx.stroke();

      // Label Pill
      const text = `${boxObj.label} ${(boxObj.confidence * 100).toFixed(1)}%`;
      const fontSize = Math.max(11, Math.round(w / 52));
      ctx.font = `700 ${fontSize}px 'JetBrains Mono', Consolas, monospace`;
      const textW = ctx.measureText(text).width;
      const pillW = textW + 14;
      const pillH = fontSize + 10;
      const pillY = by - pillH - 2 > 4 ? by - pillH - 2 : by + 2;

      ctx.fillStyle = color;
      ctx.fillRect(bx, pillY, pillW, pillH);

      ctx.fillStyle = "#ffffff";
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillText(text, bx + 7, pillY + pillH / 2);
      ctx.restore();
    });

    // 4. Camera / Sample Watermark
    const hudFont = Math.max(10, Math.round(w / 62));
    ctx.font = `600 ${hudFont}px 'JetBrains Mono', Consolas, monospace`;
    ctx.fillStyle = "rgba(255, 255, 255, 0.72)";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(`${detection.camera}  |  ${detection.timestamp}`, 14, h - 12);

    ctx.textAlign = "right";
    ctx.fillStyle = "rgba(251, 146, 60, 0.9)";
    ctx.fillText("SAMPLE DEMO FRAME", w - 14, h - 12);
  }

  global.PyroCharts = {
    drawTimelineChart,
    drawAnnotatedFrame
  };
})(window);
