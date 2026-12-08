/* VERITAS — Print-Ready Forensic Report Renderer & Payload Binder */

(function () {
  "use strict";

  const SESSION_STORAGE_KEY = "veritas-latest-report";

  const MOCK_FORENSIC_REPORT = {
    session_metadata: {
      generated_at_iso: "2026-12-08T13:55:14.220Z",
      input_source: "03_urgent_transfer_us_male.mp3",
      duration_sec: 7.71,
      sample_rate: 16000,
      native_sample_rate: 24000,
      hop_sec: 0.5,
      telephony_filter_enabled: false,
      model_artifact: "veritas_model_int8.onnx",
      backend: "onnx_int8",
      calibration: {
        temperature: 0.9399,
        silence_rms_threshold: 0.008,
        spoof_alert_threshold: 0.511558,
        ema_smoothing_window: 3,
        trimmed_mean_fraction: 0.2,
        tandem_l1_reject_threshold: 0.88,
        tandem_consecutive_threshold: 0.78,
        tandem_consecutive_windows: 2,
      },
    },
    verdict: {
      final_verdict: "SYNTHETIC_SPOOF",
      overall_risk_score: 0.986,
      tandem_rejected: true,
      trimmed_mean_llr: -1.56,
      trimmed_p_spoof: 0.8262,
      active_voiced_windows: 13,
      silence_windows_gated: 1,
    },
    layer1_acoustic: {
      avg_inference_ms: 73.15,
      windows: [
        { window_index: 0, start_sec: 0.0, end_sec: 2.0, rms: 0.0894, llr: -0.55, acoustic_p_spoof: 0.6343, ema_p_spoof: 0.6343, fused_risk: 0.6343, label: "synthetic", inference_ms: 78.4 },
        { window_index: 1, start_sec: 0.5, end_sec: 2.5, rms: 0.0941, llr: -1.31, acoustic_p_spoof: 0.7871, ema_p_spoof: 0.7172, fused_risk: 0.7871, label: "synthetic", inference_ms: 74.1 },
        { window_index: 2, start_sec: 1.0, end_sec: 3.0, rms: 0.1028, llr: -3.35, acoustic_p_spoof: 0.9666, ema_p_spoof: 0.9114, fused_risk: 0.9666, label: "synthetic", inference_ms: 71.8 },
        { window_index: 3, start_sec: 1.5, end_sec: 3.5, rms: 0.0882, llr: -1.83, acoustic_p_spoof: 0.8614, ema_p_spoof: 0.8891, fused_risk: 0.8891, label: "synthetic", inference_ms: 72.3 },
        { window_index: 4, start_sec: 2.0, end_sec: 4.0, rms: 0.0965, llr: -3.99, acoustic_p_spoof: 0.9818, ema_p_spoof: 0.9541, fused_risk: 0.9818, label: "synthetic", inference_ms: 73.6 },
        { window_index: 5, start_sec: 2.5, end_sec: 4.5, rms: 0.0621, llr: 0.93, acoustic_p_spoof: 0.2831, ema_p_spoof: 0.7412, fused_risk: 0.9818, label: "genuine", inference_ms: 70.9 },
        { window_index: 6, start_sec: 3.0, end_sec: 5.0, rms: 0.0914, llr: -2.69, acoustic_p_spoof: 0.9364, ema_p_spoof: 0.8664, fused_risk: 0.9818, label: "synthetic", inference_ms: 72.7 },
        { window_index: 7, start_sec: 3.5, end_sec: 5.5, rms: 0.0837, llr: -0.86, acoustic_p_spoof: 0.7032, ema_p_spoof: 0.7966, fused_risk: 0.9818, label: "synthetic", inference_ms: 71.5 },
        { window_index: 8, start_sec: 4.0, end_sec: 6.0, rms: 0.0972, llr: -2.98, acoustic_p_spoof: 0.9517, ema_p_spoof: 0.8976, fused_risk: 0.9818, label: "synthetic", inference_ms: 74.0 },
        { window_index: 9, start_sec: 4.5, end_sec: 6.5, rms: 0.0908, llr: -2.01, acoustic_p_spoof: 0.8815, ema_p_spoof: 0.8897, fused_risk: 0.9818, label: "synthetic", inference_ms: 72.4 },
        { window_index: 10, start_sec: 5.0, end_sec: 7.0, rms: 0.0715, llr: 0.36, acoustic_p_spoof: 0.4121, ema_p_spoof: 0.6974, fused_risk: 0.9818, label: "genuine", inference_ms: 73.2 },
        { window_index: 11, start_sec: 5.5, end_sec: 7.5, rms: 0.0856, llr: -1.25, acoustic_p_spoof: 0.7769, ema_p_spoof: 0.7393, fused_risk: 0.9818, label: "synthetic", inference_ms: 72.9 },
        { window_index: 12, start_sec: 5.7, end_sec: 7.7, rms: 0.0793, llr: -0.56, acoustic_p_spoof: 0.6365, ema_p_spoof: 0.6918, fused_risk: 0.9860, label: "synthetic", inference_ms: 73.1 },
      ],
    },
    layer2_prosody: {
      prosody_risk: 0.14,
      notes: ["normal_variation"],
      summary: "normal_variation",
      metrics: {
        f0_mean_hz: 116.4,
        f0_std_hz: 24.8,
        rolling_f0_std_hz: 18.2,
        syllable_rate_hz: 4.1,
        energy_cv: 0.58,
        pause_regularity: 0.24,
      },
    },
    layer3_challenge_response: {
      executed: false,
    },
    saliency_preview: {
      bands: [
        "0–300 Hz (Sub-bass / F0)",
        "300–1000 Hz (Lower Formants)",
        "1000–2000 Hz (Mid Formants)",
        "2000–3400 Hz (Upper Telephony)",
        "3400–5500 Hz (Wideband Fricatives)",
        "5500–8000 Hz (High Harmonics)",
      ],
      matrix: [
        [0.18, 0.22, 0.19, 0.24, 0.28, 0.21, 0.17, 0.25, 0.30, 0.26, 0.19, 0.23],
        [0.42, 0.56, 0.72, 0.65, 0.78, 0.61, 0.52, 0.68, 0.75, 0.64, 0.58, 0.51],
        [0.39, 0.48, 0.64, 0.59, 0.71, 0.54, 0.46, 0.63, 0.69, 0.57, 0.49, 0.44],
        [0.45, 0.62, 0.81, 0.76, 0.88, 0.72, 0.58, 0.79, 0.84, 0.75, 0.64, 0.60],
        [0.64, 0.78, 0.91, 0.86, 0.95, 0.83, 0.71, 0.89, 0.92, 0.85, 0.77, 0.73],
        [0.52, 0.69, 0.84, 0.79, 0.89, 0.76, 0.62, 0.81, 0.86, 0.78, 0.66, 0.63],
      ],
    },
  };

  let currentReport = MOCK_FORENSIC_REPORT;

  function sanitizeText(val, fallback = "—", maxLen = 160) {
    let s = String(val ?? "").replace(/[\x00-\x1F\x7F]/g, "").replace(/<[^>]{0,120}>/g, "");
    s = s.trim().replace(/\s+/g, " ");
    if (!s) return fallback;
    return s.length > maxLen ? s.slice(0, maxLen) : s;
  }

  function sanitizeFilename(val, fallback = "session") {
    const raw = String(val ?? "").replace(/[\x00-\x1F\x7F]/g, "").replace(/[\\/]+/g, "/");
    const seg = raw.split("/").pop() || "";
    const cleaned = seg.replace(/[^A-Za-z0-9._ -]/g, "_").replace(/^\.+/, "").trim();
    return cleaned ? cleaned.slice(0, 96) : fallback;
  }

  function isSafePngDataUrl(url) {
    return typeof url === "string" && /^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(url);
  }

  function byId(id) {
    return document.getElementById(id);
  }

  function formatPct(val, digits = 1) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    return `${(n * 100).toFixed(digits)}%`;
  }

  function formatNum(val, digits = 4, signed = false) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    const prefix = signed && n >= 0 ? "+" : "";
    return `${prefix}${n.toFixed(digits)}`;
  }

  function formatTimestamp(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toISOString().replace("T", " ").replace(/\.\d+Z$/, " UTC");
  }

  function computeGenuineMax(spoofThr) {
    const thr = Number(spoofThr);
    if (!Number.isFinite(thr) || thr <= 0) return 0.387;
    return Number(Math.max(0.30, thr - 0.125).toFixed(3));
  }

  function resolveVerdictTier(verdictStr) {
    const v = String(verdictStr || "").toUpperCase();
    if (v === "GENUINE") return { tier: "genuine", label: "GENUINE" };
    if (v === "SUSPICIOUS") return { tier: "suspicious", label: "SUSPICIOUS" };
    return { tier: "spoof", label: v.replace(/_/g, " ") || "SYNTHETIC SPOOF" };
  }

  function drawTrajectoryFallback(windows, cal) {
    const canvas = byId("timeline-fallback-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const padL = 54;
    const padR = 20;
    const padT = 18;
    const padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const spoofThr = Number(cal.spoof_alert_threshold ?? 0.511558);
    const genuineMax = computeGenuineMax(spoofThr);

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);

    const ySpoof = padT + plotH * (1 - spoofThr);
    const yGen = padT + plotH * (1 - genuineMax);

    ctx.fillStyle = "#fef2f2";
    ctx.fillRect(padL, padT, plotW, Math.max(0, ySpoof - padT));
    ctx.fillStyle = "#fffbeb";
    ctx.fillRect(padL, ySpoof, plotW, Math.max(0, yGen - ySpoof));
    ctx.fillStyle = "#f0fdf4";
    ctx.fillRect(padL, yGen, plotW, Math.max(0, padT + plotH - yGen));

    // Gridlines and Y-axis ticks
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    [0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
      const y = padT + plotH * (1 - tick);
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#475569";
      ctx.fillText(`${Math.round(tick * 100)}%`, padL - 8, y);
    });

    // Operating threshold line
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, ySpoof);
    ctx.lineTo(padL + plotW, ySpoof);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#dc2626";
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(`Operating τ = ${spoofThr.toFixed(3)}`, padL + plotW - 4, Math.max(padT + 12, ySpoof - 4));

    if (!Array.isArray(windows) || windows.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("No active speech windows recorded.", padL + 14, padT + plotH / 2);
      return;
    }

    const startT = Number(windows[0].start_sec ?? 0);
    const endT = Math.max(startT + 1, Number(windows[windows.length - 1].end_sec ?? windows.length * 0.5));
    const spanT = Math.max(0.5, endT - startT);

    // X-axis ticks
    ctx.fillStyle = "#475569";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    [0, 0.25, 0.5, 0.75, 1.0].forEach((frac) => {
      const tVal = startT + frac * spanT;
      const x = padL + frac * plotW;
      ctx.fillText(`${tVal.toFixed(1)}s`, x, padT + plotH + 8);
    });

    // Trajectory line (EMA & L1 points)
    const pts = windows.map((win, idx) => {
      const tMid = win.end_sec != null ? Number(win.end_sec) : startT + (idx + 1) * (spanT / windows.length);
      const x = padL + ((tMid - startT) / spanT) * plotW;
      const yVal = Math.max(0, Math.min(1, Number(win.fused_risk ?? win.acoustic_p_spoof ?? 0)));
      const y = padT + plotH * (1 - yVal);
      return { x, y, val: yVal, l1: Number(win.acoustic_p_spoof ?? yVal) };
    });

    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.stroke();

    pts.forEach((pt) => {
      ctx.fillStyle = pt.val >= spoofThr ? "#dc2626" : pt.val >= genuineMax ? "#b45309" : "#15803d";
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);
  }

  function heatColor(v) {
    const t = Math.max(0, Math.min(1, v));
    if (t < 0.45) {
      const k = t / 0.45;
      const r = Math.round(241 + k * (253 - 241));
      const g = Math.round(245 + k * (230 - 245));
      const b = Math.round(249 + k * (138 - 249));
      return `rgb(${r},${g},${b})`;
    }
    if (t < 0.75) {
      const k = (t - 0.45) / 0.30;
      const r = Math.round(253 + k * (249 - 253));
      const g = Math.round(230 + k * (115 - 230));
      const b = Math.round(138 + k * (22 - 138));
      return `rgb(${r},${g},${b})`;
    }
    const k = (t - 0.75) / 0.25;
    const r = Math.round(249 + k * (220 - 249));
    const g = Math.round(115 + k * (38 - 115));
    const b = Math.round(22 + k * (38 - 22));
    return `rgb(${r},${g},${b})`;
  }

  function drawHeatmapFallback(report) {
    const canvas = byId("heatmap-fallback-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const labelPad = 232;
    const padT = 14;
    const padB = 30;
    const padR = 16;
    const gridW = w - labelPad - padR;
    const gridH = h - padT - padB;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);

    const preview = report.saliency_preview || {};
    const telephony = Boolean(report.session_metadata && report.session_metadata.telephony_filter_enabled);
    const bands = preview.bands || [
      "0–300 Hz (Sub-bass / F0)",
      "300–1000 Hz (Lower Formants)",
      "1000–2000 Hz (Mid Formants)",
      "2000–3400 Hz (Upper Telephony)",
      "3400–5500 Hz (Wideband Fricatives)",
      "5500–8000 Hz (High Harmonics)",
    ];

    let matrix = preview.matrix;
    if (!Array.isArray(matrix) || matrix.length === 0) {
      const wins = (report.layer1_acoustic && report.layer1_acoustic.windows) || [];
      const cols = Math.max(8, Math.min(24, wins.length || 12));
      matrix = bands.map((b, rIdx) => {
        const masked = telephony && (rIdx === 0 || rIdx >= 4);
        return Array.from({ length: cols }, (_, cIdx) => {
          if (masked) return 0.0;
          const win = wins[Math.min(wins.length - 1, Math.floor((cIdx / cols) * wins.length))] || {};
          const base = Number(win.acoustic_p_spoof ?? 0.35);
          const bandWeight = 0.55 + 0.09 * rIdx;
          return Math.max(0.05, Math.min(0.98, base * bandWeight));
        });
      });
    }

    const nRows = matrix.length;
    const nCols = (matrix[0] && matrix[0].length) || 1;
    const cellW = gridW / nCols;
    const cellH = gridH / nRows;

    for (let r = 0; r < nRows; r++) {
      const rowIdx = nRows - 1 - r;
      const row = matrix[rowIdx] || [];
      const y = padT + r * cellH;
      const label = bands[rowIdx] || `Band ${rowIdx}`;
      const masked = telephony && (rowIdx === 0 || rowIdx >= 4);

      ctx.fillStyle = masked ? "#94a3b8" : "#0f172a";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(masked ? `${label} [masked]` : label, 8, y + cellH / 2);

      for (let c = 0; c < nCols; c++) {
        ctx.fillStyle = masked ? "#f1f5f9" : heatColor(Number(row[c] ?? 0));
        ctx.fillRect(labelPad + c * cellW, y, Math.ceil(cellW), Math.ceil(cellH) - 1);
      }
    }

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(labelPad, padT, gridW, gridH);

    const durSec = Number((report.session_metadata && report.session_metadata.duration_sec) || 2.0);
    ctx.fillStyle = "#475569";
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("0.0s", labelPad, padT + gridH + 7);
    ctx.textAlign = "center";
    ctx.fillText(`${(durSec / 2).toFixed(1)}s`, labelPad + gridW / 2, padT + gridH + 7);
    ctx.textAlign = "right";
    ctx.fillText(`${durSec.toFixed(1)}s (analysis span)`, labelPad + gridW, padT + gridH + 7);
  }

  function renderReport(report) {
    currentReport = report || MOCK_FORENSIC_REPORT;
    const meta = currentReport.session_metadata || {};
    const cal = meta.calibration || {};
    const verdict = currentReport.verdict || {};
    const l1 = currentReport.layer1_acoustic || {};
    const l2 = currentReport.layer2_prosody || null;
    const l3 = currentReport.layer3_challenge_response || {};

    const temp = Number(cal.temperature ?? 0.9399);
    const thr = Number(cal.spoof_alert_threshold ?? 0.511558);
    const genuineMax = computeGenuineMax(thr);
    const telephony = Boolean(meta.telephony_filter_enabled);

    const safeSource = sanitizeFilename(meta.input_source, "—");
    const safeArtifact = sanitizeFilename(meta.model_artifact, "veritas_model_int8.onnx");
    const safeBackend = sanitizeText(meta.backend, "onnx_int8", 64);

    // Top Header Metadata
    byId("hdr-timestamp").textContent = formatTimestamp(meta.generated_at_iso);
    byId("hdr-source").textContent = safeSource;
    byId("hdr-audio-spec").textContent = `${formatNum(meta.duration_sec, 2)}s • ${meta.sample_rate || 16000} Hz (native ${meta.native_sample_rate || meta.sample_rate || 16000} Hz)`;
    byId("hdr-model").textContent = `${safeArtifact} (${safeBackend})`;

    // Executive Verdict Card
    const tierInfo = resolveVerdictTier(verdict.final_verdict);
    const verdictCard = byId("verdict-card");
    verdictCard.dataset.verdict = tierInfo.tier;
    byId("verdict-badge").textContent = tierInfo.label;
    byId("verdict-score").textContent = formatPct(verdict.overall_risk_score, 1);

    if (tierInfo.tier === "genuine") {
      byId("verdict-subnote").textContent = `Risk score remains below calibrated genuine cutoff (< ${genuineMax.toFixed(3)}) with no corroborated tandem trigger.`;
    } else if (tierInfo.tier === "suspicious") {
      byId("verdict-subnote").textContent = `Score falls inside borderline review zone (${genuineMax.toFixed(3)}–${thr.toFixed(3)}). Active challenge recommended.`;
    } else {
      byId("verdict-subnote").textContent = verdict.tandem_rejected
        ? `Tandem gate triggered on sustained high-confidence Layer 1 spoof windows (≥ τ = ${thr.toFixed(3)}).`
        : `Trimmed acoustic & spectral-phase spoof score exceeds operating threshold (τ = ${thr.toFixed(3)}).`;
    }

    byId("kpi-llr-label").textContent = `Trimmed Mean LLR (T=${temp.toFixed(2)})`;
    byId("kpi-llr").textContent = formatNum(verdict.trimmed_mean_llr, 2, true);
    byId("kpi-trimmed-p").textContent = formatPct(verdict.trimmed_p_spoof, 1);
    byId("kpi-windows").textContent = `${verdict.active_voiced_windows ?? 0} active / ${verdict.silence_windows_gated ?? 0} gated`;
    byId("kpi-tandem").textContent = verdict.tandem_rejected ? "YES (Triggered)" : "No";

    // Section 1: Metadata & Calibration
    byId("sec1-cal-chip").textContent = `T = ${temp.toFixed(4)} • RMS ≥ ${cal.silence_rms_threshold ?? 0.008}`;
    byId("meta-input-source").textContent = safeSource;
    byId("meta-acoustic-band").textContent = telephony ? "Telephony (300–3400 Hz Bandpass)" : "Wideband (0–8000 Hz)";
    byId("meta-duration-rate").textContent = `${formatNum(meta.duration_sec, 2)}s @ ${meta.sample_rate || 16000} Hz (native ${meta.native_sample_rate || 16000} Hz)`;
    byId("meta-window-hop").textContent = `2.0s window / ${meta.hop_sec ?? 0.5}s hop`;
    byId("meta-model-backend").textContent = `${safeArtifact} (${safeBackend})`;
    byId("meta-silence-gate").textContent = `RMS ≥ ${cal.silence_rms_threshold ?? 0.008} (-42 dBFS)`;
    byId("meta-threshold").textContent = `τ = ${thr.toFixed(3)} (< ${genuineMax.toFixed(3)} Genuine) • EMA=${cal.ema_smoothing_window ?? 3}`;
    byId("meta-verdict-engine").textContent = `L1 20% Trimmed LLR • Tandem ≥ ${cal.tandem_l1_reject_threshold ?? 0.88} / ${cal.tandem_consecutive_windows ?? 2}× ≥ ${cal.tandem_consecutive_threshold ?? 0.78}`;

    // Section 2: Visuals
    const wins = Array.isArray(l1.windows) ? l1.windows : [];
    const endSec = wins.length > 0 ? Number(wins[wins.length - 1].end_sec ?? meta.duration_sec ?? 0) : Number(meta.duration_sec ?? 0);
    byId("traj-caption-meta").textContent = `0.0s to ${endSec.toFixed(1)}s • Operating threshold τ = ${thr.toFixed(3)}`;

    const tlImg = byId("timeline-img");
    const tlCanvas = byId("timeline-fallback-canvas");
    if (isSafePngDataUrl(currentReport.timeline_png_b64)) {
      tlImg.src = currentReport.timeline_png_b64;
      tlImg.hidden = false;
      tlCanvas.hidden = true;
    } else {
      tlImg.hidden = true;
      tlCanvas.hidden = false;
      drawTrajectoryFallback(wins, cal);
    }

    const hmImg = byId("heatmap-img");
    const hmCanvas = byId("heatmap-fallback-canvas");
    if (isSafePngDataUrl(currentReport.heatmap_png_b64)) {
      hmImg.src = currentReport.heatmap_png_b64;
      hmImg.hidden = false;
      hmCanvas.hidden = true;
    } else {
      hmImg.hidden = true;
      hmCanvas.hidden = false;
      drawHeatmapFallback(currentReport);
    }

    // Section 3: Layer 1 Table
    byId("sec3-latency-chip").textContent = `Avg Latency: ${formatNum(l1.avg_inference_ms, 2)} ms`;
    const tbody = byId("l1-table-body");
    tbody.innerHTML = "";
    wins.forEach((w, idx) => {
      const tr = document.createElement("tr");
      const labelStr = String(w.label || (Number(w.acoustic_p_spoof ?? 0) >= thr ? "synthetic" : "genuine")).toLowerCase();
      const winNum = Number(w.window_index ?? idx) + 1;
      const cells = [
        { text: `#${winNum}`, cls: "num" },
        { text: `${formatNum(w.start_sec, 1)}–${formatNum(w.end_sec, 1)}`, cls: "num" },
        { text: formatNum(w.rms, 4), cls: "num" },
        { text: formatNum(w.llr, 2, true), cls: "num" },
        { text: formatPct(w.acoustic_p_spoof ?? w.acoustic_risk, 1), cls: "num" },
        { text: formatPct(w.ema_p_spoof, 1), cls: "num" },
        { text: formatPct(w.fused_risk, 1), cls: "num" },
        { badge: labelStr, cls: "center" },
        { text: formatNum(w.inference_ms, 1), cls: "num" },
      ];
      cells.forEach((c) => {
        const td = document.createElement("td");
        td.className = c.cls;
        if (c.badge) {
          const pill = document.createElement("span");
          pill.className = `label-pill ${c.badge === "synthetic" ? "synthetic" : "genuine"}`;
          pill.textContent = c.badge;
          td.appendChild(pill);
        } else {
          td.textContent = c.text;
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });

    // Section 4: Layer 2 Prosody
    const m = (l2 && l2.metrics) || {};
    const prosodyRisk = l2 ? Number(l2.prosody_risk ?? 0) : 0;
    const summaryText = (l2 && l2.summary) || "normal_variation";
    byId("l2-prosody-risk-chip").textContent = l2 ? `Prosody Risk: ${formatPct(prosodyRisk, 1)}` : "Prosody Risk: N/A";
    const obsBadge = byId("l2-obs-badge");
    obsBadge.textContent = summaryText;
    obsBadge.className = "obs-badge";
    if (prosodyRisk > 0.60) obsBadge.classList.add("anomalous");
    else if (prosodyRisk >= 0.35) obsBadge.classList.add("borderline");

    byId("l2-f0-mean-std").textContent = `${formatNum(m.f0_mean_hz, 1)} Hz (±${formatNum(m.f0_std_hz, 1)})`;
    byId("l2-rolling-f0").textContent = `${formatNum(m.rolling_f0_std_hz, 1)} Hz`;
    byId("l2-syllable-rate").textContent = `${formatNum(m.syllable_rate_hz, 2)} Hz`;
    byId("l2-energy-cv").textContent = formatNum(m.energy_cv, 3);
    byId("l2-pause-reg").textContent = formatNum(m.pause_regularity, 3);

    // Section 5: Layer 3 Challenge-Response
    const callout = byId("l3-callout-card");
    const details = byId("l3-executed-details");
    const l3Chip = byId("l3-status-chip");
    if (l3 && l3.executed) {
      const ok = Boolean(l3.verified);
      callout.dataset.state = ok ? "verified" : "failed";
      l3Chip.textContent = ok ? "Verified" : l3.tandem_rejected ? "Tandem Rejected" : "Verification Failed";
      byId("l3-callout-title").textContent = ok
        ? "Layer 3 Active Challenge-Response Verified"
        : l3.tandem_rejected
        ? "Layer 3 Challenge Rejected by Acoustic Tandem Gate"
        : "Layer 3 Active Challenge-Response Failed";
      byId("l3-callout-desc").textContent = ok
        ? "Spoken passphrase matched the active single-use challenge within TTL and passed tandem anti-spoof verification."
        : "Challenge response failed spoken-prompt matching or triggered Layer 1 synthetic artifact rejection.";
      details.hidden = false;
      byId("l3-detail-id").textContent = sanitizeText(l3.challenge_id, "—", 64);
      byId("l3-detail-phrase").textContent = l3.phrase ? `"${sanitizeText(l3.phrase, "—", 200)}"` : "—";
      byId("l3-detail-result").textContent = `${ok ? "PASSED" : "FAILED"} (${formatPct(l3.confidence, 1)})`;
      byId("l3-detail-notes").textContent = sanitizeText(l3.notes, "—", 200);
    } else {
      callout.dataset.state = "passive";
      l3Chip.textContent = "Passive Analysis";
      byId("l3-callout-title").textContent = "Layer 3 Active Challenge-Response Not Executed";
      byId("l3-callout-desc").textContent =
        "Passive forensic audit was performed on the provided audio stream without issuing a live spoken passphrase prompt. To verify live human presence against replay or interactive cloning attacks, issue and record a Layer 3 challenge from the dashboard.";
      details.hidden = true;
    }

    byId("footer-doc-id").textContent = `Audit Report • ${safeSource} • T=${temp.toFixed(2)}, τ=${thr.toFixed(3)}`;
  }

  function loadInitialReport() {
    try {
      const raw = sessionStorage.getItem(SESSION_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && parsed.verdict) {
          const srcName = sanitizeFilename(parsed.session_metadata && parsed.session_metadata.input_source, "Live Audit");
          byId("toolbar-source-badge").textContent = `Loaded Session: ${srcName}`;
          renderReport(parsed);
          return;
        }
      }
    } catch (e) {
      // Fallback cleanly to demo payload
    }
    byId("toolbar-source-badge").textContent = "Preview: 03_urgent_transfer_us_male.mp3";
    renderReport(MOCK_FORENSIC_REPORT);
  }

  window.renderVeritasReport = function (payload) {
    const srcName = sanitizeFilename(payload && payload.session_metadata && payload.session_metadata.input_source, "Custom");
    byId("toolbar-source-badge").textContent = `Loaded Payload: ${srcName}`;
    renderReport(payload);
  };

  window.addEventListener("message", (ev) => {
    if (ev.origin !== window.location.origin) return;
    if (ev.data && ev.data.type === "veritas-report" && ev.data.payload) {
      window.renderVeritasReport(ev.data.payload);
    }
  });

  document.addEventListener("DOMContentLoaded", () => {
    loadInitialReport();

    byId("btn-print-report").addEventListener("click", () => window.print());

    byId("btn-load-demo").addEventListener("click", () => {
      byId("toolbar-source-badge").textContent = "Preview: 03_urgent_transfer_us_male.mp3";
      renderReport(MOCK_FORENSIC_REPORT);
    });

    byId("btn-load-json").addEventListener("click", () => byId("json-upload-input").click());
    byId("json-upload-input").addEventListener("change", async (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        byId("toolbar-source-badge").textContent = `Loaded JSON: ${sanitizeFilename(file.name, "report.json")}`;
        renderReport(parsed);
      } catch (err) {
        alert(`Invalid VERITAS report JSON: ${err.message || err}`);
      } finally {
        ev.target.value = "";
      }
    });

    byId("btn-download-pdf").addEventListener("click", async () => {
      try {
        const res = await fetch("/api/export-report-pdf", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(currentReport),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "veritas_forensic_report.pdf";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch (err) {
        alert(`PDF export failed: ${err.message || err}`);
      }
    });
  });
})();
