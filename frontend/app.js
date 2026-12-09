/* VERITAS Dashboard Client — Section 5 Calibrated LLR, Silence Gate, Trimmed Mean & EMA */

const SAMPLE_RATE = 16000;
const HOP_SECONDS = 0.5;
const HOP_SAMPLES = Math.round(SAMPLE_RATE * HOP_SECONDS);
const MIC_SEND_INTERVAL_MS = 500;
const SILENCE_RMS_THRESHOLD = 0.008; // -42 dBFS active speech gate
const DEFAULT_TEMPERATURE = 0.9399;
const MAX_CAPTURE_SECONDS = 60;
const MAX_CAPTURE_SAMPLES = SAMPLE_RATE * MAX_CAPTURE_SECONDS;
const MAX_UPLOAD_SECONDS = 60;
const DEFAULT_THRESHOLD = 0.511558;
const DEFAULT_SMOOTHING = 3; // 3-window EMA in LLR space
const TRIM_FRACTION = 0.20; // 20% Trimmed Mean LLR matching evaluation/backend
const WEIGHT_L1 = 0.65;
const WEIGHT_L2 = 0.15;
const WEIGHT_L3 = 0.20;
const TANDEM_L1_REJECT = 0.88;
const TANDEM_CONSECUTIVE_MIN = 0.78;
const TANDEM_CONSECUTIVE_WINDOWS = 2;
const CALIBRATED_GENUINE_MARGIN = 0.125;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

function sanitizeDisplayText(value, fallback = "", maxLen = 120) {
  let text = String(value ?? "");
  text = text.replace(/[\x00-\x1F\x7F]/g, "").replace(/<[^>]{0,120}>/g, "");
  text = text.trim().replace(/\s+/g, " ");
  if (!text) return fallback;
  return text.length > maxLen ? text.slice(0, maxLen) : text;
}

function sanitizeDownloadFilename(value, fallback = "audio_upload.wav", maxLen = 96) {
  let name = String(value ?? "").replace(/[\x00-\x1F\x7F]/g, "").replace(/[\\/]+/g, "/");
  const seg = name.split("/").pop() || "";
  let cleaned = seg.replace(/[^A-Za-z0-9._ -]/g, "_").replace(/^\.+/, "").trim();
  if (!cleaned) return fallback;
  if (cleaned.length > maxLen) cleaned = cleaned.slice(0, maxLen);
  return cleaned;
}

const state = {
  ws: null,
  wsConnected: false,
  wsConnectPromise: null,
  wsKeepaliveTimer: null,
  healthReady: false,
  healthFailCount: 0,
  healthRetryTimer: null,
  micActive: false,
  audioCtx: null,
  mediaStream: null,
  processor: null,
  zeroGain: null,
  pcmBuffer: [],
  pcmSendTimer: null,
  recordedChunks: [],
  recordedSamplesCount: 0,
  captureCapReached: false,
  lastRecordedSamples: null,
  recordedDurationSec: 0,
  recordedUrl: null,
  l3RecordedUrl: null,
  activeDemoFilename: null,
  activeInputSource: "Idle",
  activeOrigSampleRate: SAMPLE_RATE,
  modelBackend: "onnx_int8",
  modelArtifact: "veritas_model_int8.onnx",
  chunksSent: 0,
  silenceWindows: 0,
  rawWindows: [],
  allSegments: [],
  scoredSegments: [],
  timeline: [],
  timelineRenderPoints: [],
  latestAggregation: null,
  hoveredPointIdx: -1,
  playheadAnimId: null,
  windowsAnalyzed: 0,
  wavesurfer: null,
  hasAudioLoaded: false,
  spoofThreshold: DEFAULT_THRESHOLD,
  defaultThreshold: DEFAULT_THRESHOLD,
  thresholdUserAdjusted: false,
  calibratedTemperature: DEFAULT_TEMPERATURE,
  tandemSingleThreshold: TANDEM_L1_REJECT,
  tandemConsecThreshold: TANDEM_CONSECUTIVE_MIN,
  tandemConsecWindows: TANDEM_CONSECUTIVE_WINDOWS,
  smoothingWindow: DEFAULT_SMOOTHING,
  activeChallengeId: null,
  activeChallengePhrase: null,
  challengeExpiresAt: null,
  challengeTimer: null,
  lastChallengeResult: null,
  lastHeatmapPayload: null,
  currentAnalysisId: null,
  currentAnalysisSummary: null,
  latestPatternMatch: null,
  selectedActualLabel: null,
  feedbackSubmitted: false,
  analysisInFlight: false,
  toastTimer: null,
};

const els = {
  healthDot: document.getElementById("health-dot"),
  healthText: document.getElementById("health-text"),
  headerLevelFill: document.getElementById("header-level-fill"),
  themeToggleBtn: document.getElementById("theme-toggle-btn"),
  themeIconSun: document.getElementById("theme-icon-sun"),
  themeIconMoon: document.getElementById("theme-icon-moon"),
  btnThresholdsToggle: document.getElementById("btn-thresholds-toggle"),
  calibrationDrawer: document.getElementById("calibration-drawer"),
  btnMic: document.getElementById("btn-mic"),
  btnReset: document.getElementById("btn-reset"),
  toggleTelephony: document.getElementById("toggle-telephony"),
  verdictBanner: document.getElementById("verdict-banner"),
  overallBadge: document.getElementById("overall-badge"),
  overallScore: document.getElementById("overall-score"),
  explainSummary: document.getElementById("explain-summary"),
  metaChannel: document.getElementById("meta-channel"),
  metaWindows: document.getElementById("meta-windows"),
  metaTopBands: document.getElementById("meta-top-bands"),
  btnExportReport: document.getElementById("btn-export-report"),
  btnOpenReport: document.getElementById("btn-open-report"),
  btnCopySummary: document.getElementById("btn-copy-summary"),
  copyToast: document.getElementById("copy-toast"),
  patternMatchNote: document.getElementById("pattern-match-note"),
  patternMatchBadge: document.getElementById("pattern-match-badge"),
  patternMatchText: document.getElementById("pattern-match-text"),
  feedbackCard: document.getElementById("feedback-card"),
  patternStatsPill: document.getElementById("pattern-stats-pill"),
  btnFeedbackAccurate: document.getElementById("btn-feedback-accurate"),
  btnFeedbackMissed: document.getElementById("btn-feedback-missed"),
  feedbackStatus: document.getElementById("feedback-status"),
  feedbackDetailPanel: document.getElementById("feedback-detail-panel"),
  btnActualReal: document.getElementById("btn-actual-real"),
  btnActualSpoof: document.getElementById("btn-actual-spoof"),
  feedbackTag: document.getElementById("feedback-tag"),
  feedbackNotes: document.getElementById("feedback-notes"),
  feedbackReviewerToken: document.getElementById("feedback-reviewer-token"),
  feedbackConsent: document.getElementById("feedback-consent"),
  btnFeedbackCancel: document.getElementById("btn-feedback-cancel"),
  btnFeedbackSubmit: document.getElementById("btn-feedback-submit"),
  calibrationTitle: document.getElementById("calibration-title"),
  calibrationPill: document.getElementById("calibration-pill"),
  calPillThr: document.getElementById("cal-pill-thr"),
  calPillEma: document.getElementById("cal-pill-ema"),
  calPillTrim: document.getElementById("cal-pill-trim"),
  sliderThreshold: document.getElementById("slider-threshold"),
  valThreshold: document.getElementById("val-threshold"),
  thresholdHint: document.getElementById("threshold-hint"),
  timelineLegend: document.getElementById("timeline-legend"),
  timelineTooltip: document.getElementById("timeline-tooltip"),
  l1LlrLabel: document.getElementById("l1-llr-label"),
  sliderSmoothing: document.getElementById("slider-smoothing"),
  valSmoothing: document.getElementById("val-smoothing"),
  btnResetCalibration: document.getElementById("btn-reset-calibration"),
  uploadDropzone: document.getElementById("upload-dropzone"),
  fileUploadInput: document.getElementById("file-upload-input"),
  btnUploadFile: document.getElementById("btn-upload-file"),
  uploadErrorBanner: document.getElementById("upload-error-banner"),
  waveformSource: document.getElementById("waveform-source"),
  telemetryDuration: document.getElementById("telemetry-duration"),
  telemetryChunks: document.getElementById("telemetry-chunks"),
  telemetryWindow: document.getElementById("telemetry-window"),
  levelStatusBadge: document.getElementById("level-status-badge"),
  levelMeterFill: document.getElementById("level-meter-fill"),
  wavesurferBox: document.getElementById("wavesurfer-box"),
  waveformCanvas: document.getElementById("waveform-canvas"),
  recordedAudioPlayer: document.getElementById("recorded-audio-player"),
  btnPlayPause: document.getElementById("btn-play-pause"),
  btnReanalyze: document.getElementById("btn-reanalyze"),
  btnDownloadWav: document.getElementById("btn-download-wav"),
  timelineCanvas: document.getElementById("timeline-canvas"),
  heatmapCanvas: document.getElementById("heatmap-canvas"),
  domLfcc: document.getElementById("dom-lfcc"),
  domCqcc: document.getElementById("dom-cqcc"),
  domMgd: document.getElementById("dom-mgd"),
  explainMethod: document.getElementById("explain-method"),
  l1Badge: document.getElementById("l1-badge"),
  l1Risk: document.getElementById("l1-risk"),
  l1Llr: document.getElementById("l1-llr"),
  l1Latency: document.getElementById("l1-latency"),
  l1Breakdown: document.getElementById("l1-breakdown"),
  l1Backend: document.getElementById("l1-backend"),
  l2Badge: document.getElementById("l2-badge"),
  l2Risk: document.getElementById("l2-risk"),
  l2F0: document.getElementById("l2-f0"),
  l2Rhythm: document.getElementById("l2-rhythm"),
  l2Notes: document.getElementById("l2-notes"),
  l3Badge: document.getElementById("l3-badge"),
  challengePhrase: document.getElementById("challenge-phrase"),
  challengeMeta: document.getElementById("challenge-meta"),
  btnIssueChallenge: document.getElementById("btn-issue-challenge"),
  btnVerifyMic: document.getElementById("btn-verify-mic"),
  l3AudioPlayer: document.getElementById("l3-audio-player"),
  l3Result: document.getElementById("l3-result"),
  l3Notes: document.getElementById("l3-notes"),
};

function isDarkTheme() {
  return document.documentElement.getAttribute("data-theme") !== "light";
}

function getThemePalette() {
  if (isDarkTheme()) {
    return {
      canvasBg: "#0d0f12",
      gridLine: "rgba(255, 255, 255, 0.09)",
      centerLine: "rgba(148, 163, 184, 0.25)",
      axisBorder: "rgba(255, 255, 255, 0.14)",
      text: "#f4f4f5",
      textMuted: "#a1a1aa",
      waveformStroke: "#e2e8f0",
      activeBracket: "#e2c275",
      playbackCursor: "#f8fafc",
      timelineLine: "#e2e8f0",
      timelineArea: "rgba(226, 232, 240, 0.10)",
      alertLine: "#dc2626",
      alertBadgeBg: "rgba(220, 38, 38, 0.22)",
      alertBadgeBorder: "rgba(248, 113, 113, 0.55)",
      alertBadgeText: "#fca5a5",
      maskedRow: "#161920",
      maskedText: "#71717a",
      wsWave: "rgba(226, 194, 117, 0.36)",
      wsProgress: "#e2c275",
      zoneSpoof: "rgba(220, 38, 38, 0.11)",
      zoneSusp: "rgba(245, 158, 11, 0.10)",
      zoneGen: "rgba(22, 163, 74, 0.08)",
      dotHigh: "#dc2626",
      dotSusp: "#d97706",
      dotGen: "#16a34a",
      dotRing: "#ffffff",
    };
  }
  return {
    canvasBg: "#ffffff",
    gridLine: "#e2e8f0",
    centerLine: "#cbd5e1",
    axisBorder: "#cbd5e1",
    text: "#0f172a",
    textMuted: "#475569",
    waveformStroke: "#1e293b",
    activeBracket: "#1e293b",
    playbackCursor: "#0f172a",
    timelineLine: "#1e293b",
    timelineArea: "rgba(30, 41, 59, 0.08)",
    alertLine: "#dc2626",
    alertBadgeBg: "#fef2f2",
    alertBadgeBorder: "#fecaca",
    alertBadgeText: "#dc2626",
    maskedRow: "#eceae4",
    maskedText: "#71717a",
    wsWave: "#d6c596",
    wsProgress: "#9a7420",
    zoneSpoof: "rgba(220, 38, 38, 0.07)",
    zoneSusp: "rgba(245, 158, 11, 0.06)",
    zoneGen: "rgba(22, 163, 74, 0.05)",
    dotHigh: "#dc2626",
    dotSusp: "#d97706",
    dotGen: "#16a34a",
    dotRing: "#ffffff",
  };
}

function applyTheme(theme, persist = false) {
  const dark = theme !== "light";
  document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
  if (persist) {
    try {
      localStorage.setItem("veritas-theme", dark ? "dark" : "light");
    } catch (e) {}
  }
  if (els.themeToggleBtn) {
    els.themeToggleBtn.setAttribute("aria-pressed", String(dark));
  }
  if (els.themeIconSun) els.themeIconSun.classList.toggle("is-hidden", !dark);
  if (els.themeIconMoon) els.themeIconMoon.classList.toggle("is-hidden", dark);

  const pal = getThemePalette();
  if (state.wavesurfer && typeof state.wavesurfer.setOptions === "function") {
    try {
      state.wavesurfer.setOptions({ waveColor: pal.wsWave, progressColor: pal.wsProgress });
    } catch (e) {}
  }
  drawTimeline();
  if (state.lastHeatmapPayload) {
    const h = state.lastHeatmapPayload;
    drawHeatmap(h.heatmap, h.bandLabels, h.telephony);
  } else {
    drawEmptyHeatmap();
  }
  if (state.lastRecordedSamples) {
    drawFullClipWaveform(state.lastRecordedSamples);
  } else if (state.activeDemoFilename) {
    drawRiskOverlayOnly();
  } else {
    drawWaveform(new Float32Array(256));
  }
}

function sigmoidNegLlr(llr) {
  const clamped = Math.max(-50, Math.min(50, Number(llr) || 0));
  return 1.0 / (1.0 + Math.exp(clamped));
}

function formatDuration(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(safe / 60);
  const secs = safe - mins * 60;
  return `${String(mins).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
}

function formatBandPhrase(rawBand) {
  const s = String(rawBand || "");
  if (s.startsWith("0–300") || s.startsWith("0-300")) return "low-frequency pitch";
  if (s.startsWith("300–1000") || s.startsWith("300-1000")) return "lower-formant";
  if (s.startsWith("1000–2000") || s.startsWith("1000-2000")) return "mid-formant";
  if (s.startsWith("2000–3400") || s.startsWith("2000-3400")) return "upper-telephony";
  if (s.startsWith("3400–5500") || s.startsWith("3400-5500")) return "wideband fricative";
  if (s.startsWith("5500–8000") || s.startsWith("5500-8000")) return "high-harmonic";
  return s.toLowerCase();
}

function formatBandShort(rawBand) {
  const s = String(rawBand || "");
  if (s.startsWith("0–300") || s.startsWith("0-300")) return "0–300 Hz";
  if (s.startsWith("300–1000") || s.startsWith("300-1000")) return "0.3–1 kHz";
  if (s.startsWith("1000–2000") || s.startsWith("1000-2000")) return "1–2 kHz";
  if (s.startsWith("2000–3400") || s.startsWith("2000-3400")) return "2–3.4 kHz";
  if (s.startsWith("3400–5500") || s.startsWith("3400-5500")) return "3.4–5.5 kHz";
  if (s.startsWith("5500–8000") || s.startsWith("5500-8000")) return "5.5–8 kHz";
  return s;
}

function formatDominantCue(exp) {
  const dom = (exp && exp.domain_importance) || {};
  const pairs = [
    ["LFCC", Number(dom.lfcc || 0)],
    ["CQCC", Number(dom.cqcc || 0)],
    ["Phase", Number(dom.phase_mgd || 0)],
  ].sort((a, b) => b[1] - a[1]);
  return pairs[0] && pairs[0][1] > 0 ? pairs[0][0] : "LFCC";
}

function formatAttributionPill(exp) {
  const bands = Array.isArray(exp && exp.top_bands) ? exp.top_bands : [];
  const cue = formatDominantCue(exp);
  if (bands.length === 0) return cue;
  return `${formatBandShort(bands[0])} · ${cue}`;
}

function formatPlainTakeaway(exp, cls) {
  const bands = Array.isArray(exp && exp.top_bands) ? exp.top_bands.slice(0, 2).map(formatBandPhrase) : [];
  const regionText =
    bands.length >= 2
      ? `${bands[0]} and ${bands[1]} cues`
      : bands.length === 1
      ? `${bands[0]} cues`
      : "Spectral and phase cues";
  const capitalized = regionText.charAt(0).toUpperCase() + regionText.slice(1);
  if (cls && cls.uiStatus === "high_risk") {
    return `${capitalized} triggered a high-confidence synthetic voice alert.`;
  }
  if (cls && cls.uiStatus === "elevated_risk") {
    return `${capitalized} showed moderate irregularity in the borderline review range.`;
  }
  return `${capitalized} remained consistent with natural human speech.`;
}

function formatProsodySummary(rawSummary) {
  const s = String(rawSummary || "").trim();
  if (!s || s === "—") return "—";
  const labelMap = {
    normal_variation: "Natural variation",
    flat_pitch_contour: "Flat pitch contour",
    uniform_cadence: "Uniform cadence",
    robotic_pause_spacing: "Uniform pause spacing",
    low_energy_modulation: "Low energy variation",
    short_sample_baseline: "Collecting windows",
  };
  return s
    .split(",")
    .map((part) => labelMap[part.trim()] || part.trim().replace(/_/g, " "))
    .join(", ");
}

function makeTimestampTag() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(
    d.getMinutes()
  )}${pad(d.getSeconds())}`;
}

function getWsUrl() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/stream`;
}

function renderPatternMatchBanner(patternMatch) {
  if (!els.patternMatchNote || !els.patternMatchBadge || !els.patternMatchText) return;
  if (!patternMatch || !patternMatch.matched) {
    els.patternMatchNote.hidden = true;
    els.patternMatchText.textContent = "";
    return;
  }
  const simPct = `${(Number(patternMatch.similarity || 0) * 100).toFixed(1)}%`;
  const deltaVal = Number(patternMatch.confidence_adjustment || 0) * 100;
  const deltaStr = `${deltaVal >= 0 ? "+" : ""}${deltaVal.toFixed(1)}%`;
  els.patternMatchBadge.textContent = `Pattern Match · ${simPct} (${deltaStr})`;
  els.patternMatchText.textContent = sanitizeDisplayText(
    patternMatch.pattern_note || "Matched stored acoustic failure pattern.",
    "Matched stored acoustic failure pattern.",
    200
  );
  els.patternMatchNote.hidden = false;
}

function resetFeedbackUI() {
  state.selectedActualLabel = null;
  state.feedbackSubmitted = false;
  if (els.feedbackDetailPanel) els.feedbackDetailPanel.hidden = true;
  if (els.btnActualReal) els.btnActualReal.classList.remove("is-selected");
  if (els.btnActualSpoof) els.btnActualSpoof.classList.remove("is-selected");
  if (els.feedbackNotes) els.feedbackNotes.value = "";
  if (els.feedbackConsent) els.feedbackConsent.checked = false;
  if (els.btnFeedbackSubmit) els.btnFeedbackSubmit.disabled = true;
  if (els.btnFeedbackAccurate) els.btnFeedbackAccurate.disabled = false;
  if (els.btnFeedbackMissed) els.btnFeedbackMissed.disabled = false;
  if (els.feedbackStatus) {
    els.feedbackStatus.hidden = true;
    els.feedbackStatus.className = "feedback-status";
    els.feedbackStatus.textContent = "";
  }
  if (els.feedbackCard) {
    els.feedbackCard.hidden = !state.currentAnalysisId;
  }
}

async function fetchPatternStats() {
  if (!els.patternStatsPill) return;
  try {
    const res = await fetch("/api/patterns/stats", { cache: "no-store" });
    if (!res.ok) return;
    const stats = await res.json();
    const active = Number(stats.active_patterns || 0);
    const pending = Number(stats.pending_patterns || 0);
    els.patternStatsPill.textContent =
      pending > 0 ? `Memory: ${active} active · ${pending} pending` : `Memory: ${active} active`;
  } catch (e) {}
}

function updateFeedbackSubmitState() {
  if (!els.btnFeedbackSubmit) return;
  const hasLabel = state.selectedActualLabel === "real" || state.selectedActualLabel === "spoof";
  const hasConsent = Boolean(els.feedbackConsent && els.feedbackConsent.checked);
  els.btnFeedbackSubmit.disabled = !(hasLabel && hasConsent && state.currentAnalysisId);
}

async function submitVerdictFeedback({ accurate }) {
  if (!state.currentAnalysisId) return;
  if (els.btnFeedbackAccurate) els.btnFeedbackAccurate.disabled = true;
  if (els.btnFeedbackMissed) els.btnFeedbackMissed.disabled = true;
  if (els.btnFeedbackSubmit) els.btnFeedbackSubmit.disabled = true;

  const tokenVal = els.feedbackReviewerToken ? els.feedbackReviewerToken.value.trim() : "";
  const body = {
    analysis_id: state.currentAnalysisId,
    accurate: Boolean(accurate),
    actual_label: accurate ? null : state.selectedActualLabel,
    tag: accurate ? null : (els.feedbackTag ? els.feedbackTag.value : "hard_case"),
    notes: accurate ? null : (els.feedbackNotes ? els.feedbackNotes.value.trim() : ""),
    consent: accurate ? false : Boolean(els.feedbackConsent && els.feedbackConsent.checked),
    reviewer_token: tokenVal || null,
    acoustic_summary: state.currentAnalysisSummary || null,
  };

  try {
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Feedback failed (${res.status})`);
    }
    state.feedbackSubmitted = true;
    if (els.feedbackDetailPanel) els.feedbackDetailPanel.hidden = true;
    if (els.feedbackStatus) {
      els.feedbackStatus.hidden = false;
      if (data.status === "confirmed_accurate") {
        els.feedbackStatus.className = "feedback-status";
        els.feedbackStatus.textContent = "Thanks — verdict confirmed.";
      } else if (data.status === "active") {
        els.feedbackStatus.className = "feedback-status";
        const traits = Array.isArray(data.dominant_traits) && data.dominant_traits.length
          ? ` (${data.dominant_traits.join(", ")})`
          : "";
        els.feedbackStatus.textContent = `Saved as active pattern${traits}.`;
      } else {
        els.feedbackStatus.className = "feedback-status pending";
        els.feedbackStatus.textContent = "Saved as pending review (anti-poisoning queue).";
      }
    }
    if (data.stats && els.patternStatsPill) {
      const active = Number(data.stats.active_patterns || 0);
      const pending = Number(data.stats.pending_patterns || 0);
      els.patternStatsPill.textContent =
        pending > 0 ? `Memory: ${active} active · ${pending} pending` : `Memory: ${active} active`;
    } else {
      fetchPatternStats();
    }
  } catch (err) {
    if (els.btnFeedbackAccurate) els.btnFeedbackAccurate.disabled = false;
    if (els.btnFeedbackMissed) els.btnFeedbackMissed.disabled = false;
    updateFeedbackSubmitState();
    if (els.feedbackStatus) {
      els.feedbackStatus.hidden = false;
      els.feedbackStatus.className = "feedback-status error";
      els.feedbackStatus.textContent = sanitizeDisplayText(err.message || "Could not submit feedback.", "Could not submit feedback.", 120);
    }
  }
}

function setUploadError(message) {
  if (!els.uploadErrorBanner) return;
  const clean = sanitizeDisplayText(message, "Upload rejected.", 220);
  els.uploadErrorBanner.textContent = clean;
  els.uploadErrorBanner.hidden = false;
}

function clearUploadError() {
  if (!els.uploadErrorBanner) return;
  els.uploadErrorBanner.hidden = true;
  els.uploadErrorBanner.textContent = "";
}

function setAnalysisProgress(label, pct = null, status = "ok") {
  setConnectionStatus(status, label);
  if (els.headerLevelFill && pct !== null && Number.isFinite(pct)) {
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    els.headerLevelFill.style.width = `${clamped}%`;
    els.headerLevelFill.style.backgroundColor =
      status === "error" ? "var(--high-risk)" : "var(--trusted)";
  }
}

function setConnectionStatus(status, label) {
  if (!els.healthDot || !els.healthText) return;
  if (status === "ok") {
    els.healthDot.className = "dot ok";
    els.healthText.textContent = label || (state.modelBackend === "onnx_int8" ? "Ready · INT8 ONNX" : "Ready · ONNX");
  } else if (status === "connecting") {
    els.healthDot.className = "dot";
    els.healthText.textContent = label || "Connecting...";
  } else {
    els.healthDot.className = "dot error";
    els.healthText.textContent = label || "Server offline";
    if (els.headerLevelFill) {
      els.headerLevelFill.style.width = "0%";
    }
  }
}

function scheduleHealthRetry() {
  if (state.healthRetryTimer) return;
  const delays = [2000, 4000, 8000, 15000];
  const delayMs = delays[Math.min(Math.max(0, state.healthFailCount - 1), delays.length - 1)];
  state.healthRetryTimer = setTimeout(() => {
    state.healthRetryTimer = null;
    fetchHealth({ background: true });
  }, delayMs);
}

async function fetchHealth({ background = false } = {}) {
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  const timeoutId = controller ? setTimeout(() => controller.abort(), 15000) : null;
  try {
    const res = await fetch("/api/status", {
      cache: "no-store",
      signal: controller ? controller.signal : undefined,
    });
    if (!res.ok) {
      throw new Error(`Status check returned HTTP ${res.status}`);
    }
    const data = await res.json();
    if (!data || data.status !== "ok") {
      throw new Error("Unexpected /api/status payload");
    }
    state.modelBackend = data.backend || "onnx_int8";
    state.modelArtifact =
      data.model_artifact ||
      (data.backend === "onnx_int8"
        ? "veritas_model_int8.onnx"
        : data.backend === "onnx_fp32"
        ? "veritas_model.onnx"
        : "heuristic_baseline");
    if (typeof data.temperature === "number" && Number.isFinite(data.temperature) && data.temperature > 0) {
      state.calibratedTemperature = data.temperature;
    }
    if (
      typeof data.calibrated_threshold === "number" &&
      Number.isFinite(data.calibrated_threshold) &&
      data.calibrated_threshold > 0 &&
      data.calibrated_threshold < 1
    ) {
      state.defaultThreshold = data.calibrated_threshold;
      if (!state.thresholdUserAdjusted) {
        state.spoofThreshold = data.calibrated_threshold;
        els.sliderThreshold.value = String(Number(data.calibrated_threshold.toFixed(3)));
      }
    }
    if (typeof data.tandem_l1_reject_threshold === "number" && Number.isFinite(data.tandem_l1_reject_threshold)) {
      state.tandemSingleThreshold = data.tandem_l1_reject_threshold;
    }
    if (typeof data.tandem_consecutive_threshold === "number" && Number.isFinite(data.tandem_consecutive_threshold)) {
      state.tandemConsecThreshold = data.tandem_consecutive_threshold;
    }
    if (typeof data.tandem_consecutive_windows === "number" && Number.isFinite(data.tandem_consecutive_windows)) {
      state.tandemConsecWindows = data.tandem_consecutive_windows;
    }
    recomputeCalibrationViews();
    state.healthReady = true;
    state.healthFailCount = 0;
    if (state.healthRetryTimer) {
      clearTimeout(state.healthRetryTimer);
      state.healthRetryTimer = null;
    }
    setConnectionStatus("ok", state.modelBackend === "onnx_int8" ? "Ready · INT8 ONNX" : "Ready · ONNX");
    fetchPatternStats();
    if (!background) {
      ensureWebSocket().catch(() => {});
    }
  } catch (err) {
    state.healthReady = false;
    state.healthFailCount += 1;
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      setConnectionStatus("ok");
    } else if (state.healthFailCount <= 2 && !background) {
      setConnectionStatus("connecting", "Connecting...");
    } else {
      setConnectionStatus("error", "Server offline");
    }
    scheduleHealthRetry();
  } finally {
    if (timeoutId) clearTimeout(timeoutId);
  }
}

function startWsKeepalive() {
  if (state.wsKeepaliveTimer) clearInterval(state.wsKeepaliveTimer);
  state.wsKeepaliveTimer = setInterval(() => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      try {
        state.ws.send(JSON.stringify({ type: "ping" }));
      } catch (e) {}
    }
  }, 25000);
}

function ensureWebSocket() {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    return Promise.resolve(state.ws);
  }
  if (state.wsConnectPromise) {
    return state.wsConnectPromise;
  }
  state.wsConnectPromise = new Promise((resolve, reject) => {
    let settled = false;
    const ws = new WebSocket(getWsUrl());
    const connectTimer = setTimeout(() => {
      if (settled) return;
      settled = true;
      state.wsConnectPromise = null;
      try { ws.close(); } catch (e) {}
      reject(new Error("WebSocket handshake timed out"));
    }, 15000);

    ws.onopen = () => {
      clearTimeout(connectTimer);
      state.ws = ws;
      state.wsConnected = true;
      state.wsConnectPromise = null;
      startWsKeepalive();
      setConnectionStatus("ok");
      if (!state.healthReady) {
        fetchHealth({ background: true });
      }
      if (!settled) {
        settled = true;
        resolve(ws);
      }
    };
    ws.onerror = (err) => {
      clearTimeout(connectTimer);
      state.wsConnectPromise = null;
      if (!settled) {
        settled = true;
        reject(err);
      }
    };
    ws.onclose = () => {
      clearTimeout(connectTimer);
      if (state.ws === ws) {
        state.ws = null;
      }
      state.wsConnected = false;
      state.wsConnectPromise = null;
      if (state.wsKeepaliveTimer) {
        clearInterval(state.wsKeepaliveTimer);
        state.wsKeepaliveTimer = null;
      }
      if (!settled) {
        settled = true;
        reject(new Error("WebSocket closed before opening"));
      }
      fetchHealth({ background: true });
    };
    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleServerMessage(msg);
      } catch (e) {
        console.error("Failed to parse WS message", e);
      }
    };
  });
  return state.wsConnectPromise;
}

function handleServerMessage(msg) {
  if (msg.type === "pong" || msg.type === "session_reset") {
    return;
  }
  if (msg.type === "error") {
    console.warn("VERITAS WebSocket notice:", msg.detail || "unknown error");
    return;
  }
  if (msg.type === "buffering") {
    els.telemetryWindow.textContent = `Buffering (${msg.buffered_seconds}s)`;
    return;
  }
  if (msg.type === "demo_replay_complete") {
    if (state.healthReady) {
      setAnalysisProgress(
        `Ready · Complete (${state.windowsAnalyzed} ${state.windowsAnalyzed === 1 ? "win" : "wins"})`,
        100,
        "ok"
      );
    }
    return;
  }
  if (msg.type === "analysis_result") {
    updateDashboard(msg);
  }
}

function getTierCutoffs() {
  const spoofMax = state.spoofThreshold;
  const genuineMax = Math.max(0.30, Number((spoofMax - CALIBRATED_GENUINE_MARGIN).toFixed(3)));
  return { genuineMax, suspiciousMax: spoofMax };
}

function classifyRisk(riskScore, tandemRejected = false) {
  if (tandemRejected) {
    return { uiStatus: "high_risk", label: "Spoof (Tandem Gate)", verdict: "SYNTHETIC_SPOOF" };
  }
  const { genuineMax, suspiciousMax } = getTierCutoffs();
  if (riskScore < genuineMax) {
    return { uiStatus: "trusted", label: "Genuine", verdict: "GENUINE" };
  }
  if (riskScore <= suspiciousMax) {
    return { uiStatus: "elevated_risk", label: "Suspicious", verdict: "SUSPICIOUS" };
  }
  return { uiStatus: "high_risk", label: "Spoof", verdict: "SYNTHETIC_SPOOF" };
}

function computeSessionAggregation() {
  const n = state.rawWindows.length;
  if (n === 0) {
    return {
      trimmedMeanLlr: 0.0,
      trimmedPSpoof: 0.0,
      emaLlrSeries: [],
      emaPSpoofSeries: [],
      fusedSeries: [],
      latestFused: 0.0,
      tandemRejected: false,
    };
  }

  // 20% Trimmed Mean LLR across active speech windows (aligned with backend/evaluation)
  function _computeTrimmedMean(arr) {
    const kLen = arr.length;
    if (kLen === 0) return 0.0;
    if (kLen >= 3) {
      const sorted = [...arr].sort((a, b) => a - b);
      const k = Math.floor(TRIM_FRACTION * kLen);
      let sliced = sorted;
      if (k > 0 && 2 * k < kLen) {
        sliced = sorted.slice(k, kLen - k);
      } else if (kLen >= 5) {
        sliced = sorted.slice(1, kLen - 1);
      }
      return sliced.reduce((a, b) => a + b, 0) / sliced.length;
    }
    return arr.reduce((a, b) => a + b, 0) / kLen;
  }

  const { genuineMax, suspiciousMax } = getTierCutoffs();
  const llrs = state.rawWindows.map((w) => w.llr);
  const trimmedMeanLlr = _computeTrimmedMean(llrs);
  const trimmedPSpoof = sigmoidNegLlr(trimmedMeanLlr);

  // K-window EMA in LLR space (reported cleanly) + corroborated tandem tracking (>=0.88 single or >=2 consecutive)
  const alpha = 2.0 / (state.smoothingWindow + 1.0);
  const emaLlrSeries = [];
  const emaPSpoofSeries = [];
  const fusedSeries = [];
  const stepTandemFlags = [];
  let ema = null;
  let consecHigh = 0;
  let highWindowCount = 0;
  let everTandem = false;
  let tandemPeakP = 0.0;

  for (let i = 0; i < n; i++) {
    const w = state.rawWindows[i];
    ema = ema === null ? w.llr : alpha * w.llr + (1.0 - alpha) * ema;
    const emaP = sigmoidNegLlr(ema);
    emaLlrSeries.push(Number(ema.toFixed(4)));
    emaPSpoofSeries.push(Number(emaP.toFixed(4)));

    if (w.acousticRisk >= state.tandemConsecThreshold || w.acousticRisk >= state.tandemSingleThreshold) {
      highWindowCount += 1;
    }
    if (w.acousticRisk >= state.tandemConsecThreshold) {
      consecHigh += 1;
    } else {
      consecHigh = 0;
    }
    if (w.acousticRisk >= state.tandemSingleThreshold || consecHigh >= state.tandemConsecWindows) {
      everTandem = true;
      tandemPeakP = Math.max(tandemPeakP, w.acousticRisk);
    }

    // Primary running score driven directly by 20% trimmed_p_spoof
    const stepTrimmedLlr = _computeTrimmedMean(llrs.slice(0, i + 1));
    const stepTrimmedP = sigmoidNegLlr(stepTrimmedLlr);
    const stepCount = i + 1;
    const stepCorroborated =
      stepCount < 5 ||
      stepTrimmedP >= genuineMax ||
      emaP >= suspiciousMax ||
      highWindowCount / stepCount >= 0.25;
    const stepTandem = (everTandem && stepCorroborated) || stepTrimmedP >= state.tandemSingleThreshold;
    stepTandemFlags.push(stepTandem);

    let stepRisk = stepTandem ? Math.max(stepTrimmedP, emaP, w.acousticRisk, tandemPeakP) : stepTrimmedP;
    fusedSeries.push(Number(Math.max(0, Math.min(1, stepRisk)).toFixed(4)));
  }

  // Primary session verdict driven directly by Layer 1 trimmed_p_spoof + corroborated tandem / L3 failure
  const latestWin = state.rawWindows[n - 1];
  const latestEmaP = emaPSpoofSeries[n - 1] ?? trimmedPSpoof;
  const challengeFailed = state.lastChallengeResult != null && state.lastChallengeResult.verified === false;
  let sessionFused = challengeFailed ? Math.max(trimmedPSpoof, 1.0 - Number(state.lastChallengeResult.confidence || 0.0)) : trimmedPSpoof;

  const sessionCorroborated =
    n < 5 ||
    trimmedPSpoof >= genuineMax ||
    latestEmaP >= suspiciousMax ||
    highWindowCount / n >= 0.25;
  const tandemRejected = (everTandem && sessionCorroborated) || trimmedPSpoof >= state.tandemSingleThreshold;
  if (tandemRejected) {
    sessionFused = Math.max(sessionFused, latestEmaP, latestWin.acousticRisk, trimmedPSpoof, tandemPeakP);
  }

  return {
    trimmedMeanLlr: Number(trimmedMeanLlr.toFixed(4)),
    trimmedPSpoof: Number(trimmedPSpoof.toFixed(4)),
    emaLlrSeries,
    emaPSpoofSeries,
    fusedSeries,
    stepTandemFlags,
    latestFused: Number(Math.max(0, Math.min(1, sessionFused)).toFixed(4)),
    tandemRejected,
  };
}

function recomputeCalibrationViews() {
  const { genuineMax, suspiciousMax } = getTierCutoffs();
  const thrText = state.spoofThreshold.toFixed(3).replace(/0$/, "");
  const genText = genuineMax.toFixed(2);
  els.valThreshold.textContent = state.spoofThreshold.toFixed(3);
  els.valSmoothing.textContent = `${state.smoothingWindow} ${state.smoothingWindow === 1 ? "window" : "windows"}`;
  if (els.calPillThr) els.calPillThr.textContent = `Threshold ${state.spoofThreshold.toFixed(3)}`;
  if (els.calPillEma) els.calPillEma.textContent = `EMA ${state.smoothingWindow}`;
  if (els.calPillTrim) els.calPillTrim.textContent = "20% Trimmed LLR";
  if (els.thresholdHint) {
    els.thresholdHint.textContent = `<${genText} Genuine · ${genText}–${thrText} Suspicious · >${thrText} Spoof`;
  }

  if (state.rawWindows.length === 0) {
    state.latestAggregation = null;
    drawTimeline();
    return;
  }

  const agg = computeSessionAggregation();
  state.latestAggregation = agg;
  state.timeline = agg.fusedSeries;

  let activeIdx = 0;
  state.scoredSegments = state.allSegments.map((seg) => {
    if (seg.isSilence) {
      return { ...seg, riskScore: 0.0, status: "silence" };
    }
    const segIdx = Math.min(activeIdx, agg.fusedSeries.length - 1);
    const fused = agg.fusedSeries[segIdx] ?? 0.0;
    const tandemFlag = agg.stepTandemFlags ? Boolean(agg.stepTandemFlags[segIdx]) : false;
    activeIdx += 1;
    const cls = classifyRisk(fused, tandemFlag);
    return { ...seg, riskScore: fused, status: cls.uiStatus };
  });

  const latestCls = classifyRisk(agg.latestFused, agg.tandemRejected);
  els.verdictBanner.dataset.status = latestCls.uiStatus;
  els.overallBadge.className = `status-badge ${latestCls.uiStatus}`;
  els.overallBadge.textContent = latestCls.label;
  els.overallScore.textContent = `${(agg.latestFused * 100).toFixed(1)}%`;

  drawTimeline();
  if (!state.micActive && state.lastRecordedSamples) {
    drawFullClipWaveform(state.lastRecordedSamples);
  } else if (!state.micActive && state.activeDemoFilename) {
    drawRiskOverlayOnly();
  }
}

function updateLevelMeter(samples) {
  if (!samples || samples.length === 0) {
    els.levelMeterFill.style.width = "0%";
    els.levelMeterFill.className = "level-fill";
    if (els.headerLevelFill) els.headerLevelFill.style.width = "0%";
    els.levelStatusBadge.className = "status-badge neutral level-badge";
    els.levelStatusBadge.textContent = "Idle";
    return;
  }

  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    const abs = Math.abs(v);
    if (abs > peak) peak = abs;
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  const pct = Math.min(100, Math.round(Math.pow(Math.min(1, rms * 4.5), 0.7) * 100));
  els.levelMeterFill.style.width = `${pct}%`;
  if (els.headerLevelFill) {
    els.headerLevelFill.style.width = `${pct}%`;
    els.headerLevelFill.style.backgroundColor =
      peak >= 0.96 ? "var(--high-risk)" : rms < SILENCE_RMS_THRESHOLD ? "var(--elevated)" : "var(--trusted)";
  }

  if (peak >= 0.96) {
    els.levelMeterFill.className = "level-fill clipping";
    els.levelStatusBadge.className = "status-badge high_risk level-badge";
    els.levelStatusBadge.textContent = "Clipping!";
  } else if (rms < SILENCE_RMS_THRESHOLD) {
    els.levelMeterFill.className = "level-fill quiet";
    els.levelStatusBadge.className = "status-badge elevated_risk level-badge";
    els.levelStatusBadge.textContent = "Silence";
  } else {
    els.levelMeterFill.className = "level-fill";
    els.levelStatusBadge.className = "status-badge trusted level-badge";
    els.levelStatusBadge.textContent = "Active";
  }
}

function updateDashboard(msg) {
  const winRange = Array.isArray(msg.window_sec) ? msg.window_sec : null;
  const startSec = winRange ? Number(winRange[0]) : Math.max(0, state.windowsAnalyzed * HOP_SECONDS);
  const endSec = winRange ? Number(winRange[1]) : startSec + 2.0;

  if (msg.is_silence) {
    state.silenceWindows += 1;
    state.allSegments.push({ chunkIndex: msg.chunk_index, startSec, endSec, isSilence: true });
    els.telemetryWindow.textContent = "Silence";
    els.l1Badge.className = "status-badge neutral";
    els.l1Badge.textContent = "Silence";
    els.l1Risk.textContent = "Gated";
    els.l1Llr.textContent = "Excluded";
    els.l2Badge.className = "status-badge neutral";
    els.l2Badge.textContent = "Inactive";
    els.l2Notes.textContent = "Inactive silence";
    recomputeCalibrationViews();
    return;
  }

  state.windowsAnalyzed += 1;
  if (msg.analysis_id) {
    state.currentAnalysisId = String(msg.analysis_id);
    state.currentAnalysisSummary = msg.analysis_summary || null;
    if (els.feedbackCard && !state.feedbackSubmitted) {
      els.feedbackCard.hidden = false;
    }
  }
  if (msg.pattern_match) {
    state.latestPatternMatch = msg.pattern_match;
    renderPatternMatchBanner(msg.pattern_match);
  }
  els.metaWindows.textContent = `${state.windowsAnalyzed} ${state.windowsAnalyzed === 1 ? "window" : "windows"}`;
  els.metaChannel.textContent = msg.telephony ? "Telephony 300–3400 Hz" : "Wideband 0–8 kHz";

  if (msg.source && !state.lastRecordedSamples) {
    els.waveformSource.textContent = msg.source;
  }

  els.telemetryWindow.textContent = `#${msg.chunk_index + 1} (${startSec.toFixed(1)}–${endSec.toFixed(1)}s)`;

  const l1 = msg.layer1_acoustic;
  const l2 = msg.layer2_prosody;
  const exp = msg.explainability || {};

  state.allSegments.push({ chunkIndex: msg.chunk_index, startSec, endSec, isSilence: false });
  state.rawWindows.push({
    chunkIndex: msg.chunk_index,
    startSec,
    endSec,
    rawRisk: Number(msg.risk_score),
    acousticRisk: Number(l1.risk_score),
    llr: Number(l1.llr ?? 0.0),
    rms: Number(l1.rms ?? msg.rms ?? 0.0),
    acousticLabel: l1.label,
    inferenceMs: Number(l1.inference_ms),
    featureMs: Number(l1.feature_ms),
    modelMs: Number(l1.model_ms),
    backend: l1.backend,
    prosodyRisk: Number(l2.prosody_risk),
    prosodyNotes: l2.notes || [],
    prosodySummary: l2.summary || "",
    prosodyMetrics: l2.metrics || {},
    topBands: exp.top_bands || [],
    explainSummary: exp.summary || "",
  });

  els.btnExportReport.disabled = false;
  els.btnCopySummary.disabled = false;

  // Layer 1
  els.l1Badge.className = `status-badge ${l1.label}`;
  els.l1Badge.textContent = l1.label === "synthetic" ? "Synthetic" : "Genuine";
  els.l1Risk.textContent = `${(l1.risk_score * 100).toFixed(1)}%`;
  els.l1Llr.textContent = `${Number(l1.llr ?? 0) >= 0 ? "+" : ""}${Number(l1.llr ?? 0).toFixed(2)}`;
  els.l1Latency.textContent = `${l1.inference_ms.toFixed(1)} ms`;
  els.l1Breakdown.textContent = `${l1.feature_ms.toFixed(1)} ms · ${l1.model_ms.toFixed(1)} ms`;
  els.l1Backend.textContent = l1.backend === "onnx_int8" ? "INT8 ONNX" : String(l1.backend || "ONNX");

  // Layer 2
  const l2Status = l2.prosody_risk > 0.60 ? "high_risk" : l2.prosody_risk >= 0.35 ? "elevated_risk" : "trusted";
  els.l2Badge.className = `status-badge ${l2Status}`;
  els.l2Badge.textContent = l2Status === "trusted" ? "Natural" : "Anomalous";
  els.l2Risk.textContent = (l2.prosody_risk * 100).toFixed(1) + "%";
  const m = l2.metrics || {};
  els.l2F0.textContent = `${m.f0_mean_hz ?? 0} Hz (±${m.f0_std_hz ?? 0})`;
  els.l2Rhythm.textContent = `${m.syllable_rate_hz ?? 0} Hz · ${m.pause_regularity ?? 0}`;
  els.l2Notes.textContent = formatProsodySummary(l2.summary);

  // Explainability
  if (msg.explainability) {
    const agg = computeSessionAggregation();
    const verdictCls = classifyRisk(agg.latestFused, agg.tandemRejected);
    els.explainSummary.textContent = formatPlainTakeaway(exp, verdictCls);
    els.metaTopBands.textContent = formatAttributionPill(exp);
    els.explainMethod.textContent = exp.method === "grad_cam" ? "Grad-CAM" : "Spectral";
    const dom = exp.domain_importance || {};
    els.domLfcc.textContent = dom.lfcc != null ? `${Math.round(dom.lfcc * 100)}%` : "—";
    els.domCqcc.textContent = dom.cqcc != null ? `${Math.round(dom.cqcc * 100)}%` : "—";
    els.domMgd.textContent = dom.phase_mgd != null ? `${Math.round(dom.phase_mgd * 100)}%` : "—";
    state.lastHeatmapPayload = {
      heatmap: exp.heatmap || [],
      bandLabels: exp.freq_bands_hz || [],
      telephony: exp.telephony,
    };
    drawHeatmap(exp.heatmap || [], exp.freq_bands_hz || [], exp.telephony);
  }

  recomputeCalibrationViews();
}

function setPlaybackControlsEnabled(enabled) {
  state.hasAudioLoaded = enabled;
  els.btnPlayPause.disabled = !enabled;
  els.btnReanalyze.disabled = !enabled;
  if (enabled) {
    els.btnDownloadWav.classList.remove("is-disabled");
    els.btnDownloadWav.setAttribute("aria-disabled", "false");
  } else {
    els.btnDownloadWav.classList.add("is-disabled");
    els.btnDownloadWav.setAttribute("aria-disabled", "true");
    els.btnDownloadWav.href = "#";
    els.btnPlayPause.textContent = "Play Recorded Audio";
  }
}

function clearSessionState() {
  state.timeline = [];
  state.timelineRenderPoints = [];
  state.latestAggregation = null;
  state.hoveredPointIdx = -1;
  if (els.timelineTooltip) els.timelineTooltip.hidden = true;
  if (state.playheadAnimId) {
    cancelAnimationFrame(state.playheadAnimId);
    state.playheadAnimId = null;
  }
  state.rawWindows = [];
  state.allSegments = [];
  state.windowsAnalyzed = 0;
  state.silenceWindows = 0;
  state.chunksSent = 0;
  state.scoredSegments = [];
  state.recordedChunks = [];
  state.recordedSamplesCount = 0;
  state.captureCapReached = false;
  state.lastRecordedSamples = null;
  state.recordedDurationSec = 0;
  state.activeDemoFilename = null;
  state.activeInputSource = "Idle";
  state.activeOrigSampleRate = SAMPLE_RATE;
  state.lastChallengeResult = null;
  state.lastHeatmapPayload = null;
  state.currentAnalysisId = null;
  state.currentAnalysisSummary = null;
  state.latestPatternMatch = null;
  renderPatternMatchBanner(null);
  resetFeedbackUI();
  if (state.healthReady && !state.analysisInFlight) {
    setAnalysisProgress(state.modelBackend === "onnx_int8" ? "Ready · INT8 ONNX" : "Ready · ONNX", 0, "ok");
  }

  if (state.recordedUrl) {
    URL.revokeObjectURL(state.recordedUrl);
    state.recordedUrl = null;
  }
  if (state.wavesurfer) {
    state.wavesurfer.destroy();
    state.wavesurfer = null;
  }
  els.wavesurferBox.innerHTML = "";
  els.recordedAudioPlayer.pause();
  els.recordedAudioPlayer.removeAttribute("src");
  els.recordedAudioPlayer.load();
  setPlaybackControlsEnabled(false);

  els.btnExportReport.disabled = true;
  els.btnCopySummary.disabled = true;
  els.copyToast.hidden = true;

  els.telemetryDuration.textContent = "00:00.0";
  els.telemetryChunks.textContent = "0";
  els.telemetryWindow.textContent = "—";
  updateLevelMeter(null);

  els.verdictBanner.dataset.status = "standby";
  els.overallBadge.className = "status-badge";
  els.overallBadge.textContent = "Standby";
  els.overallScore.textContent = "—";
  els.metaWindows.textContent = "0 windows";
  els.metaTopBands.textContent = "—";
  els.explainSummary.textContent = "Record live audio or upload a clip to verify voice authenticity.";
  els.waveformSource.textContent = "Idle";

  els.l1Badge.className = "status-badge neutral";
  els.l1Badge.textContent = "Waiting";
  els.l1Risk.textContent = "—";
  els.l1Llr.textContent = "—";
  els.l1Latency.textContent = "—";
  els.l1Breakdown.textContent = "—";
  els.l1Backend.textContent = "—";

  els.l2Badge.className = "status-badge neutral";
  els.l2Badge.textContent = "Waiting";
  els.l2Risk.textContent = "—";
  els.l2F0.textContent = "—";
  els.l2Rhythm.textContent = "—";
  els.l2Notes.textContent = "—";

  drawTimeline();
  drawWaveform(new Float32Array(256));
  drawEmptyHeatmap();
}

// --- Canvas Renderers (Synchronized Time Axis, Risk Overlay & Interactive Timeline) ---
const PLOT_PAD_L = 44;
const PLOT_PAD_R = 16;

function getPlotDurationSec(fallbackSec = 0) {
  const playerDur = els.recordedAudioPlayer ? els.recordedAudioPlayer.duration : 0;
  let segMax = 0;
  for (let i = 0; i < state.allSegments.length; i++) {
    const endS = Number(state.allSegments[i].endSec || 0);
    if (endS > segMax) segMax = endS;
  }
  if (!state.micActive && Number.isFinite(playerDur) && playerDur > 0) {
    return Math.max(playerDur, segMax, fallbackSec);
  }
  return Math.max(Number(fallbackSec) || 0, Number(state.recordedDurationSec) || 0, segMax, 0);
}

function chooseNiceStep(durationSec) {
  if (durationSec <= 4) return 1;
  if (durationSec <= 10) return 2;
  if (durationSec <= 25) return 5;
  if (durationSec <= 60) return 10;
  return 20;
}

function drawTimeAxisTicks(ctx, padL, plotW, axisY, canvasH, totalDurationSec, pal) {
  ctx.strokeStyle = pal.axisBorder;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, axisY);
  ctx.lineTo(padL + plotW, axisY);
  ctx.stroke();

  if (totalDurationSec <= 0) return;

  const step = chooseNiceStep(totalDurationSec);
  const ticks = [];
  for (let t = 0; t <= totalDurationSec + 1e-4; t += step) {
    ticks.push(Number(t.toFixed(1)));
  }
  if (ticks.length === 0 || totalDurationSec - ticks[ticks.length - 1] > step * 0.35) {
    ticks.push(Number(totalDurationSec.toFixed(1)));
  }

  ctx.fillStyle = pal.textMuted;
  ctx.font = '10.5px "JetBrains Mono", monospace';
  ctx.textBaseline = "bottom";

  let lastRightPx = -Infinity;
  ticks.forEach((t, idx) => {
    const frac = Math.max(0, Math.min(1, t / totalDurationSec));
    const x = padL + frac * plotW;
    ctx.strokeStyle = pal.gridLine;
    ctx.beginPath();
    ctx.moveTo(x, axisY);
    ctx.lineTo(x, axisY + 4);
    ctx.stroke();

    const label = `${t.toFixed(1)}s`;
    const labelW = ctx.measureText(label).width;
    if (idx === 0) {
      ctx.textAlign = "left";
      if (x + labelW > lastRightPx) {
        ctx.fillText(label, x, canvasH - 3);
        lastRightPx = x + labelW + 8;
      }
    } else if (idx === ticks.length - 1) {
      ctx.textAlign = "right";
      if (x - labelW >= lastRightPx) {
        ctx.fillText(label, x, canvasH - 3);
      }
    } else {
      ctx.textAlign = "center";
      const leftEdge = x - labelW / 2;
      if (leftEdge >= lastRightPx && x + labelW / 2 <= padL + plotW - 24) {
        ctx.fillText(label, x, canvasH - 3);
        lastRightPx = x + labelW / 2 + 8;
      }
    }
  });
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
}

function drawSyncPlayhead(ctx, padL, plotW, topY, bottomY, totalDurationSec, pal) {
  if (state.micActive || !state.hasAudioLoaded || totalDurationSec <= 0) return;
  const dur = Number.isFinite(els.recordedAudioPlayer.duration) && els.recordedAudioPlayer.duration > 0
    ? els.recordedAudioPlayer.duration
    : totalDurationSec;
  const cur = Number(els.recordedAudioPlayer.currentTime || 0);
  if (dur <= 0 || (cur <= 0 && els.recordedAudioPlayer.paused)) return;

  const frac = Math.max(0, Math.min(1, cur / dur));
  const curX = padL + frac * plotW;
  ctx.save();
  ctx.strokeStyle = pal.playbackCursor;
  ctx.fillStyle = pal.playbackCursor;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(curX, topY);
  ctx.lineTo(curX, bottomY);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(curX - 4, topY);
  ctx.lineTo(curX + 4, topY);
  ctx.lineTo(curX, topY + 5);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawRiskSegmentsOnCanvas(ctx, padL, plotW, padT, plotH, totalDurationSec) {
  if (!state.scoredSegments.length || totalDurationSec <= 0) return;

  for (let i = 0; i < state.scoredSegments.length; i++) {
    const seg = state.scoredSegments[i];
    const x0 = padL + Math.max(0, Math.min(1, seg.startSec / totalDurationSec)) * plotW;
    const x1 = Math.max(x0 + 2, padL + Math.max(0, Math.min(1, seg.endSec / totalDurationSec)) * plotW);
    const segW = Math.min(padL + plotW - x0, x1 - x0);
    if (segW <= 0) continue;

    let fillColor = "rgba(22, 163, 74, 0.05)";
    let barColor = "#16a34a";
    if (seg.status === "silence") {
      fillColor = "rgba(148, 163, 184, 0.09)";
      barColor = "#94a3b8";
    } else if (seg.status === "high_risk") {
      fillColor = "rgba(220, 38, 38, 0.12)";
      barColor = "#dc2626";
    } else if (seg.status === "elevated_risk") {
      fillColor = "rgba(245, 158, 11, 0.10)";
      barColor = "#d97706";
    }

    ctx.fillStyle = fillColor;
    ctx.fillRect(x0, padT + 3, segW, plotH - 3);

    // Crisp 3px segmented status bar along the top edge
    ctx.fillStyle = barColor;
    ctx.fillRect(x0, padT, segW, 3);
  }
}

function drawWaveform(samples, totalDurationSec = 0) {
  const canvas = els.waveformCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pal = getThemePalette();
  const padL = PLOT_PAD_L;
  const padR = PLOT_PAD_R;
  const padT = 8;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const waveTop = padT + 5;
  const waveH = plotH - 5;
  const midY = waveTop + waveH / 2;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.canvasBg;
  ctx.fillRect(0, 0, w, h);

  const axisDur = getPlotDurationSec(totalDurationSec);
  if (axisDur > 0) {
    drawRiskSegmentsOnCanvas(ctx, padL, plotW, padT, plotH, axisDur);
  }

  // Left axis label matching Risk Score Timeline gutter
  ctx.fillStyle = pal.textMuted;
  ctx.font = '10.5px "JetBrains Mono", monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("Amp", padL - 7, midY);
  ctx.fillText("+1", padL - 7, waveTop + 6);
  ctx.fillText("-1", padL - 7, waveTop + waveH - 6);
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  // Subtle 1px center baseline
  ctx.strokeStyle = pal.centerLine;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, midY);
  ctx.lineTo(padL + plotW, midY);
  ctx.stroke();

  if (samples && samples.length > 0) {
    ctx.strokeStyle = pal.waveformStroke;
    ctx.lineWidth = 1.65;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    const step = samples.length > 1 ? plotW / (samples.length - 1) : plotW;
    for (let i = 0; i < samples.length; i++) {
      const x = padL + i * step;
      const clamped = Math.max(-1, Math.min(1, samples[i]));
      const y = midY - clamped * (waveH * 0.44);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  drawTimeAxisTicks(ctx, padL, plotW, padT + plotH, h, axisDur, pal);
  drawSyncPlayhead(ctx, padL, plotW, padT, padT + plotH, axisDur, pal);
}

function drawRiskOverlayOnly() {
  const estDur = getPlotDurationSec(4.0);
  drawWaveform(new Float32Array(256), estDur);
}

function drawFullClipWaveform(samples) {
  if (!samples || samples.length === 0) return;
  const bins = 280;
  const step = Math.max(1, Math.floor(samples.length / bins));
  const envelope = new Float32Array(bins);
  for (let b = 0; b < bins; b++) {
    let peak = 0;
    const start = b * step;
    const end = Math.min(samples.length, start + step);
    for (let j = start; j < end; j++) {
      const val = samples[j];
      if (Math.abs(val) > Math.abs(peak)) peak = val;
    }
    envelope[b] = peak;
  }
  drawWaveform(envelope, samples.length / SAMPLE_RATE);
}

function drawRoundedRectPath(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

function drawTimeline() {
  const canvas = els.timelineCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pal = getThemePalette();
  const padL = PLOT_PAD_L;
  const padR = PLOT_PAD_R;
  const padT = 14;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.canvasBg;
  ctx.fillRect(0, 0, w, h);

  const { genuineMax, suspiciousMax } = getTierCutoffs();
  const ySpoof = padT + plotH * (1 - suspiciousMax);
  const yGen = padT + plotH * (1 - genuineMax);
  const yAlert = padT + plotH * (1 - state.spoofThreshold);

  ctx.fillStyle = pal.zoneSpoof;
  ctx.fillRect(padL, padT, plotW, Math.max(0, ySpoof - padT));
  ctx.fillStyle = pal.zoneSusp;
  ctx.fillRect(padL, ySpoof, plotW, Math.max(0, yGen - ySpoof));
  ctx.fillStyle = pal.zoneGen;
  ctx.fillRect(padL, yGen, plotW, Math.max(0, padT + plotH - yGen));

  // Uncluttered Y-axis ticks (0%, genuineMax, operating threshold, 100%) with tabular monospace alignment
  const yTicks = [
    { val: 0, label: "0%" },
    { val: genuineMax, label: `${Math.round(genuineMax * 100)}%` },
    { val: suspiciousMax, label: `${Math.round(suspiciousMax * 100)}%` },
    { val: 1.0, label: "100%" },
  ];
  ctx.font = '10.5px "JetBrains Mono", monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  let lastLabelY = Infinity;
  yTicks.forEach((tick) => {
    const y = padT + plotH * (1 - tick.val);
    ctx.strokeStyle = pal.gridLine;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.setLineDash([]);

    if (Math.abs(lastLabelY - y) >= 12) {
      ctx.fillStyle = pal.textMuted;
      ctx.fillText(tick.label, padL - 7, y);
      lastLabelY = y;
    }
  });
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  // Operating threshold dashed line + inset pill badge
  ctx.strokeStyle = pal.alertLine;
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.setLineDash([6, 4]);
  ctx.moveTo(padL, yAlert);
  ctx.lineTo(padL + plotW, yAlert);
  ctx.stroke();
  ctx.setLineDash([]);

  const opText = `Op ${(state.spoofThreshold * 100).toFixed(1).replace(/\.0$/, "")}%`;
  ctx.font = '600 10px "JetBrains Mono", monospace';
  const badgeW = ctx.measureText(opText).width + 12;
  const badgeH = 16;
  const badgeX = padL + plotW - badgeW - 8;
  const badgeY = yAlert - badgeH - 4 >= padT + 2 ? yAlert - badgeH - 4 : yAlert + 4;
  drawRoundedRectPath(ctx, badgeX, badgeY, badgeW, badgeH, 999);
  ctx.fillStyle = pal.alertBadgeBg;
  ctx.fill();
  ctx.strokeStyle = pal.alertBadgeBorder;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = pal.alertBadgeText;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(opText, badgeX + badgeW / 2, badgeY + badgeH / 2 + 0.5);
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  const axisDur = getPlotDurationSec(0);
  state.timelineRenderPoints = [];

  if (state.timeline.length === 0) {
    ctx.fillStyle = pal.textMuted;
    ctx.font = "12px Inter, sans-serif";
    ctx.fillText("Waiting for active voiced windows...", padL + 12, padT + plotH / 2);
    drawTimeAxisTicks(ctx, padL, plotW, padT + plotH, h, axisDur, pal);
    return;
  }

  const pts = state.timeline;
  const rawWins = state.rawWindows || [];
  const agg = state.latestAggregation;
  const coords = pts.map((v, idx) => {
    const win = rawWins[idx] || {};
    const startSec = Number.isFinite(win.startSec) ? win.startSec : idx * HOP_SECONDS;
    const endSec = Number.isFinite(win.endSec) ? win.endSec : startSec + 2.0;
    const midSec = (startSec + endSec) * 0.5;
    let x;
    if (axisDur > 0 && rawWins.length > 0) {
      x = padL + Math.max(0, Math.min(1, midSec / axisDur)) * plotW;
    } else {
      x = pts.length > 1 ? padL + (idx / (pts.length - 1)) * plotW : padL + plotW / 2;
    }
    const clampedV = Math.max(0, Math.min(1, Number(v) || 0));
    const y = padT + plotH * (1 - clampedV);
    const tandemFlag = agg && agg.stepTandemFlags ? Boolean(agg.stepTandemFlags[idx]) : false;
    const cls = classifyRisk(clampedV, tandemFlag);
    const emaPSpoof = agg && agg.emaPSpoofSeries && agg.emaPSpoofSeries[idx] != null
      ? Number(agg.emaPSpoofSeries[idx])
      : clampedV;

    return {
      x,
      y,
      val: clampedV,
      windowIndex: Number(win.chunkIndex ?? idx) + 1,
      startSec,
      endSec,
      acousticRisk: Number(win.acousticRisk ?? clampedV),
      emaPSpoof,
      cls,
    };
  });
  state.timelineRenderPoints = coords;

  // Translucent area fill beneath curve
  ctx.beginPath();
  ctx.moveTo(coords[0].x, padT + plotH);
  ctx.lineTo(coords[0].x, coords[0].y);
  for (let i = 1; i < coords.length; i++) {
    const prev = coords[i - 1];
    const curr = coords[i];
    const midX = (prev.x + curr.x) * 0.5;
    const midY = (prev.y + curr.y) * 0.5;
    ctx.quadraticCurveTo(prev.x, prev.y, midX, midY);
    if (i === coords.length - 1) {
      ctx.lineTo(curr.x, curr.y);
    }
  }
  ctx.lineTo(coords[coords.length - 1].x, padT + plotH);
  ctx.closePath();
  ctx.fillStyle = pal.timelineArea;
  ctx.fill();

  // Trajectory curve with smooth joins
  ctx.strokeStyle = pal.timelineLine;
  ctx.lineWidth = 2.0;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(coords[0].x, coords[0].y);
  for (let i = 1; i < coords.length; i++) {
    const prev = coords[i - 1];
    const curr = coords[i];
    const midX = (prev.x + curr.x) * 0.5;
    const midY = (prev.y + curr.y) * 0.5;
    ctx.quadraticCurveTo(prev.x, prev.y, midX, midY);
    if (i === coords.length - 1) {
      ctx.lineTo(curr.x, curr.y);
    }
  }
  ctx.stroke();

  // 3.5px data nodes with 1.5px white outer ring
  coords.forEach((pt, idx) => {
    const isHovered = idx === state.hoveredPointIdx;
    const fillColor = pt.cls.uiStatus === "high_risk" ? pal.dotHigh : pt.cls.uiStatus === "elevated_risk" ? pal.dotSusp : pal.dotGen;
    if (isHovered) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 7.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(15, 23, 42, 0.14)";
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, isHovered ? 4.5 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = pal.dotRing;
    ctx.stroke();
  });

  drawTimeAxisTicks(ctx, padL, plotW, padT + plotH, h, axisDur, pal);
  drawSyncPlayhead(ctx, padL, plotW, padT, padT + plotH, axisDur, pal);
}

function redrawPlaybackViews() {
  if (state.lastRecordedSamples) {
    drawFullClipWaveform(state.lastRecordedSamples);
  } else if (state.activeDemoFilename) {
    drawRiskOverlayOnly();
  } else {
    drawWaveform(new Float32Array(256));
  }
  drawTimeline();
}

function startPlayheadAnimation() {
  if (state.playheadAnimId) cancelAnimationFrame(state.playheadAnimId);
  const step = () => {
    if (!els.recordedAudioPlayer || els.recordedAudioPlayer.paused || els.recordedAudioPlayer.ended) {
      state.playheadAnimId = null;
      redrawPlaybackViews();
      return;
    }
    redrawPlaybackViews();
    state.playheadAnimId = requestAnimationFrame(step);
  };
  state.playheadAnimId = requestAnimationFrame(step);
}

function seekCanvasFromPointerEvent(canvas, ev) {
  if (state.micActive || !state.hasAudioLoaded) return;
  const dur = getPlotDurationSec(0);
  if (dur <= 0) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0) return;
  const scaleX = canvas.width / rect.width;
  const canvasX = (ev.clientX - rect.left) * scaleX;
  const plotW = canvas.width - PLOT_PAD_L - PLOT_PAD_R;
  if (plotW <= 0) return;
  const frac = Math.max(0, Math.min(1, (canvasX - PLOT_PAD_L) / plotW));
  const targetTime = frac * (Number.isFinite(els.recordedAudioPlayer.duration) && els.recordedAudioPlayer.duration > 0
    ? els.recordedAudioPlayer.duration
    : dur);
  try {
    els.recordedAudioPlayer.currentTime = targetTime;
    redrawPlaybackViews();
  } catch (e) {
    // Ignore seek error while metadata is still loading
  }
}

function clearTimelineTooltip() {
  if (state.hoveredPointIdx !== -1) {
    state.hoveredPointIdx = -1;
    drawTimeline();
  }
  if (els.timelineTooltip) els.timelineTooltip.hidden = true;
}

function getPointerClientCoords(ev) {
  const touch = (ev.touches && ev.touches[0]) || (ev.changedTouches && ev.changedTouches[0]);
  if (touch) {
    return { clientX: touch.clientX, clientY: touch.clientY };
  }
  return { clientX: ev.clientX, clientY: ev.clientY };
}

function handleTimelineHover(ev) {
  const tooltip = els.timelineTooltip;
  if (!tooltip || !state.timelineRenderPoints.length) {
    if (tooltip) tooltip.hidden = true;
    return;
  }
  const canvas = els.timelineCanvas;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const { clientX, clientY } = getPointerClientCoords(ev);
  if (!Number.isFinite(clientX) || !Number.isFinite(clientY)) return;

  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const mx = (clientX - rect.left) * scaleX;
  const my = (clientY - rect.top) * scaleY;

  let bestIdx = -1;
  let bestDist = 28;
  state.timelineRenderPoints.forEach((pt, idx) => {
    const dx = pt.x - mx;
    const dy = pt.y - my;
    const dist = Math.hypot(dx, dy);
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = idx;
    }
  });

  if (bestIdx === -1) {
    clearTimelineTooltip();
    return;
  }

  if (state.hoveredPointIdx !== bestIdx) {
    state.hoveredPointIdx = bestIdx;
    drawTimeline();
  }

  const pt = state.timelineRenderPoints[bestIdx];
  const timeText = `${((pt.startSec + pt.endSec) * 0.5).toFixed(1)}s`;
  const riskText = `${(pt.val * 100).toFixed(1)}%`;
  const statusText =
    pt.cls.uiStatus === "high_risk" ? "Spoof" : pt.cls.uiStatus === "elevated_risk" ? "Suspicious" : "Genuine";

  const spanTime = document.createElement("span");
  spanTime.className = "tt-time";
  spanTime.textContent = timeText;
  const spanRisk = document.createElement("span");
  spanRisk.className = "tt-risk";
  spanRisk.textContent = riskText;
  const spanStatus = document.createElement("span");
  spanStatus.className = `tt-status ${pt.cls.uiStatus}`;
  spanStatus.textContent = statusText;
  tooltip.replaceChildren(spanTime, spanRisk, spanStatus);
  tooltip.hidden = false;

  const relX = clientX - rect.left;
  const relY = clientY - rect.top;
  const ttW = tooltip.offsetWidth || 92;
  const ttH = tooltip.offsetHeight || 64;
  const rawLeft = relX + ttW + 14 > rect.width ? relX - ttW - 10 : relX + 10;
  const rawTop = relY - ttH - 10 < 4 ? relY + 12 : relY - ttH - 10;
  const left = Math.max(4, Math.min(rect.width - ttW - 4, rawLeft));
  const top = Math.max(4, Math.min(rect.height - ttH - 4, rawTop));
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

function drawEmptyHeatmap() {
  const canvas = els.heatmapCanvas;
  const ctx = canvas.getContext("2d");
  const pal = getThemePalette();
  ctx.fillStyle = pal.canvasBg;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = pal.textMuted;
  ctx.font = "13px Inter, sans-serif";
  ctx.fillText("Saliency heatmap will appear here once active voiced windows are scored.", 24, canvas.height / 2);
}

function saliencyColor(val) {
  const v = Math.max(0, Math.min(1, val));
  if (isDarkTheme()) {
    // Royal Black ramp: #161920 -> #9a7420 -> #e2c275 -> #ef4444
    if (v < 0.4) {
      const t = v / 0.4;
      const r = Math.round(22 + t * (154 - 22));
      const g = Math.round(25 + t * (116 - 25));
      const b = Math.round(32 + t * (32 - 32));
      return `rgb(${r},${g},${b})`;
    }
    if (v < 0.75) {
      const t = (v - 0.4) / 0.35;
      const r = Math.round(154 + t * (226 - 154));
      const g = Math.round(116 + t * (194 - 116));
      const b = Math.round(32 + t * (117 - 32));
      return `rgb(${r},${g},${b})`;
    }
    const t = (v - 0.75) / 0.25;
    const r = Math.round(226 + t * (239 - 226));
    const g = Math.round(194 + t * (68 - 194));
    const b = Math.round(117 + t * (68 - 117));
    return `rgb(${r},${g},${b})`;
  }
  if (v < 0.35) {
    const t = v / 0.35;
    const r = Math.round(248 + t * (253 - 248));
    const g = Math.round(247 + t * (230 - 247));
    const b = Math.round(244 + t * (138 - 244));
    return `rgb(${r},${g},${b})`;
  }
  if (v < 0.7) {
    const t = (v - 0.35) / 0.35;
    const r = Math.round(253 + t * (245 - 253));
    const g = Math.round(230 + t * (158 - 230));
    const b = Math.round(138 + t * (11 - 138));
    return `rgb(${r},${g},${b})`;
  }
  const t = (v - 0.7) / 0.3;
  const r = Math.round(245 + t * (220 - 245));
  const g = Math.round(158 + t * (38 - 158));
  const b = Math.round(11 + t * (38 - 11));
  return `rgb(${r},${g},${b})`;
}

function drawHeatmap(matrix, bandLabels, telephony) {
  const canvas = els.heatmapCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pal = getThemePalette();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.canvasBg;
  ctx.fillRect(0, 0, w, h);

  if (!matrix || matrix.length === 0) {
    drawEmptyHeatmap();
    return;
  }

  const labelPad = 210;
  const padT = 12;
  const padB = 22;
  const padR = 16;
  const gridW = w - labelPad - padR;
  const gridH = h - padT - padB;
  const nRows = matrix.length;
  const nCols = matrix[0].length || 1;
  const cellW = gridW / nCols;
  const cellH = gridH / nRows;

  for (let r = 0; r < nRows; r++) {
    const rowIdx = nRows - 1 - r;
    const row = matrix[rowIdx];
    const y = padT + r * cellH;
    const label = bandLabels[rowIdx] || `Band ${rowIdx}`;
    const masked = telephony && (label.startsWith("0–300") || label.startsWith("3400") || label.startsWith("5500"));

    ctx.fillStyle = masked ? pal.maskedText : pal.text;
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText(masked ? `${label} [filtered]` : label, 10, y + cellH * 0.62);

    for (let c = 0; c < nCols; c++) {
      ctx.fillStyle = masked ? pal.maskedRow : saliencyColor(row[c]);
      ctx.fillRect(labelPad + c * cellW, y, Math.ceil(cellW), Math.ceil(cellH) - 1);
    }
  }

  ctx.fillStyle = pal.textMuted;
  ctx.font = "11px Inter, sans-serif";
  ctx.fillText("0.0s", labelPad, h - 6);
  ctx.fillText("1.0s", labelPad + gridW * 0.48, h - 6);
  ctx.fillText("2.0s (window)", labelPad + gridW - 72, h - 6);
}

// --- Audio Encoding & Unified WaveSurfer + HTML5 Playback ---
function encodeWavBlob(floatSamples, sampleRate = SAMPLE_RATE) {
  const numSamples = floatSamples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  function writeStr(offset, str) {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  }

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function mergeFloat32Chunks(chunks, totalLength) {
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    merged.set(chunks[i], offset);
    offset += chunks[i].length;
  }
  return merged;
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function pcm16Base64ToFloat32(b64) {
  const binary = atob(b64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = binary.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const numSamples = Math.floor(len / 2);
  const out = new Float32Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    out[i] = view.getInt16(i * 2, true) / 32768.0;
  }
  return out;
}

function loadWaveformAndPlayer(url, chipText, metaText, sourceLabel, autoplay, downloadFilename) {
  const safeChip = sanitizeDisplayText(chipText, "Audio Clip", 96);
  const safeSource = sanitizeDisplayText(sourceLabel || safeChip, "Audio Clip", 96);
  const safeDownload = sanitizeDownloadFilename(downloadFilename, "veritas_audio.wav");
  state.activeInputSource = safeSource;
  els.waveformSource.textContent = safeChip;
  els.recordedAudioPlayer.src = url;
  els.recordedAudioPlayer.load();
  els.btnDownloadWav.href = url;
  els.btnDownloadWav.download = safeDownload;
  setPlaybackControlsEnabled(true);

  if (typeof window.WaveSurfer !== "undefined") {
    try {
      if (state.wavesurfer) {
        state.wavesurfer.destroy();
      }
      const pal = getThemePalette();
      state.wavesurfer = window.WaveSurfer.create({
        container: els.wavesurferBox,
        waveColor: pal.wsWave,
        progressColor: pal.wsProgress,
        height: 56,
        normalize: true,
        media: els.recordedAudioPlayer,
      });
    } catch (e) {
      console.warn("WaveSurfer fallback to native Audio:", e);
    }
  }

  if (autoplay) {
    els.recordedAudioPlayer.play().catch(() => {});
  }
}

function togglePlayPause() {
  if (!state.hasAudioLoaded) return;
  if (els.recordedAudioPlayer.paused) {
    els.recordedAudioPlayer.play().catch(() => {});
  } else {
    els.recordedAudioPlayer.pause();
  }
}

els.recordedAudioPlayer.addEventListener("play", () => {
  els.btnPlayPause.textContent = "Pause Audio";
  startPlayheadAnimation();
});
els.recordedAudioPlayer.addEventListener("pause", () => {
  els.btnPlayPause.textContent = "Play Recorded Audio";
  redrawPlaybackViews();
});
els.recordedAudioPlayer.addEventListener("ended", () => {
  els.btnPlayPause.textContent = "Play Recorded Audio";
  redrawPlaybackViews();
});
els.recordedAudioPlayer.addEventListener("timeupdate", redrawPlaybackViews);
els.recordedAudioPlayer.addEventListener("seeked", redrawPlaybackViews);
els.recordedAudioPlayer.addEventListener("loadedmetadata", redrawPlaybackViews);

if (els.waveformCanvas) {
  els.waveformCanvas.addEventListener("click", (ev) => seekCanvasFromPointerEvent(els.waveformCanvas, ev));
}
if (els.timelineCanvas) {
  els.timelineCanvas.addEventListener("click", (ev) => seekCanvasFromPointerEvent(els.timelineCanvas, ev));
  els.timelineCanvas.addEventListener("mousemove", handleTimelineHover);
  els.timelineCanvas.addEventListener("mouseleave", clearTimelineTooltip);
  els.timelineCanvas.addEventListener("touchstart", handleTimelineHover, { passive: true });
  els.timelineCanvas.addEventListener("touchmove", handleTimelineHover, { passive: true });
  els.timelineCanvas.addEventListener("touchend", clearTimelineTooltip);
  els.timelineCanvas.addEventListener("touchcancel", clearTimelineTooltip);
}

async function runDemoReplay(sampleChoice) {
  if (state.micActive) stopMic();
  clearUploadError();
  const ws = await ensureWebSocket();
  const telephony = els.toggleTelephony.checked;
  const filename = sampleChoice === "human" ? "sample_human_like.wav" : "sample_synthetic_like.wav";

  state.timeline = [];
  state.timelineRenderPoints = [];
  state.latestAggregation = null;
  state.hoveredPointIdx = -1;
  if (els.timelineTooltip) els.timelineTooltip.hidden = true;
  if (state.playheadAnimId) {
    cancelAnimationFrame(state.playheadAnimId);
    state.playheadAnimId = null;
  }
  state.rawWindows = [];
  state.allSegments = [];
  state.windowsAnalyzed = 0;
  state.silenceWindows = 0;
  state.scoredSegments = [];
  state.lastRecordedSamples = null;
  state.recordedDurationSec = 4.0;
  state.activeOrigSampleRate = SAMPLE_RATE;
  state.activeDemoFilename = sampleChoice;
  state.currentAnalysisId = null;
  state.currentAnalysisSummary = null;
  state.latestPatternMatch = null;
  renderPatternMatchBanner(null);
  resetFeedbackUI();
  state.chunksSent = 5; // 4.0s at 2.0s window / 0.5s hop
  els.telemetryDuration.textContent = "00:04.0";
  els.telemetryChunks.textContent = "5";
  updateLevelMeter(new Float32Array([0.2, -0.2, 0.15]));
  setAnalysisProgress("Streaming demo...", 35, "ok");

  loadWaveformAndPlayer(
    `/samples/${filename}`,
    filename,
    "",
    filename,
    true,
    filename
  );
  ws.send(JSON.stringify({ mode: "demo_replay", sample: sampleChoice, telephony }));
}

// --- Full-Clip Batch Scoring & Strict 60s Upload Validation ---
async function probeAudioFileDuration(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const probe = document.createElement("audio");
    let done = false;
    const finish = (dur) => {
      if (done) return;
      done = true;
      probe.removeAttribute("src");
      try {
        probe.load();
      } catch (e) {}
      URL.revokeObjectURL(url);
      resolve(Number.isFinite(dur) && dur > 0 ? dur : null);
    };
    const timer = setTimeout(() => finish(null), 3000);
    probe.preload = "metadata";
    probe.onloadedmetadata = () => {
      clearTimeout(timer);
      finish(probe.duration);
    };
    probe.onerror = () => {
      clearTimeout(timer);
      finish(null);
    };
    probe.src = url;
  });
}

function applyBatchScoreResult(data, sourceName) {
  const safeSource = sanitizeDisplayText(sourceName, "Audio Clip", 96);
  const windows = Array.isArray(data.windows) ? data.windows : [];

  state.timeline = [];
  state.timelineRenderPoints = [];
  state.latestAggregation = null;
  state.hoveredPointIdx = -1;
  if (els.timelineTooltip) els.timelineTooltip.hidden = true;
  state.rawWindows = [];
  state.allSegments = [];
  state.scoredSegments = [];
  state.windowsAnalyzed = 0;
  state.silenceWindows = 0;
  state.chunksSent = windows.length;
  els.telemetryChunks.textContent = String(windows.length);

  let latestActiveWin = null;
  let totalInfMs = 0;
  let totalFeatMs = 0;
  let totalModelMs = 0;

  for (let i = 0; i < windows.length; i++) {
    const w = windows[i];
    const winRange = Array.isArray(w.window_sec) ? w.window_sec : [i, i + 2.0];
    const startSec = Number(winRange[0] || 0);
    const endSec = Number(winRange[1] || startSec + 2.0);
    const chunkIdx = Number(w.window_index != null ? w.window_index : i);
    if (w.is_silence) {
      state.silenceWindows += 1;
      state.allSegments.push({ chunkIndex: chunkIdx, startSec, endSec, isSilence: true });
      continue;
    }
    state.windowsAnalyzed += 1;
    state.allSegments.push({ chunkIndex: chunkIdx, startSec, endSec, isSilence: false });
    const infMs = Number(w.inference_ms || 0);
    const featMs = Number(w.feature_ms || 0);
    const modMs = Number(w.model_ms || 0);
    totalInfMs += infMs;
    totalFeatMs += featMs;
    totalModelMs += modMs;

    const rawWin = {
      chunkIndex: chunkIdx,
      startSec,
      endSec,
      rawRisk: Number(w.risk_score || 0),
      acousticRisk: Number(w.risk_score || 0),
      llr: Number(w.llr || 0),
      rms: Number(w.rms || 0),
      acousticLabel: w.label || "genuine",
      inferenceMs: infMs,
      featureMs: featMs,
      modelMs: modMs,
      backend: w.backend || data.backend || "onnx_int8",
      prosodyRisk: Number(w.prosody_risk || 0),
      prosodyNotes: w.prosody_notes || [],
      prosodySummary: w.prosody_summary || "",
      prosodyMetrics: w.prosody_metrics || {},
      topBands: data.explainability && Array.isArray(data.explainability.top_bands) ? data.explainability.top_bands : [],
      explainSummary: data.explainability && data.explainability.summary ? data.explainability.summary : "",
    };
    state.rawWindows.push(rawWin);
    latestActiveWin = rawWin;
  }

  state.currentAnalysisId = data.analysis_id ? String(data.analysis_id) : null;
  state.currentAnalysisSummary = data.analysis_summary || null;
  if (data.pattern_match) {
    state.latestPatternMatch = data.pattern_match;
    renderPatternMatchBanner(data.pattern_match);
  } else {
    state.latestPatternMatch = null;
    renderPatternMatchBanner(null);
  }
  resetFeedbackUI();
  if (els.feedbackCard) {
    els.feedbackCard.hidden = !state.currentAnalysisId;
  }

  els.waveformSource.textContent = safeSource;
  els.metaChannel.textContent = els.toggleTelephony.checked ? "Telephony 300–3400 Hz" : "Wideband 0–8 kHz";
  els.metaWindows.textContent = `${state.windowsAnalyzed} ${state.windowsAnalyzed === 1 ? "window" : "windows"}`;

  const durDisplay = formatDuration(Number(data.duration_sec || state.recordedDurationSec || 0));
  if (latestActiveWin === null || data.is_silence) {
    els.telemetryWindow.textContent = `Silence (${durDisplay})`;
    els.l1Badge.className = "status-badge neutral";
    els.l1Badge.textContent = "Silence";
    els.l1Risk.textContent = "Gated";
    els.l1Llr.textContent = "Excluded";
    els.l1Latency.textContent = "0.0 ms";
    els.l1Breakdown.textContent = "0.0 ms · 0.0 ms";
    els.l1Backend.textContent = data.backend === "onnx_int8" ? "INT8 ONNX" : String(data.backend || "ONNX");
    els.l2Badge.className = "status-badge neutral";
    els.l2Badge.textContent = "Inactive";
    els.l2Notes.textContent = "Inactive silence";
    els.explainSummary.textContent = "No active speech detected above silence gate.";
    recomputeCalibrationViews();
    els.verdictBanner.dataset.status = "standby";
    els.overallBadge.className = "status-badge neutral";
    els.overallBadge.textContent = "Silence";
    els.overallScore.textContent = "0.0%";
    els.btnExportReport.disabled = false;
    els.btnCopySummary.disabled = false;
    setAnalysisProgress(`Ready · Complete (${durDisplay})`, 100, "ok");
    return;
  }

  els.telemetryWindow.textContent = `Complete (${durDisplay})`;
  els.btnExportReport.disabled = false;
  els.btnCopySummary.disabled = false;

  // Layer 1 (latest window + average latency across evaluated clip)
  const nAct = Math.max(1, state.windowsAnalyzed);
  els.l1Badge.className = `status-badge ${latestActiveWin.acousticLabel}`;
  els.l1Badge.textContent = latestActiveWin.acousticLabel === "synthetic" ? "Synthetic" : "Genuine";
  els.l1Risk.textContent = `${(latestActiveWin.acousticRisk * 100).toFixed(1)}%`;
  els.l1Llr.textContent = `${latestActiveWin.llr >= 0 ? "+" : ""}${latestActiveWin.llr.toFixed(2)}`;
  els.l1Latency.textContent = `${(totalInfMs / nAct).toFixed(1)} ms`;
  els.l1Breakdown.textContent = `${(totalFeatMs / nAct).toFixed(1)} ms · ${(totalModelMs / nAct).toFixed(1)} ms`;
  els.l1Backend.textContent = latestActiveWin.backend === "onnx_int8" ? "INT8 ONNX" : String(latestActiveWin.backend || "ONNX");

  // Layer 2 (clip-level prosody)
  const l2 = data.layer2_prosody || {
    prosody_risk: latestActiveWin.prosodyRisk,
    summary: latestActiveWin.prosodySummary,
    metrics: latestActiveWin.prosodyMetrics,
  };
  const l2RiskVal = Number(l2.prosody_risk || 0);
  const l2Status = l2RiskVal > 0.60 ? "high_risk" : l2RiskVal >= 0.35 ? "elevated_risk" : "trusted";
  els.l2Badge.className = `status-badge ${l2Status}`;
  els.l2Badge.textContent = l2Status === "trusted" ? "Natural" : "Anomalous";
  els.l2Risk.textContent = `${(l2RiskVal * 100).toFixed(1)}%`;
  const m = l2.metrics || {};
  els.l2F0.textContent = `${m.f0_mean_hz ?? 0} Hz (±${m.f0_std_hz ?? 0})`;
  els.l2Rhythm.textContent = `${m.syllable_rate_hz ?? 0} Hz · ${m.pause_regularity ?? 0}`;
  els.l2Notes.textContent = formatProsodySummary(l2.summary);

  recomputeCalibrationViews();

  // Explainability
  if (data.explainability) {
    const exp = data.explainability;
    const agg = state.latestAggregation || computeSessionAggregation();
    const verdictCls = classifyRisk(agg.latestFused, agg.tandemRejected);
    els.explainSummary.textContent = formatPlainTakeaway(exp, verdictCls);
    els.metaTopBands.textContent = formatAttributionPill(exp);
    els.explainMethod.textContent = exp.method === "grad_cam" ? "Grad-CAM" : "Spectral";
    const dom = exp.domain_importance || {};
    els.domLfcc.textContent = dom.lfcc != null ? `${Math.round(dom.lfcc * 100)}%` : "—";
    els.domCqcc.textContent = dom.cqcc != null ? `${Math.round(dom.cqcc * 100)}%` : "—";
    els.domMgd.textContent = dom.phase_mgd != null ? `${Math.round(dom.phase_mgd * 100)}%` : "—";
    state.lastHeatmapPayload = {
      heatmap: exp.heatmap || [],
      bandLabels: exp.freq_bands_hz || [],
      telephony: exp.telephony,
    };
    drawHeatmap(exp.heatmap || [], exp.freq_bands_hz || [], exp.telephony);
  }

  setAnalysisProgress(`Ready · Complete (${state.windowsAnalyzed} win)`, 100, "ok");
}

async function scoreSamplesBatch(samples, sourceName, existingWavBlob = null) {
  if (!samples || samples.length === 0) return;
  const clipDuration = samples.length / SAMPLE_RATE;
  if (clipDuration > MAX_UPLOAD_SECONDS) {
    const msg = "Audio exceeds the 60-second limit on the hosted demo. Please upload a clip 60 seconds or shorter.";
    setUploadError(msg);
    els.waveformSource.textContent = "Rejected (>60s)";
    return;
  }

  state.analysisInFlight = true;
  state.currentAnalysisId = null;
  state.currentAnalysisSummary = null;
  state.latestPatternMatch = null;
  renderPatternMatchBanner(null);
  resetFeedbackUI();
  clearUploadError();

  els.btnReanalyze.disabled = true;
  els.telemetryWindow.textContent = `Scoring ${formatDuration(clipDuration)}...`;
  setAnalysisProgress(`Analyzing ${clipDuration.toFixed(1)}s clip...`, 30, "ok");

  try {
    const wavBlob = existingWavBlob || encodeWavBlob(samples, SAMPLE_RATE);
    const wavBuf = await wavBlob.arrayBuffer();
    if (wavBuf.byteLength > MAX_UPLOAD_BYTES) {
      throw new Error("Encoded clip exceeds the 10 MB upload limit.");
    }
    setAnalysisProgress(`Scoring ${clipDuration.toFixed(1)}s clip...`, 65, "ok");
    const res = await fetch("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        audio_b64: arrayBufferToBase64(wavBuf),
        filename: sanitizeDownloadFilename(sourceName, "audio_upload.wav"),
        sample_rate: SAMPLE_RATE,
        telephony: els.toggleTelephony.checked,
        max_windows: 120,
        hop_sec: 1.0,
        include_details: true,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Clip analysis failed (${res.status})`);
    }
    state.healthReady = true;
    state.healthFailCount = 0;
    applyBatchScoreResult(data, sourceName);
  } catch (err) {
    const errMsg = sanitizeDisplayText(err.message || "Audio analysis failed.", "Audio analysis failed.", 200);
    setUploadError(errMsg);
    els.telemetryWindow.textContent = "Analysis failed";
    setAnalysisProgress(state.healthReady ? "Ready · Error" : "Server offline", 0, state.healthReady ? "ok" : "error");
  } finally {
    state.analysisInFlight = false;
    els.btnReanalyze.disabled = !state.hasAudioLoaded;
  }
}

async function handleUploadedFile(file) {
  if (!file) return;
  if (state.micActive) stopMic();
  clearUploadError();
  clearSessionState();

  const safeFilename = sanitizeDownloadFilename(file.name, "audio_upload.wav");
  els.waveformSource.textContent = safeFilename;

  if (typeof file.size === "number" && file.size > MAX_UPLOAD_BYTES) {
    const msg = `File exceeds the ${(MAX_UPLOAD_BYTES / (1024 * 1024)).toFixed(0)} MB maximum upload limit. Please choose a clip 60 seconds or shorter.`;
    clearSessionState();
    setUploadError(msg);
    els.waveformSource.textContent = "Upload rejected (too large)";
    return;
  }

  let rejectedByLimit = false;
  try {
    setAnalysisProgress("Checking audio duration...", 15, "ok");
    const arrayBuffer = await file.arrayBuffer();
    let mono16k = null;
    let origSr = SAMPLE_RATE;
    let browserDecoded = false;

    try {
      const decodeCtx = new (window.AudioContext || window.webkitAudioContext)();
      try {
        const audioBuf = await decodeCtx.decodeAudioData(arrayBuffer.slice(0));
        origSr = audioBuf.sampleRate;
        const decodedDur = Number(audioBuf.duration || (audioBuf.length / Math.max(origSr, 1)));
        if (decodedDur > MAX_UPLOAD_SECONDS) {
          rejectedByLimit = true;
          clearSessionState();
          setUploadError("Audio exceeds the 60-second limit on the hosted demo. Please upload a clip 60 seconds or shorter.");
          els.waveformSource.textContent = "Rejected (>60s)";
          return;
        }
        const numChannels = audioBuf.numberOfChannels;
        const length = audioBuf.length;
        const mono = new Float32Array(length);
        for (let ch = 0; ch < numChannels; ch++) {
          const chData = audioBuf.getChannelData(ch);
          for (let i = 0; i < length; i++) mono[i] += chData[i] / numChannels;
        }
        mono16k = downsampleFloat32(mono, origSr, SAMPLE_RATE);
        browserDecoded = true;
      } finally {
        await decodeCtx.close().catch(() => {});
      }
    } catch (browserErr) {
      browserDecoded = false;
    }

    if (!browserDecoded) {
      const probedDuration = await probeAudioFileDuration(file);
      if (probedDuration !== null && probedDuration > MAX_UPLOAD_SECONDS) {
        rejectedByLimit = true;
        clearSessionState();
        setUploadError("Audio exceeds the 60-second limit on the hosted demo. Please upload a clip 60 seconds or shorter.");
        els.waveformSource.textContent = "Rejected (>60s)";
        return;
      }
      const res = await fetch("/api/analyze-file", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: safeFilename,
          audio_b64: arrayBufferToBase64(arrayBuffer),
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server decode failed (${res.status})`);
      }
      const data = await res.json();
      origSr = data.sample_rate || SAMPLE_RATE;
      mono16k = pcm16Base64ToFloat32(data.pcm16_b64);
    }

    if (!mono16k || mono16k.length === 0) {
      throw new Error("Uploaded file contains no audio samples");
    }

    const durationSec = mono16k.length / SAMPLE_RATE;
    if (durationSec > MAX_UPLOAD_SECONDS) {
      rejectedByLimit = true;
      clearSessionState();
      setUploadError("Audio exceeds the 60-second limit on the hosted demo. Please upload a clip 60 seconds or shorter.");
      els.waveformSource.textContent = "Rejected (>60s)";
      return;
    }

    state.lastRecordedSamples = mono16k;
    state.recordedDurationSec = durationSec;
    state.activeOrigSampleRate = origSr;
    state.activeDemoFilename = null;

    els.telemetryDuration.textContent = formatDuration(durationSec);

    const wavBlob = encodeWavBlob(mono16k, SAMPLE_RATE);
    if (state.recordedUrl) URL.revokeObjectURL(state.recordedUrl);
    state.recordedUrl = URL.createObjectURL(wavBlob);

    drawFullClipWaveform(mono16k);
    loadWaveformAndPlayer(
      state.recordedUrl,
      safeFilename,
      "",
      safeFilename,
      false,
      `veritas_upload_${makeTimestampTag()}.wav`
    );

    await scoreSamplesBatch(mono16k, safeFilename, wavBlob);
  } catch (err) {
    if (!rejectedByLimit) {
      clearSessionState();
      els.waveformSource.textContent = "Upload error";
      setUploadError(err.message || "Failed to decode audio file.");
      setAnalysisProgress(state.healthReady ? "Ready · Error" : "Server offline", 0, state.healthReady ? "ok" : "error");
    }
  }
}

// --- Live Microphone Streaming (16 kHz PCM16, 0.5s Hop, 60s Capture Buffer) ---
function downsampleFloat32(buffer, inputSr, targetSr) {
  if (inputSr === targetSr) return buffer;
  const ratio = inputSr / targetSr;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Float32Array(newLength);
  for (let i = 0; i < newLength; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(buffer.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += buffer[j];
    result[i] = end > start ? sum / (end - start) : buffer[start] || 0;
  }
  return result;
}

function float32ToPcm16Base64(floatSamples) {
  const buf = new ArrayBuffer(floatSamples.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < floatSamples.length; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  const bytes = new Uint8Array(buf);
  let binary = "";
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  return btoa(binary);
}

async function startMic() {
  const ws = await ensureWebSocket();
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "reset_session" }));
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }
  const source = audioCtx.createMediaStreamSource(stream);
  const processor = audioCtx.createScriptProcessor(4096, 1, 1);
  const zeroGain = audioCtx.createGain();
  zeroGain.gain.value = 0;

  state.mediaStream = stream;
  state.audioCtx = audioCtx;
  state.source = source;
  state.processor = processor;
  state.zeroGain = zeroGain;
  state.pcmBuffer = [];
  state.recordedChunks = [];
  state.recordedSamplesCount = 0;
  state.captureCapReached = false;
  state.lastRecordedSamples = null;
  state.recordedDurationSec = 0;
  state.activeDemoFilename = null;
  state.activeInputSource = "Live Microphone (16 kHz Mono)";
  state.activeOrigSampleRate = audioCtx.sampleRate;
  state.rawWindows = [];
  state.allSegments = [];
  state.scoredSegments = [];
  state.timeline = [];
  state.windowsAnalyzed = 0;
  state.silenceWindows = 0;
  state.chunksSent = 0;
  state.currentAnalysisId = null;
  state.currentAnalysisSummary = null;
  state.latestPatternMatch = null;
  clearUploadError();
  renderPatternMatchBanner(null);
  resetFeedbackUI();
  state.micActive = true;

  if (state.wavesurfer) {
    state.wavesurfer.destroy();
    state.wavesurfer = null;
  }
  els.wavesurferBox.innerHTML = "";
  els.recordedAudioPlayer.pause();
  els.recordedAudioPlayer.removeAttribute("src");
  setPlaybackControlsEnabled(false);

  els.btnMic.textContent = "Stop Microphone";
  els.btnMic.classList.add("recording");
  els.waveformSource.textContent = "Live Microphone";
  els.telemetryDuration.textContent = "00:00.0";
  els.telemetryChunks.textContent = "0";
  els.telemetryWindow.textContent = "Buffering";

  processor.onaudioprocess = (ev) => {
    if (!state.micActive) return;
    const input = ev.inputBuffer.getChannelData(0);
    const ds = downsampleFloat32(input, audioCtx.sampleRate, SAMPLE_RATE);

    if (!state.captureCapReached) {
      const remaining = MAX_CAPTURE_SAMPLES - state.recordedSamplesCount;
      if (remaining > 0) {
        const slice = ds.length <= remaining ? ds.slice() : ds.slice(0, remaining);
        state.recordedChunks.push(slice);
        state.recordedSamplesCount += slice.length;
      }
      if (state.recordedSamplesCount >= MAX_CAPTURE_SAMPLES) {
        state.captureCapReached = true;
      }
    }

    for (let i = 0; i < ds.length; i++) state.pcmBuffer.push(ds[i]);

    const durSec = state.recordedSamplesCount / SAMPLE_RATE;
    state.recordedDurationSec = durSec;
    const formatted = formatDuration(durSec);
    els.telemetryDuration.textContent = state.captureCapReached ? `${formatted} (60s max)` : formatted;

    updateLevelMeter(ds);

    const preview = new Float32Array(256);
    const stride = Math.max(1, Math.floor(input.length / 256));
    for (let i = 0; i < 256; i++) preview[i] = input[i * stride] || 0;
    drawWaveform(preview);
  };

  source.connect(processor);
  processor.connect(zeroGain);
  zeroGain.connect(audioCtx.destination);

  // Send ~0.5s PCM16 chunks over WebSocket (Section 5 hop)
  state.pcmSendTimer = setInterval(() => {
    if (!state.micActive || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    if (state.pcmBuffer.length < HOP_SAMPLES) return;
    const chunk = new Float32Array(state.pcmBuffer.splice(0, state.pcmBuffer.length));
    state.chunksSent += 1;
    els.telemetryChunks.textContent = String(state.chunksSent);
    state.ws.send(
      JSON.stringify({
        audio_b64: float32ToPcm16Base64(chunk),
        sample_rate: SAMPLE_RATE,
        telephony: els.toggleTelephony.checked,
      })
    );
  }, MIC_SEND_INTERVAL_MS);
}

function stopMic() {
  const wasActive = state.micActive;
  state.micActive = false;
  if (state.pcmSendTimer) {
    clearInterval(state.pcmSendTimer);
    state.pcmSendTimer = null;
  }
  if (state.source) {
    try { state.source.disconnect(); } catch (e) {}
    state.source = null;
  }
  if (state.processor) {
    state.processor.onaudioprocess = null;
    try { state.processor.disconnect(); } catch (e) {}
    state.processor = null;
  }
  if (state.zeroGain) {
    try { state.zeroGain.disconnect(); } catch (e) {}
    state.zeroGain = null;
  }
  if (state.audioCtx) state.audioCtx.close().catch(() => {});
  if (state.mediaStream) state.mediaStream.getTracks().forEach((t) => t.stop());
  els.btnMic.textContent = "Start Live Microphone";
  els.btnMic.classList.remove("recording");
  updateLevelMeter(null);

  if (wasActive && state.recordedSamplesCount > 0) {
    if (state.pcmBuffer.length >= 4000 && state.ws && state.ws.readyState === WebSocket.OPEN) {
      const tail = new Float32Array(state.pcmBuffer.splice(0, state.pcmBuffer.length));
      state.chunksSent += 1;
      els.telemetryChunks.textContent = String(state.chunksSent);
      state.ws.send(
        JSON.stringify({
          audio_b64: float32ToPcm16Base64(tail),
          sample_rate: SAMPLE_RATE,
          telephony: els.toggleTelephony.checked,
        })
      );
    }

    const fullSamples = mergeFloat32Chunks(state.recordedChunks, state.recordedSamplesCount);
    state.lastRecordedSamples = fullSamples;
    const durationSec = fullSamples.length / SAMPLE_RATE;
    state.recordedDurationSec = durationSec;
    const wavBlob = encodeWavBlob(fullSamples, SAMPLE_RATE);

    if (state.recordedUrl) URL.revokeObjectURL(state.recordedUrl);
    state.recordedUrl = URL.createObjectURL(wavBlob);

    const tsFilename = `veritas_capture_${makeTimestampTag()}.wav`;
    drawFullClipWaveform(fullSamples);
    loadWaveformAndPlayer(
      state.recordedUrl,
      "Live Microphone",
      "",
      "Live Microphone Capture",
      false,
      tsFilename
    );
  }
}

async function reanalyzeRecordedClip() {
  if (state.activeDemoFilename) {
    await runDemoReplay(state.activeDemoFilename);
    return;
  }
  if (!state.lastRecordedSamples || state.lastRecordedSamples.length === 0) return;

  const srcName = state.activeInputSource && state.activeInputSource !== "Idle" ? state.activeInputSource : "Recorded Clip";
  els.waveformSource.textContent = srcName;
  await scoreSamplesBatch(state.lastRecordedSamples, srcName);
}

// --- Forensic Report Export & Summary Copy ---
function buildForensicReport() {
  const agg = computeSessionAggregation();
  const overallRisk = agg.latestFused;
  const cls = classifyRisk(overallRisk, agg.tandemRejected);
  const latestWin = state.rawWindows[state.rawWindows.length - 1] || null;
  const avgInfMs = state.rawWindows.length
    ? state.rawWindows.reduce((acc, w) => acc + w.inferenceMs, 0) / state.rawWindows.length
    : 0.0;

  return {
    session_metadata: {
      generated_at_iso: new Date().toISOString(),
      input_source: sanitizeDownloadFilename(state.activeInputSource, "live_stream"),
      duration_sec: Number((state.recordedDurationSec || 0).toFixed(2)),
      sample_rate: SAMPLE_RATE,
      native_sample_rate: state.activeOrigSampleRate,
      hop_sec: HOP_SECONDS,
      telephony_filter_enabled: els.toggleTelephony.checked,
      model_artifact: sanitizeDownloadFilename(state.modelArtifact, "veritas_model_int8.onnx"),
      backend: sanitizeDisplayText(state.modelBackend, "onnx_int8", 64),
      calibration: {
        temperature: state.calibratedTemperature,
        silence_rms_threshold: SILENCE_RMS_THRESHOLD,
        spoof_alert_threshold: Number(state.spoofThreshold.toFixed(6)),
        ema_smoothing_window: state.smoothingWindow,
        trimmed_mean_fraction: TRIM_FRACTION,
        fusion_weights: { layer1: WEIGHT_L1, layer2: WEIGHT_L2, layer3: WEIGHT_L3 },
        tandem_l1_reject_threshold: state.tandemSingleThreshold,
        tandem_consecutive_threshold: state.tandemConsecThreshold,
        tandem_consecutive_windows: state.tandemConsecWindows,
      },
    },
    verdict: {
      final_verdict: cls.verdict,
      overall_risk_score: Number(overallRisk.toFixed(4)),
      tandem_rejected: agg.tandemRejected,
      trimmed_mean_llr: agg.trimmedMeanLlr,
      trimmed_p_spoof: agg.trimmedPSpoof,
      active_voiced_windows: state.rawWindows.length,
      silence_windows_gated: state.silenceWindows,
    },
    layer1_acoustic: {
      avg_inference_ms: Number(avgInfMs.toFixed(2)),
      windows: state.rawWindows.map((w, idx) => ({
        window_index: w.chunkIndex,
        start_sec: w.startSec,
        end_sec: w.endSec,
        rms: w.rms,
        llr: w.llr,
        acoustic_p_spoof: w.acousticRisk,
        label: w.acousticLabel,
        ema_llr: agg.emaLlrSeries[idx],
        ema_p_spoof: agg.emaPSpoofSeries[idx],
        fused_risk: agg.fusedSeries[idx],
        inference_ms: w.inferenceMs,
        feature_ms: w.featureMs,
        model_ms: w.modelMs,
        top_bands: w.topBands,
      })),
    },
    layer2_prosody: latestWin
      ? {
          prosody_risk: latestWin.prosodyRisk,
          notes: latestWin.prosodyNotes,
          summary: latestWin.prosodySummary,
          metrics: latestWin.prosodyMetrics,
        }
      : null,
    layer3_challenge_response: state.lastChallengeResult
      ? { executed: true, ...state.lastChallengeResult }
      : { executed: false },
    saliency_preview: state.lastHeatmapPayload
      ? {
          bands: state.lastHeatmapPayload.bandLabels || [],
          matrix: state.lastHeatmapPayload.heatmap || [],
        }
      : null,
  };
}

function syncReportToStorage() {
  if (state.rawWindows.length === 0) return;
  try {
    const report = buildForensicReport();
    sessionStorage.setItem("veritas-latest-report", JSON.stringify(report));
  } catch (e) {
    // Ignore storage quota / privacy mode errors
  }
}

async function exportForensicReport() {
  if (state.rawWindows.length === 0) return;
  syncReportToStorage();
  const report = buildForensicReport();
  try {
    report.timeline_png_b64 = els.timelineCanvas.toDataURL("image/png");
    report.heatmap_png_b64 = els.heatmapCanvas.toDataURL("image/png");
  } catch (e) {
    // Ignore canvas snapshot error if unavailable
  }

  const prevLabel = els.btnExportReport.textContent;
  els.btnExportReport.disabled = true;
  els.btnExportReport.textContent = "Generating PDF...";
  try {
    const res = await fetch("/api/export-report-pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(report),
    });
    if (!res.ok) {
      throw new Error(`PDF export failed (${res.status})`);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `veritas_forensic_report_${makeTimestampTag()}.pdf`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    alert(`Could not export PDF report: ${err.message || err}`);
  } finally {
    els.btnExportReport.textContent = prevLabel;
    els.btnExportReport.disabled = state.rawWindows.length === 0;
  }
}

async function copyForensicSummary() {
  if (state.rawWindows.length === 0) return;
  const r = buildForensicReport();
  const l2 = r.layer2_prosody;
  const l3 = r.layer3_challenge_response;
  const lines = [
    `VERITAS Voice Authentication Summary`,
    `Verdict: ${r.verdict.final_verdict} (Overall Risk: ${(r.verdict.overall_risk_score * 100).toFixed(1)}% | Trimmed LLR: ${
      r.verdict.trimmed_mean_llr
    }, T=${state.calibratedTemperature.toFixed(2)})`,
    `Source: ${r.session_metadata.input_source} | Duration: ${r.session_metadata.duration_sec}s | Channel: ${
      r.session_metadata.telephony_filter_enabled ? "Telephony (300-3400 Hz)" : "Wideband (0-8 kHz)"
    }`,
    `Model: ${r.session_metadata.model_artifact} | Avg Latency: ${r.layer1_acoustic.avg_inference_ms} ms/window (${
      r.verdict.active_voiced_windows
    } active, ${r.verdict.silence_windows_gated} silence gated)`,
    `Calibration: Threshold=${r.session_metadata.calibration.spoof_alert_threshold.toFixed(2)}, EMA=${
      r.session_metadata.calibration.ema_smoothing_window
    }, Tandem=${r.verdict.tandem_rejected}`,
    l2
      ? `Layer 2 Prosody: ${(l2.prosody_risk * 100).toFixed(1)}% (${l2.summary || "n/a"}, F0=${
          l2.metrics.f0_mean_hz ?? 0
        }±${l2.metrics.f0_std_hz ?? 0} Hz)`
      : `Layer 2 Prosody: n/a`,
    l3.executed
      ? `Layer 3 Challenge: ${l3.verified ? "PASSED" : "FAILED"} (${Math.round((l3.confidence || 0) * 100)}%, phrase="${
          l3.phrase
        }", notes=${l3.notes})`
      : `Layer 3 Challenge: Not executed`,
  ];
  const text = lines.join("\n");

  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
  }

  els.copyToast.hidden = false;
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    els.copyToast.hidden = true;
  }, 2200);
}

// --- Layer 3 Challenge-Response ---
async function issueChallenge() {
  const res = await fetch("/challenge/issue", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ttl_seconds: 120 }),
  });
  const data = await res.json();
  state.activeChallengeId = data.challenge_id;
  state.activeChallengePhrase = data.phrase;
  state.challengeExpiresAt = data.expires_at;
  els.challengePhrase.textContent = `"${data.phrase}"`;
  els.l3Badge.className = "status-badge elevated_risk";
  els.l3Badge.textContent = "Pending";
  els.btnVerifyMic.disabled = false;
  els.l3AudioPlayer.hidden = true;
  els.l3Result.textContent = "Awaiting voice response";
  els.l3Notes.textContent = "—";

  if (state.challengeTimer) clearInterval(state.challengeTimer);
  state.challengeTimer = setInterval(() => {
    const rem = Math.max(0, Math.round(state.challengeExpiresAt - Date.now() / 1000));
    els.challengeMeta.textContent = rem > 0 ? `Expires in ${rem}s` : "Expired";
    if (rem <= 0) clearInterval(state.challengeTimer);
  }, 500);
}

async function recordAndVerifyChallenge() {
  if (!state.activeChallengeId) return;
  if (state.micActive) stopMic();

  els.btnVerifyMic.disabled = true;
  els.l3Result.textContent = "Recording...";

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(stream);
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    const zeroGain = audioCtx.createGain();
    zeroGain.gain.value = 0;
    const captured = [];

    processor.onaudioprocess = (ev) => {
      const ds = downsampleFloat32(ev.inputBuffer.getChannelData(0), audioCtx.sampleRate, SAMPLE_RATE);
      for (let i = 0; i < ds.length && captured.length < MAX_CAPTURE_SAMPLES; i++) {
        captured.push(ds[i]);
      }
      updateLevelMeter(ds);
    };
    source.connect(processor);
    processor.connect(zeroGain);
    zeroGain.connect(audioCtx.destination);

    await new Promise((r) => setTimeout(r, 3500));
    processor.disconnect();
    zeroGain.disconnect();
    audioCtx.close().catch(() => {});
    stream.getTracks().forEach((t) => t.stop());
    updateLevelMeter(null);

    const capturedSamples = new Float32Array(captured);
    const wavBlob = encodeWavBlob(capturedSamples, SAMPLE_RATE);
    if (state.l3RecordedUrl) URL.revokeObjectURL(state.l3RecordedUrl);
    state.l3RecordedUrl = URL.createObjectURL(wavBlob);
    els.l3AudioPlayer.src = state.l3RecordedUrl;
    els.l3AudioPlayer.hidden = false;

    state.lastRecordedSamples = capturedSamples;
    state.activeDemoFilename = null;
    state.recordedDurationSec = capturedSamples.length / SAMPLE_RATE;
    els.telemetryDuration.textContent = formatDuration(state.recordedDurationSec);
    drawFullClipWaveform(capturedSamples);
    loadWaveformAndPlayer(
      state.l3RecordedUrl,
      "Challenge Recording",
      "",
      "Challenge Recording",
      false,
      `veritas_challenge_${makeTimestampTag()}.wav`
    );

    const pcmB64 = float32ToPcm16Base64(capturedSamples);
    const res = await fetch("/challenge/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        challenge_id: state.activeChallengeId,
        audio_b64: pcmB64,
        sample_rate: SAMPLE_RATE,
        telephony: els.toggleTelephony.checked,
      }),
    });
    const out = await res.json();
    state.lastChallengeResult = out;
    els.l3Badge.className = `status-badge ${out.verified ? "verified" : "failed"}`;
    els.l3Badge.textContent = out.verified ? "Verified" : out.tandem_rejected ? "Tandem Rejected" : "Failed";
    els.l3Result.textContent = out.verified ? "Passed" : "Rejected";
    els.l3Notes.textContent = `${Math.round((out.confidence || 0) * 100)}%`;
    if (state.rawWindows.length > 0) {
      recomputeCalibrationViews();
    }
  } catch (err) {
    els.l3Badge.className = "status-badge failed";
    els.l3Badge.textContent = "Mic Error";
    els.l3Result.textContent = "Microphone unavailable";
    els.l3Notes.textContent = String(err.message || err);
  } finally {
    els.btnVerifyMic.disabled = false;
  }
}

// --- Event Wiring ---
els.btnMic.addEventListener("click", async () => {
  if (state.micActive) {
    stopMic();
  } else {
    try {
      await startMic();
    } catch (err) {
      alert("Could not start microphone: " + (err.message || err));
      stopMic();
    }
  }
});

els.btnPlayPause.addEventListener("click", togglePlayPause);
els.btnReanalyze.addEventListener("click", reanalyzeRecordedClip);
els.btnExportReport.addEventListener("click", exportForensicReport);
if (els.btnOpenReport) {
  els.btnOpenReport.addEventListener("click", () => syncReportToStorage());
}
els.btnCopySummary.addEventListener("click", copyForensicSummary);

els.btnReset.addEventListener("click", async () => {
  if (state.micActive) stopMic();
  clearUploadError();
  clearSessionState();
  try {
    const ws = await ensureWebSocket();
    ws.send(JSON.stringify({ type: "reset_session" }));
  } catch (e) {
    // Local UI state already reset
  }
});

els.toggleTelephony.addEventListener("change", () => {
  els.metaChannel.textContent = els.toggleTelephony.checked
    ? "Telephony (300–3400 Hz)"
    : "Wideband (0–8 kHz)";
});

els.sliderThreshold.addEventListener("input", () => {
  state.thresholdUserAdjusted = true;
  state.spoofThreshold = Number(els.sliderThreshold.value);
  recomputeCalibrationViews();
});

els.sliderSmoothing.addEventListener("input", () => {
  state.smoothingWindow = Number(els.sliderSmoothing.value);
  recomputeCalibrationViews();
});

els.btnResetCalibration.addEventListener("click", () => {
  state.thresholdUserAdjusted = false;
  state.spoofThreshold = state.defaultThreshold;
  state.smoothingWindow = DEFAULT_SMOOTHING;
  els.sliderThreshold.value = String(Number(state.defaultThreshold.toFixed(3)));
  els.sliderSmoothing.value = String(DEFAULT_SMOOTHING);
  recomputeCalibrationViews();
});

els.btnUploadFile.addEventListener("click", () => els.fileUploadInput.click());
els.fileUploadInput.addEventListener("change", (ev) => {
  const file = ev.target.files && ev.target.files[0];
  if (file) handleUploadedFile(file);
  els.fileUploadInput.value = "";
});

["dragenter", "dragover"].forEach((evtName) => {
  els.uploadDropzone.addEventListener(evtName, (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    els.uploadDropzone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach((evtName) => {
  els.uploadDropzone.addEventListener(evtName, (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    els.uploadDropzone.classList.remove("drag-over");
  });
});

els.uploadDropzone.addEventListener("drop", (ev) => {
  const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
  if (file) handleUploadedFile(file);
});

els.btnIssueChallenge.addEventListener("click", issueChallenge);
els.btnVerifyMic.addEventListener("click", recordAndVerifyChallenge);

// Verdict Feedback & Pattern Memory Wiring
if (els.btnFeedbackAccurate) {
  els.btnFeedbackAccurate.addEventListener("click", () => submitVerdictFeedback({ accurate: true }));
}
if (els.btnFeedbackMissed) {
  els.btnFeedbackMissed.addEventListener("click", () => {
    if (els.feedbackDetailPanel) els.feedbackDetailPanel.hidden = false;
    updateFeedbackSubmitState();
  });
}
if (els.btnFeedbackCancel) {
  els.btnFeedbackCancel.addEventListener("click", () => {
    if (els.feedbackDetailPanel) els.feedbackDetailPanel.hidden = true;
  });
}
if (els.btnActualReal) {
  els.btnActualReal.addEventListener("click", () => {
    state.selectedActualLabel = "real";
    els.btnActualReal.classList.add("is-selected");
    if (els.btnActualSpoof) els.btnActualSpoof.classList.remove("is-selected");
    updateFeedbackSubmitState();
  });
}
if (els.btnActualSpoof) {
  els.btnActualSpoof.addEventListener("click", () => {
    state.selectedActualLabel = "spoof";
    els.btnActualSpoof.classList.add("is-selected");
    if (els.btnActualReal) els.btnActualReal.classList.remove("is-selected");
    updateFeedbackSubmitState();
  });
}
if (els.feedbackConsent) {
  els.feedbackConsent.addEventListener("change", updateFeedbackSubmitState);
}
if (els.btnFeedbackSubmit) {
  els.btnFeedbackSubmit.addEventListener("click", () => submitVerdictFeedback({ accurate: false }));
}

document.addEventListener("keydown", (ev) => {
  if (ev.code !== "Space") return;
  const tag = (ev.target && ev.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "BUTTON" || tag === "A" || tag === "SUMMARY") return;
  if (!state.hasAudioLoaded || state.micActive) return;
  ev.preventDefault();
  togglePlayPause();
});

// Theme Toggle & Thresholds Header Drawer Wiring
if (els.themeToggleBtn) {
  els.themeToggleBtn.addEventListener("click", () => {
    const nextTheme = isDarkTheme() ? "light" : "dark";
    applyTheme(nextTheme, true);
  });
}

if (els.btnThresholdsToggle && els.calibrationDrawer) {
  els.btnThresholdsToggle.addEventListener("click", () => {
    const nextOpen = !els.calibrationDrawer.open;
    els.calibrationDrawer.open = nextOpen;
    els.btnThresholdsToggle.setAttribute("aria-expanded", String(nextOpen));
    if (nextOpen) {
      els.calibrationDrawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });
  els.calibrationDrawer.addEventListener("toggle", () => {
    els.btnThresholdsToggle.setAttribute("aria-expanded", String(els.calibrationDrawer.open));
  });
}

// Initial render + connection lifecycle listeners
window.addEventListener("online", () => fetchHealth({ background: true }));
window.addEventListener("focus", () => {
  if (!state.healthReady) fetchHealth({ background: true });
});
applyTheme(isDarkTheme() ? "dark" : "light", false);
clearSessionState();
recomputeCalibrationViews();
fetchHealth();
