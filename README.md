# VERITAS — Voice Examination & Real-time Integrity Tracking for Audio Spoofing

**VERITAS** (**Voice Examination & Real-time Integrity Tracking for Audio Spoofing**) is an audio authenticity and voice-cloning detection prototype built around a quantized **INT8 ONNX** `LCNNResNet` acoustic/phase classifier with temperature calibration, wrapped in a **FastAPI** backend and web console.

- **Live Demo:** https://veritas-ho2w.onrender.com *(hosted on Render; free-tier instances may take ~30–60s on cold wake-up)*
- **Forensic Report View:** https://veritas-ho2w.onrender.com/report

It scores audio over `16 kHz` sliding windows (with silence gating, trimmed-mean LLR aggregation, EMA smoothing, and a high-confidence tandem gate), tracks rolling prosody cues, supports interactive spoken challenge-response prompts, and exports structured forensic JSON and PDF reports.

---

## Key Capabilities

- **Acoustic & Phase Spoof Detection (Layer 1 — `ml/extract_features.py`, `ml/inference.py`)**
  Extracts `2.0s` sliding windows (`0.5s` hop in live/clip evaluation, `16 kHz` mono) stacking **LFCC**, **CQCC**, and **Modified Group Delay Cepstral Coefficients (MGDCC)** into `(198, 60)` feature maps scored by `ml/artifacts/veritas_model_int8.onnx` with temperature scaling (`T = 0.9399`) and calibrated threshold (`tau = 0.511558`) from `ml/artifacts/calibration.json`.
- **3-Tier Session Aggregation & Tandem Gate (`backend/app.py`)**
  Applies an RMS active-speech gate (`>= 0.008`), computes a `20%` trimmed-mean log-likelihood ratio (`LLR`) and 3-window EMA across active windows, classifies sessions into `GENUINE` (`< 0.387`), `SUSPICIOUS` (`0.387–0.512`), or `SYNTHETIC_SPOOF` (`>= 0.512`), and enforces a tandem override only on high-confidence spoof detections (`P_spoof >= 0.88` or `2` consecutive windows `>= 0.78`).
- **Prosody & Active Challenge-Response (`ml/prosody.py`, `ml/challenge.py`)**
  Tracks rolling pitch (`F0`), syllable rate, energy CV, and pause regularity (`Layer 2`), alongside single-use TTL spoken passphrase challenges (`Layer 3`) with optional local ASR and energy/cadence fallback.
- **Forensic Console, Print View & PDF Export (`frontend/`, `backend/report_pdf.py`)**
  Provides a synchronized waveform + risk score timeline UI (`/`), frequency-band saliency attribution (`ml/explain.py`), optional `300–3400 Hz` telephony simulation, a print-ready forensic report view (`/report`), and downloadable PDF export (`POST /api/export-report-pdf`).
- **Runtime Hardening (`backend/security.py`)**
  Enforces sandboxed path/symlink resolution, upload size (`15 MB`) and audio duration (`120s`) limits, audio container magic-byte and decode validation, ephemeral temp cleanup with TTL sweeps, sliding-window rate limiting (`429`), restrictive CORS, HTTP security headers, error masking, and HTML/filename sanitization.

---

## Project Structure

```text
veritas-voice-auth/
├── backend/
│   ├── app.py                  # FastAPI + WebSocket server, session aggregation, REST endpoints
│   ├── report_pdf.py           # Print-ready A4 forensic PDF report generator (fpdf2)
│   ├── security.py             # Sandboxed path guard, upload gatekeeper, rate limiter, sanitization
│   └── test_stream.py          # Standalone WebSocket streaming sanity check
├── frontend/
│   ├── index.html              # Live voice authentication console UI
│   ├── app.js / styles.css     # Synchronized waveform/timeline canvases, playback, WS streaming
│   └── report.html / report.js / report.css   # Print-ready forensic report view
├── ml/
│   ├── artifacts/
│   │   ├── veritas_model_int8.onnx   # Quantized INT8 ONNX classifier (1.16 MB)
│   │   ├── calibration.json          # Calibrated temperature & operating threshold
│   │   └── evaluation_report.json    # Validation & held-out test metrics summary
│   ├── challenge.py            # Ephemeral challenge-response manager
│   ├── evaluate_samples.py     # Directory batch evaluator (--telephony, --threshold)
│   ├── explain.py              # Grad-CAM (if PT checkpoint present) & spectral-band fallback
│   ├── export_onnx.py          # PyTorch -> FP32 ONNX -> INT8 ONNX export & parity check
│   ├── extract_features.py     # LFCC + CQCC + Modified Group Delay extraction & telephony filter
│   ├── generate_test_sample.py # Synthetic human-like vs. synthetic-like 4s WAV baseline generator
│   ├── inference.py            # ONNX Runtime inference wrapper & temperature scaling
│   ├── model.py                # Compact LCNN-ResNet architecture
│   ├── prepare_real_samples.py # Local sample validation & optional TTS/mic clip helper
│   ├── prosody.py              # Stateful Layer 2 pitch/energy/pause tracker
│   ├── stress_test.py          # Clean / telephony / 15 dB AWGN cross-condition stress runner
│   ├── train_and_export.py     # Baseline & synthetic-smoke-test training/export entrypoint
│   └── VERITAS_Colab_Train.ipynb
├── scripts/
│   ├── prepare_dataset.py      # Dataset cleaning, grouped splitting, ASVspoof key parsing
│   └── train_model.py          # Full dataset training, temperature/EER calibration & ONNX export
├── tests/
│   ├── test_pipeline.py        # Feature extraction, inference, prosody, challenge & API tests
│   ├── test_backend_integration.py  # Production INT8 ONNX + calibration alignment tests
│   ├── test_prepare_dataset.py # Dataset split/label/leakage unit tests
│   ├── test_security.py        # Path traversal, upload validation, rate limit & XSS tests
│   └── test_train_model.py     # End-to-end training & leakage tests
├── docs/                       # Architecture notes & pre-publish checklist
├── samples/                    # Gitignored audio clips directory (.gitkeep retained)
├── requirements.txt
├── run_demo.py                 # Self-check + server launcher
├── LICENSE                     # MIT License
└── README.md
```

---

## Quickstart Setup

### 1. Create Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Note: Running PyTorch training scripts, Grad-CAM explainability, or the full `pytest` suite also requires `torch`, `pytest`, `requests`, and `scikit-learn` in the environment.)*

### 2. Generate Synthetic Baseline Samples & Run the Web Server

Raw `.wav` / `.mp3` files are excluded from Git tracking. Generate the built-in `4.0s` baseline clips (`samples/sample_human_like.wav` and `samples/sample_synthetic_like.wav`) before testing sample replay:

```bash
python ml/generate_test_sample.py
```

Start the FastAPI backend with Uvicorn:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Or run the self-check and launcher:

```bash
python run_demo.py --check-only
python run_demo.py
```

Open:
- **Live Console:** `http://127.0.0.1:8000`
- **Forensic Report View:** `http://127.0.0.1:8000/report`

### 3. Run the Test Suite

```bash
python -m pytest -v
```

### 4. Run Batch Evaluation & Stress Tests

Evaluate a directory of `.wav` / `.flac` clips (defaults to `samples/`):

```bash
python ml/evaluate_samples.py --input-dir samples
python ml/evaluate_samples.py --input-dir samples --telephony --threshold 0.512
python ml/stress_test.py --input-dir samples
```

*(To train your own checkpoint from a dataset manifest, see `scripts/prepare_dataset.py` and `scripts/train_model.py`.)*

---

## Current Evaluation Benchmarks

Reported metrics from `ml/artifacts/evaluation_report.json` (`16 kHz` balanced training run; `12,000` train / `2,000` val / `2,000` held-out test clips, `1,000` genuine and `1,000` synthetic spoof per evaluation split):

| Evaluation Split / Mode | Threshold (`tau`) | Accuracy | FPR | FNR | EER | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (`FP32` calibrated) | `0.5116` | `85.90%` | `14.1%` | `14.1%` | `14.1%` | `0.9431` |
| Validation (`INT8 ONNX` calibrated) | `0.5116` | `85.95%` | `13.9%` | `14.2%` | `14.0%` | `0.9431` |
| Held-Out Test (default `0.50`) | `0.5000` | `88.30%` | `9.3%` | `14.1%` | `11.9%` | `0.9537` |
| Held-Out Test (calibrated `tau`) | `0.5116` | `88.15%` | `9.1%` | `14.6%` | `11.9%` | `0.9537` |

- **Temperature Scaling & Cutoffs:** `T = 0.9399`, operating threshold `tau = 0.511558` (`0.512`), calibrated genuine boundary `< 0.387`.
- **ONNX CPU Model Latency (`cpu_benchmark`, 25 runs):** `4.02 ms` average per `(198, 60)` window for `veritas_model_int8.onnx` (`1,156.9 KB`, `100.0%` label agreement with FP32 across `128` verified windows). End-to-end per-window latency including LFCC/CQCC/Modified Group Delay extraction is higher (typically several tens of milliseconds per `2.0s` window on CPU).

---

## Honest Prototype Limitations

- **Local Web Prototype (Not Telephony Carrier Interception):** Audio enters via browser microphone capture (`getUserMedia`), uploaded audio files, or local WebSocket streaming (`ws://127.0.0.1:8000/ws/stream`), not PSTN/SIP carrier taps.
- **Windowing & Calibration Sensitivity:** Scoring uses `2.0s` windows (`0.5s` hop, RMS silence gate `>= 0.008`), `20%` trimmed-mean LLR, and 3-window EMA. Very short clips (< `2.0s`), heavy room noise, aggressive compression, or unseen modern TTS/voice-conversion engines can fall into the borderline `0.387–0.512` (`SUSPICIOUS`) band or produce false positives/negatives (~`9.1%` FPR / `14.6%` FNR on the held-out split).
- **Telephony Band-Limiting Trade-Off:** Enabling the `300–3400 Hz` bandpass mode removes high-frequency vocoder artifacts above `3.4 kHz`, reducing available acoustic cues in upper bands.
- **Explainability Fallback Without `.pt` Weights:** When `veritas_lcnn_resnet.pt` is not present locally (only `veritas_model_int8.onnx` is tracked in Git), `ml/explain.py` automatically falls back to spectral-phase deviation band attribution instead of PyTorch Grad-CAM.
- **Layer 3 ASR Dependency:** Active challenge-response uses local Whisper (`faster-whisper` or `openai-whisper`) only if installed; otherwise it falls back deterministically to acoustic energy and cadence heuristics.

---

## License

Released under the [MIT License](LICENSE).
