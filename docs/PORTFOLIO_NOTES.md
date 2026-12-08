# VERITAS — Portfolio, Resume & Demo Notes

## Resume Bullet Points (Grounded & Verifiable)

- Built **VERITAS**, a local real-time voice cloning detection prototype combining a **FastAPI + WebSocket** streaming backend with a Web Audio API dashboard for live microphone and sample replay scoring.
- Implemented a **2.0 s sliding-window (1.0 s hop)** acoustic and phase feature pipeline (`16 kHz` mono) extracting stacked **LFCC**, **CQCC**, and **Modified Group Delay (MGDCC)** representations alongside an optional **300–3400 Hz Butterworth telephony filter** for narrowband simulation.
- Trained a compact PyTorch **LCNN-ResNet** classifier with embedded feature standardization and exported it to **INT8 ONNX** (`onnxruntime`), achieving **~4–5 ms** CPU model inference and **~80 ms** average end-to-end window scoring (`feature extraction + inference`).
- Designed a **3-layer verification architecture** pairing acoustic/phase spoof scoring (Layer 1) with stateful rolling **$F_0$ / rhythm prosody tracking** (Layer 2), **ephemeral challenge-response verification** (Layer 3), and **Grad-CAM / spectral-band saliency heatmaps**.

---

## LinkedIn Post Draft

> I built **VERITAS**, a local-first prototype for real-time voice cloning & synthetic speech detection.
>
> Most deepfake audio demos only run offline on whole files. I wanted to explore what a multi-layer streaming verifier looks like when constrained to **local CPU inference** and **narrowband telephony simulation (300–3400 Hz)**:
>
> 1. **Layer 1 (Acoustic & Phase Artifacts):** 2-second sliding windows (1s hop) extracting LFCC, CQCC, and Modified Group Delay phase features, scored by a compact LCNN-ResNet quantized to INT8 ONNX (~4–5 ms model inference, ~80 ms total window latency on CPU).
> 2. **Layer 2 (Prosody Consistency):** Rolling pitch ($F_0$) contour variance, energy modulation, and pause regularity tracking across consecutive windows.
> 3. **Layer 3 (Active Challenge-Response):** Time-bounded spoken phrase verification with local ASR support and an acoustic-cadence fallback.
> 4. **Explainability:** A bright browser dashboard rendering live waveforms, scrolling risk scores, and time-frequency saliency heatmaps showing which frequency bands drive the score (and how 300–3400 Hz telephony filtering removes high-frequency cues).
>
> Scope note: This is a local WebSocket & browser Web Audio prototype (not carrier-level PSTN interception), and the repo includes a synthetic smoke-test generator plus an ASVspoof-compatible training script so anyone can train and benchmark on real datasets.
>
> Feedback and dataset benchmark ideas welcome!

---

## 30–45 Second Screen-Recording Demo Checklist

- **0:00–0:05 — Setup & Health Check**: Start with `python run_demo.py`, open `http://127.0.0.1:8000`, confirm the green `Backend OK • onnx_int8 (grad_cam)` pill in the top-right.
- **0:05–0:15 — Live Speech or Genuine Baseline**: Click **Start Live Microphone** (speak naturally for 3–4 seconds) or click **Play Genuine Sample**; highlight `Trusted` verdict, low risk score on the timeline, `normal_variation` in Layer 2, and wideband heatmap attribution.
- **0:15–0:25 — Synthetic Attack Replay**: Click **Play Synthetic Attack Sample**; show the risk timeline jumping into `High Risk`, Layer 1 flagging `Synthetic` (`<100 ms`), Layer 2 noting `flat_pitch_contour` / `mechanical_pause_regularity`, and the saliency heatmap shifting.
- **0:25–0:35 — Telephony Channel Toggle**: Enable **Telephony Channel (300–3400 Hz)** and replay the sample again; point out how bands outside `300–3400 Hz` are masked in the heatmap and attribution shifts into the mid-formant passband.
- **0:35–0:45 — Layer 3 Challenge-Response**: Click **Issue Challenge**, read the generated phrase aloud using **Record & Verify (3.5s)**, and show the verification result & confidence update.
