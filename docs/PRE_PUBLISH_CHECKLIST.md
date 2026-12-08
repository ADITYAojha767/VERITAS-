# VERITAS Pre-Publish Audit & Checklist

Complete these checks before pushing `veritas-voice-auth/` to GitHub or sharing on LinkedIn.

## 1. Repository Hygiene

- [ ] **Virtual environments & caches excluded**: `.gitignore` excludes `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, and `.ipynb_checkpoints/`.
- [ ] **No large datasets or personal recordings committed**: Verify `data/`, large `.wav`/`.flac` corpora (e.g., ASVspoof), and personal `samples/real_mic_test.wav` recordings are not tracked (`git status`).
- [ ] **No secrets or credentials**: Confirm no API keys, tokens, or local machine paths are hardcoded in `.py`, `.js`, or `.md` files.
- [ ] **Artifacts size check**: Verify `ml/artifacts/` contains only the compact prototype checkpoint and ONNX models (`~1.1 MB` each) — or omit binaries and let `run_demo.py` generate them on first run.

## 2. Honest Technical Framing

- [ ] **Local prototype scope**: Clearly state that VERITAS operates over browser Web Audio (`getUserMedia`) and local WebSockets (`ws://127.0.0.1:8000/ws/stream`), **not** carrier-level PSTN/SS7/SIP call interception.
- [ ] **Model & benchmark clarity**:
  - State that default ONNX weights come from the `--synthetic-smoke-test` baseline unless trained on a real dataset via `ml/train_and_export.py --dataset-dir`.
  - Distinguish **CPU model inference latency** (`~4–5 ms` for INT8 ONNX) from **full window pipeline latency** (`~80–100 ms` including LFCC + CQCC + Modified Group Delay extraction).
- [ ] **Telephony band limits**: Note that enabling `300–3400 Hz` narrowband filtering intentionally removes high-frequency vocoder artifacts above `3.4 kHz`, making Layer 2 prosody and Layer 3 challenge-response essential complements.
- [ ] **Challenge-response ASR fallback**: Note that `ChallengeManager` uses optional local ASR (`faster-whisper` / `openai-whisper`) when installed and falls back deterministically to energy/syllable-cadence validation when absent.

## 3. Final Pre-Push Verification Commands

Run all commands inside `veritas-voice-auth/` with `.venv` activated:

```powershell
# 1. Automated unit & integration tests
python tests\test_pipeline.py

# 2. One-command app, route, artifact & WebSocket check
python run_demo.py --check-only

# 3. Sample directory & cross-condition stress evaluation
python ml\evaluate_samples.py --input-dir samples
python ml\evaluate_samples.py --input-dir samples --telephony
python ml\stress_test.py
```

Once every command above passes with exit code `0`, verify `git status` and `git diff` cleanly before committing.
