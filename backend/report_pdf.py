"""Print-ready Forensic PDF report generator for VERITAS verification sessions."""

from __future__ import annotations

import base64
import io
from typing import Any

from fpdf import FPDF

from backend.security import sanitize_display_text, sanitize_filename

PAGE_MARGIN_MM = 12.0
CONTENT_WIDTH_MM = 210.0 - 2.0 * PAGE_MARGIN_MM  # 186 mm on A4 portrait

# Light clinical / forensic palette matching report.css
SLATE_900 = (15, 23, 42)     # #0f172a
SLATE_600 = (71, 85, 105)    # #475569
SLATE_400 = (148, 163, 184)  # #94a3b8
SLATE_200 = (226, 232, 240)  # #e2e8f0
SLATE_50 = (248, 250, 252)   # #f8fafc
WHITE = (255, 255, 255)

SPOOF_FG = (220, 38, 38)     # #dc2626
SPOOF_BG = (254, 242, 242)   # #fef2f2
SPOOF_BD = (254, 202, 202)   # #fecaca

GENUINE_FG = (21, 128, 61)   # #15803d
GENUINE_BG = (240, 253, 244) # #f0fdf4
GENUINE_BD = (187, 247, 208) # #bbf7d0

SUSP_FG = (180, 83, 9)       # #b45309
SUSP_BG = (255, 251, 235)    # #fffbeb
SUSP_BD = (253, 230, 138)    # #fde68a


def _safe_text(val: Any) -> str:
    """Normalize text to control-free, script-free Latin-1 characters without raw LaTeX delimiters."""
    raw = str(val if val is not None else "-")
    cleaned = sanitize_display_text(raw, fallback="-", max_len=2000)
    replacements = {
        "—": "-",
        "–": "-",
        "•": "|",
        "≥": ">=",
        "≤": "<=",
        "τ": "tau",
        "“": '"',
        "”": '"',
        "’": "'",
        "→": "->",
        "×": "x",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _wrap_tokens(pdf: FPDF, text: str, max_w: float, line_h: float) -> list[str]:
    """Wrap text cleanly within max_w, breaking unbroken tokens (long filenames) to prevent clipping."""
    safe = _safe_text(text)
    words = safe.split(" ")
    expanded: list[str] = []
    usable_w = max(8.0, max_w - 2.0)
    for word in words:
        if pdf.get_string_width(word) <= usable_w:
            expanded.append(word)
            continue
        chunk = ""
        for ch in word:
            if chunk and pdf.get_string_width(chunk + ch) > usable_w:
                expanded.append(chunk)
                chunk = ch
            else:
                chunk += ch
        if chunk:
            expanded.append(chunk)
    rejoined = " ".join(expanded)
    lines = pdf.multi_cell(max_w, line_h, rejoined, dry_run=True, output="LINES")
    return lines if lines else [""]


class _VeritasPDF(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", size=7.5)
        self.set_text_color(*SLATE_600)
        self.cell(
            0,
            6,
            f"VERITAS - Vocal Entropy & Real-time Inference Toolkit for Audio Security  |  Page {self.page_no()}",
            align="C",
        )


def _decode_png_bytes(data_url_or_b64: str | None) -> bytes | None:
    if not data_url_or_b64:
        return None
    raw = data_url_or_b64.split(",", 1)[-1].strip()
    if not raw:
        return None
    try:
        decoded = base64.b64decode(raw)
        if decoded.startswith(b"\x89PNG"):
            return decoded
    except Exception:
        return None
    return None


def _ensure_space(pdf: FPDF, height_mm: float) -> None:
    if pdf.get_y() + height_mm > pdf.page_break_trigger:
        pdf.add_page()


def _section_heading(pdf: FPDF, title: str, right_badge: str | None = None) -> None:
    _ensure_space(pdf, 14)
    y = pdf.get_y()
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(*SLATE_900)
    pdf.cell(120, 6.5, _safe_text(title))
    if right_badge:
        pdf.set_font("Courier", size=8)
        pdf.set_text_color(*SLATE_600)
        pdf.cell(CONTENT_WIDTH_MM - 120, 6.5, _safe_text(right_badge), align="R")
    pdf.set_xy(PAGE_MARGIN_MM, y + 7.0)
    pdf.set_draw_color(*SLATE_200)
    pdf.set_line_width(0.35)
    pdf.line(PAGE_MARGIN_MM, pdf.get_y(), PAGE_MARGIN_MM + CONTENT_WIDTH_MM, pdf.get_y())
    pdf.ln(2.5)


def _draw_l1_table_header(pdf: FPDF, cols: list[tuple[str, float, str]]) -> None:
    pdf.set_fill_color(*SLATE_50)
    pdf.set_draw_color(*SLATE_200)
    pdf.set_text_color(*SLATE_600)
    pdf.set_font("Helvetica", "B", 7.5)
    for title, width, align in cols:
        pdf.cell(width, 6.2, _safe_text(title), border=1, fill=True, align=align)
    pdf.ln()


def build_forensic_pdf_bytes(report: dict[str, Any]) -> bytes:
    """Render an executive-grade light clinical forensic PDF from the session JSON report."""
    pdf = _VeritasPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(PAGE_MARGIN_MM, PAGE_MARGIN_MM, PAGE_MARGIN_MM)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    meta = report.get("session_metadata", {})
    cal = meta.get("calibration", {})
    verdict = report.get("verdict", {})
    l1 = report.get("layer1_acoustic", {})
    l2 = report.get("layer2_prosody")
    l3 = report.get("layer3_challenge_response", {})

    # 1. Top Header Bar
    hdr_y = pdf.get_y()
    left_w = 88.0
    right_w = CONTENT_WIDTH_MM - left_w - 4.0

    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*SLATE_900)
    pdf.set_xy(PAGE_MARGIN_MM, hdr_y)
    pdf.cell(left_w, 6.5, "VERITAS")
    pdf.set_xy(PAGE_MARGIN_MM, hdr_y + 6.5)
    pdf.set_font("Helvetica", size=9.5)
    pdf.set_text_color(*SLATE_600)
    pdf.cell(left_w, 5.0, "Forensic Voice Authentication Report")

    # Right header box with wrapped filename/timestamp (zero clipping)
    safe_source = sanitize_filename(meta.get("input_source"), fallback="-")
    safe_model = sanitize_filename(meta.get("model_artifact"), fallback="veritas_model_int8.onnx")
    safe_backend = sanitize_display_text(meta.get("backend"), fallback="onnx_int8", max_len=64)
    hdr_meta_lines = [
        f"Generated: {_safe_text(meta.get('generated_at_iso', '-'))}",
        f"Source:    {_safe_text(safe_source)}",
        f"Audio:     {meta.get('duration_sec', 0)}s | {meta.get('sample_rate', 16000)} Hz (native {meta.get('native_sample_rate', 16000)} Hz)",
        f"Model:     {_safe_text(safe_model)} ({_safe_text(safe_backend)})",
    ]
    pdf.set_font("Courier", size=7.5)
    wrapped_hdr: list[str] = []
    for item in hdr_meta_lines:
        wrapped_hdr.extend(_wrap_tokens(pdf, item, right_w - 5.0, 3.8))
    hdr_box_h = max(16.0, 4.0 + len(wrapped_hdr) * 3.8)

    rx = PAGE_MARGIN_MM + left_w + 4.0
    pdf.set_fill_color(*SLATE_50)
    pdf.set_draw_color(*SLATE_200)
    pdf.set_line_width(0.35)
    pdf.rect(rx, hdr_y, right_w, hdr_box_h, style="DF")
    pdf.set_text_color(*SLATE_900)
    cur_y = hdr_y + 2.2
    for line in wrapped_hdr:
        pdf.set_xy(rx + 2.5, cur_y)
        pdf.cell(right_w - 5.0, 3.8, line)
        cur_y += 3.8

    pdf.set_xy(PAGE_MARGIN_MM, hdr_y + max(13.0, hdr_box_h) + 3.5)
    pdf.set_draw_color(*SLATE_200)
    pdf.line(PAGE_MARGIN_MM, pdf.get_y(), PAGE_MARGIN_MM + CONTENT_WIDTH_MM, pdf.get_y())
    pdf.ln(3.5)

    # 2. Executive Verdict Card + 4-Column KPI Strip
    final_verdict = str(verdict.get("final_verdict", "UNKNOWN")).upper()
    overall_pct = float(verdict.get("overall_risk_score", 0.0)) * 100.0
    if final_verdict == "GENUINE":
        v_fg, v_bg, v_bd = GENUINE_FG, GENUINE_BG, GENUINE_BD
        v_label = "GENUINE"
    elif final_verdict == "SUSPICIOUS":
        v_fg, v_bg, v_bd = SUSP_FG, SUSP_BG, SUSP_BD
        v_label = "SUSPICIOUS"
    else:
        v_fg, v_bg, v_bd = SPOOF_FG, SPOOF_BG, SPOOF_BD
        v_label = final_verdict.replace("_", " ")

    card_y = pdf.get_y()
    banner_h = 15.0
    kpi_h = 12.5
    pdf.set_fill_color(*v_bg)
    pdf.set_draw_color(*v_bd)
    pdf.set_line_width(0.45)
    pdf.rect(PAGE_MARGIN_MM, card_y, CONTENT_WIDTH_MM, banner_h, style="DF")

    pdf.set_xy(PAGE_MARGIN_MM + 4.0, card_y + 2.0)
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_text_color(*SLATE_600)
    pdf.cell(100, 3.5, "FINAL FORENSIC VERDICT")
    pdf.set_xy(PAGE_MARGIN_MM + 4.0, card_y + 6.2)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*v_fg)
    pdf.cell(110, 6.5, _safe_text(v_label))

    pdf.set_xy(PAGE_MARGIN_MM + CONTENT_WIDTH_MM - 58.0, card_y + 2.0)
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_text_color(*SLATE_600)
    pdf.cell(54.0, 3.5, "OVERALL RISK SCORE", align="R")
    pdf.set_xy(PAGE_MARGIN_MM + CONTENT_WIDTH_MM - 58.0, card_y + 6.0)
    pdf.set_font("Courier", "B", 14)
    pdf.set_text_color(*v_fg)
    pdf.cell(54.0, 7.0, f"{overall_pct:.1f}%", align="R")

    # 4-Column KPI strip below verdict banner
    kpi_y = card_y + banner_h
    kpi_w = CONTENT_WIDTH_MM / 4.0
    temp_val = float(cal.get("temperature", 0.9399))
    kpis = [
        (f"TRIMMED MEAN LLR (T={temp_val:.2f})", f"{float(verdict.get('trimmed_mean_llr', 0.0)):+.2f}"),
        ("TRIMMED P_SPOOF", f"{float(verdict.get('trimmed_p_spoof', 0.0)) * 100.0:.1f}%"),
        ("ACTIVE / GATED WINDOWS", f"{verdict.get('active_voiced_windows', 0)} active / {verdict.get('silence_windows_gated', 0)} gated"),
        ("TANDEM REJECTED", "YES (Triggered)" if verdict.get("tandem_rejected") else "No"),
    ]
    pdf.set_draw_color(*SLATE_200)
    pdf.set_line_width(0.3)
    for idx, (lbl, val) in enumerate(kpis):
        kx = PAGE_MARGIN_MM + idx * kpi_w
        pdf.set_fill_color(*WHITE)
        pdf.rect(kx, kpi_y, kpi_w, kpi_h, style="DF")
        pdf.set_xy(kx + 2.5, kpi_y + 2.0)
        pdf.set_font("Helvetica", "B", 6.5)
        pdf.set_text_color(*SLATE_600)
        pdf.cell(kpi_w - 5.0, 3.2, _safe_text(lbl))
        pdf.set_xy(kx + 2.5, kpi_y + 6.0)
        pdf.set_font("Courier", "B", 8.5)
        pdf.set_text_color(*SLATE_900)
        pdf.cell(kpi_w - 5.0, 4.5, _safe_text(val))

    pdf.set_xy(PAGE_MARGIN_MM, kpi_y + kpi_h + 5.0)

    # 3. Section 1: Session Metadata & Calibration Parameters (wrapped 2-column grid, zero clipping)
    _section_heading(
        pdf,
        "1. Session Metadata & Calibration Parameters",
        f"T={temp_val:.4f} | RMS >= {cal.get('silence_rms_threshold', 0.008)}",
    )
    thr_val = float(cal.get("spoof_alert_threshold", 0.511558))
    gen_cut = max(0.30, round(thr_val - 0.125, 3))
    meta_items = [
        ("Input Source", safe_source),
        ("Acoustic Band", "Telephony (300-3400 Hz)" if meta.get("telephony_filter_enabled") else "Wideband (0-8000 Hz)"),
        ("Duration / Rate", f"{meta.get('duration_sec', 0)}s @ {meta.get('sample_rate', 16000)} Hz (native {meta.get('native_sample_rate', 16000)} Hz)"),
        ("Window / Hop", f"2.0s window / {meta.get('hop_sec', 0.5)}s hop"),
        ("Model Backend", f"{safe_model} ({safe_backend})"),
        ("Silence Gate", f"RMS >= {cal.get('silence_rms_threshold', 0.008)} (-42 dBFS)"),
        ("Operating Threshold", f"tau={thr_val:.3f} (<{gen_cut:.3f} Genuine) | EMA={cal.get('ema_smoothing_window', 3)}"),
        ("Verdict Engine", f"L1 Trimmed LLR | Tandem >= {cal.get('tandem_l1_reject_threshold', 0.88)} or {cal.get('tandem_consecutive_windows', 2)}x >= {cal.get('tandem_consecutive_threshold', 0.78)}"),
    ]

    col_gap = 4.0
    box_w = (CONTENT_WIDTH_MM - col_gap) / 2.0
    lbl_w = 34.0
    val_w = box_w - lbl_w - 5.0
    line_h = 4.2

    for pair_idx in range(0, len(meta_items), 2):
        pair = meta_items[pair_idx : pair_idx + 2]
        pdf.set_font("Courier", "B", 7.8)
        wrapped_vals = [_wrap_tokens(pdf, val, val_w, line_h) for _k, val in pair]
        row_h = max(7.2, max(len(lines) for lines in wrapped_vals) * line_h + 3.0)
        _ensure_space(pdf, row_h + 2.0)
        ry = pdf.get_y()

        for c_idx, ((k, _v), v_lines) in enumerate(zip(pair, wrapped_vals)):
            bx = PAGE_MARGIN_MM + c_idx * (box_w + col_gap)
            pdf.set_fill_color(*SLATE_50)
            pdf.set_draw_color(*SLATE_200)
            pdf.rect(bx, ry, box_w, row_h, style="DF")

            pdf.set_xy(bx + 2.5, ry + 1.6)
            pdf.set_font("Helvetica", "B", 7.8)
            pdf.set_text_color(*SLATE_600)
            pdf.cell(lbl_w, line_h, _safe_text(k))

            pdf.set_font("Courier", "B", 7.6)
            pdf.set_text_color(*SLATE_900)
            for l_i, l_txt in enumerate(v_lines):
                pdf.set_xy(bx + 2.5 + lbl_w, ry + 1.6 + l_i * line_h)
                pdf.cell(val_w, line_h, l_txt, align="R")
        pdf.set_xy(PAGE_MARGIN_MM, ry + row_h + 2.0)

    pdf.ln(2.5)

    # 4. Section 2: Timeline & Time-Frequency Saliency Visuals
    timeline_png = _decode_png_bytes(report.get("timeline_png_b64"))
    heatmap_png = _decode_png_bytes(report.get("heatmap_png_b64"))
    if timeline_png or heatmap_png:
        _section_heading(pdf, "2. Timeline & Time-Frequency Saliency Visuals", "Trajectory & Spectral Map")
        for caption_title, caption_sub, img_bytes in (
            ("Full-Call Risk Trajectory", f"0.0s to {meta.get('duration_sec', 0)}s  |  Operating threshold tau = {thr_val:.3f}", timeline_png),
            ("Time-Frequency Saliency Heatmap", "Band-level spectral & phase attribution across active 2.0s window", heatmap_png),
        ):
            if not img_bytes:
                continue
            _ensure_space(pdf, 58.0)
            cap_y = pdf.get_y()
            pdf.set_fill_color(*SLATE_50)
            pdf.set_draw_color(*SLATE_200)
            pdf.rect(PAGE_MARGIN_MM, cap_y, CONTENT_WIDTH_MM, 6.5, style="DF")
            pdf.set_xy(PAGE_MARGIN_MM + 3.0, cap_y + 1.2)
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_text_color(*SLATE_900)
            pdf.cell(75, 4.2, _safe_text(caption_title))
            pdf.set_font("Courier", size=7.2)
            pdf.set_text_color(*SLATE_600)
            pdf.cell(CONTENT_WIDTH_MM - 81.0, 4.2, _safe_text(caption_sub), align="R")
            pdf.set_xy(PAGE_MARGIN_MM, cap_y + 7.2)
            pdf.image(io.BytesIO(img_bytes), x=PAGE_MARGIN_MM, w=CONTENT_WIDTH_MM)
            pdf.ln(3.5)

    # 5. Section 3: Layer 1 Acoustic & Phase Window Analysis
    sec_num = 3 if (timeline_png or heatmap_png) else 2
    _section_heading(
        pdf,
        f"{sec_num}. Layer 1 Acoustic & Phase Window Analysis",
        f"Avg Latency: {float(l1.get('avg_inference_ms', 0.0)):.2f} ms",
    )

    cols: list[tuple[str, float, str]] = [
        ("Win", 12.0, "R"),
        ("Time (s)", 25.0, "R"),
        ("RMS", 18.0, "R"),
        ("LLR", 17.0, "R"),
        ("L1 P_spoof", 23.0, "R"),
        ("EMA P_spoof", 24.0, "R"),
        ("Fused", 20.0, "R"),
        ("Label", 26.0, "C"),
        ("Lat (ms)", 21.0, "R"),
    ]
    _draw_l1_table_header(pdf, cols)

    windows = l1.get("windows", [])
    row_h = 5.4
    for r_idx, w in enumerate(windows[:60]):
        if pdf.get_y() + row_h > pdf.page_break_trigger:
            pdf.add_page()
            _draw_l1_table_header(pdf, cols)

        lbl = str(w.get("label", "genuine")).lower()
        is_syn = lbl == "synthetic"
        row_bg = WHITE if r_idx % 2 == 0 else SLATE_50

        row_vals = [
            f"#{int(w.get('window_index', r_idx)) + 1}",
            f"{float(w.get('start_sec', 0.0)):.1f}-{float(w.get('end_sec', 0.0)):.1f}",
            f"{float(w.get('rms', 0.0)):.4f}",
            f"{float(w.get('llr', 0.0)):+.2f}",
            f"{float(w.get('acoustic_p_spoof', w.get('acoustic_risk', 0.0))) * 100.0:.1f}%",
            f"{float(w.get('ema_p_spoof', 0.0)) * 100.0:.1f}%",
            f"{float(w.get('fused_risk', 0.0)) * 100.0:.1f}%",
            lbl,
            f"{float(w.get('inference_ms', 0.0)):.1f}",
        ]
        pdf.set_draw_color(*SLATE_200)
        for c_i, (val, (_, width, align)) in enumerate(zip(row_vals, cols)):
            if c_i == 7:
                pdf.set_fill_color(*(SPOOF_BG if is_syn else GENUINE_BG))
                pdf.set_text_color(*(SPOOF_FG if is_syn else GENUINE_FG))
                pdf.set_font("Courier", "B", 7.6)
            else:
                pdf.set_fill_color(*row_bg)
                pdf.set_text_color(*SLATE_900)
                pdf.set_font("Courier", size=7.6)
            pdf.cell(width, row_h, _safe_text(val), border=1, fill=True, align=align)
        pdf.ln()

    pdf.ln(4.0)

    # 6. Section 4: Layer 2 Prosody & Pitch-Jitter Telemetry
    sec_num += 1
    p_risk_str = f"Prosody Risk: {float(l2.get('prosody_risk', 0.0)) * 100.0:.1f}%  |  {l2.get('summary', 'normal_variation')}" if l2 else "No prosody telemetry"
    _section_heading(pdf, f"{sec_num}. Layer 2 Prosody & Pitch-Jitter Telemetry", p_risk_str)
    if l2:
        m = l2.get("metrics", {})
        cards = [
            ("F0 Mean / Std", f"{m.get('f0_mean_hz', 0)} Hz (+/-{m.get('f0_std_hz', 0)})"),
            ("Rolling F0 Std", f"{m.get('rolling_f0_std_hz', 0)} Hz"),
            ("Syllable Rate", f"{m.get('syllable_rate_hz', 0)} Hz"),
            ("Energy CV", f"{m.get('energy_cv', 0)}"),
            ("Pause Regularity", f"{m.get('pause_regularity', 0)}"),
        ]
        _ensure_space(pdf, 15.0)
        cw = (CONTENT_WIDTH_MM - 8.0) / 5.0
        cy = pdf.get_y()
        for idx, (c_lbl, c_val) in enumerate(cards):
            cx = PAGE_MARGIN_MM + idx * (cw + 2.0)
            pdf.set_fill_color(*SLATE_50)
            pdf.set_draw_color(*SLATE_200)
            pdf.rect(cx, cy, cw, 13.0, style="DF")
            pdf.set_xy(cx + 2.0, cy + 2.0)
            pdf.set_font("Helvetica", "B", 7)
            pdf.set_text_color(*SLATE_600)
            pdf.cell(cw - 4.0, 3.5, _safe_text(c_lbl))
            pdf.set_xy(cx + 2.0, cy + 6.5)
            pdf.set_font("Courier", "B", 8)
            pdf.set_text_color(*SLATE_900)
            pdf.cell(cw - 4.0, 4.5, _safe_text(c_val))
        pdf.set_xy(PAGE_MARGIN_MM, cy + 16.0)
    else:
        pdf.set_font("Helvetica", size=8.5)
        pdf.set_text_color(*SLATE_600)
        pdf.cell(0, 5.5, "No Layer 2 prosody metrics recorded.", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2.0)

    # 7. Section 5: Layer 3 Active Challenge-Response Verification
    sec_num += 1
    l3_state = "Executed" if l3.get("executed") else "Passive Analysis"
    _section_heading(pdf, f"{sec_num}. Layer 3 Active Challenge-Response Verification", l3_state)
    _ensure_space(pdf, 16.0)
    l3_y = pdf.get_y()
    if l3.get("executed"):
        ok = bool(l3.get("verified"))
        c_bg, c_bd, c_fg = (GENUINE_BG, GENUINE_BD, GENUINE_FG) if ok else (SPOOF_BG, SPOOF_BD, SPOOF_FG)
        text = (
            f"Challenge ID: {l3.get('challenge_id', '-')}  |  Phrase: \"{l3.get('phrase', '-')}\"\n"
            f"Verified: {l3.get('verified', False)}  |  Confidence: {float(l3.get('confidence', 0.0)) * 100.0:.1f}%  |  "
            f"Tandem Rejected: {l3.get('tandem_rejected', False)}  |  Notes: {l3.get('notes', '-')}"
        )
    else:
        c_bg, c_bd, c_fg = SLATE_50, SLATE_200, SLATE_600
        text = (
            "Layer 3 active challenge-response was not executed during this passive forensic analysis session.\n"
            "No live spoken passphrase prompt was issued; verdict reflects passive Layer 1 acoustic and Layer 2 prosody telemetry."
        )

    pdf.set_font("Helvetica", size=8.2)
    l3_lines = _wrap_tokens(pdf, text.replace("\n", "  |  "), CONTENT_WIDTH_MM - 8.0, 4.2)
    l3_h = max(11.0, len(l3_lines) * 4.2 + 4.0)
    pdf.set_fill_color(*c_bg)
    pdf.set_draw_color(*c_bd)
    pdf.rect(PAGE_MARGIN_MM, l3_y, CONTENT_WIDTH_MM, l3_h, style="DF")
    pdf.set_xy(PAGE_MARGIN_MM + 4.0, l3_y + 2.0)
    pdf.set_text_color(*c_fg)
    for l_i, line in enumerate(l3_lines):
        pdf.set_xy(PAGE_MARGIN_MM + 4.0, l3_y + 2.0 + l_i * 4.2)
        pdf.cell(CONTENT_WIDTH_MM - 8.0, 4.2, line)
    pdf.set_xy(PAGE_MARGIN_MM, l3_y + l3_h + 2.0)

    return bytes(pdf.output())
