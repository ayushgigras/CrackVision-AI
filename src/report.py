"""CrackGauge Professional Inspection PDF Report Generator.

Generates an industrial-grade structural inspection PDF report containing:
- Original concrete surface image
- Crack segmentation overlay
- Quantitative geometric measurements (width, length, orientation, coverage)
- Segmentation algorithm profile
- Analysis timestamp
- Physical calibration status (reporting mm strictly when calibrated)
"""

from __future__ import annotations

import base64
import csv
import io
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _decode_data_url(data_url: Optional[str]) -> Optional[io.BytesIO]:
    """Decode a base64 PNG data URL to an in-memory BytesIO buffer."""
    if not data_url or not isinstance(data_url, str):
        return None
    try:
        raw = data_url.split(",", 1)[1] if "," in data_url else data_url
        data = base64.b64decode(raw)
        return io.BytesIO(data)
    except Exception:
        return None


def _draw_page_footer(canvas_obj, doc_obj, mode_label: str) -> None:
    """Render page number and English report label at bottom of every PDF page."""
    canvas_obj.saveState()
    canvas_obj.setFont("Helvetica", 7.5)
    canvas_obj.setFillColor(colors.HexColor("#64748b"))
    canvas_obj.drawString(
        doc_obj.leftMargin,
        20,
        f"CrackGauge ({mode_label} - English Report) | Preliminary optical screening only",
    )
    canvas_obj.drawRightString(
        doc_obj.pagesize[0] - doc_obj.rightMargin,
        20,
        f"Page {doc_obj.page}",
    )
    canvas_obj.restoreState()


def generate_pdf_report(
    analysis_data: Dict[str, Any],
    report_mode: str = "engineer",
) -> bytes:
    """Generate a PDF report buffer ('simple' or 'engineer') from an analysis dictionary."""
    mode = "simple" if str(report_mode).strip().lower() == "simple" else "engineer"
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=32,
        bottomMargin=38,
    )

    styles = getSampleStyleSheet()

    # Custom palette matching CrackGauge dark navy / industrial slate
    primary_color = colors.HexColor("#0f172a")     # Deep Slate
    accent_amber = colors.HexColor("#d97706")      # Amber
    border_color = colors.HexColor("#cbd5e1")      # Slate border
    header_bg = colors.HexColor("#f1f5f9")         # Light slate table header
    subtle_bg = colors.HexColor("#f8fafc")

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=primary_color,
        spaceAfter=2,
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=accent_amber,
        spaceAfter=10,
    )

    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=primary_color,
        spaceBefore=8,
        spaceAfter=6,
    )

    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1e293b"),
    )

    cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
    )

    cell_header = ParagraphStyle(
        "TableHeader",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=primary_color,
    )

    caption_style = ParagraphStyle(
        "CaptionStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        alignment=1,  # Centered
        textColor=colors.HexColor("#475569"),
        spaceBefore=4,
    )

    footer_style = ParagraphStyle(
        "FooterStyle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        alignment=1,
        textColor=colors.HexColor("#64748b"),
        spaceBefore=12,
    )

    story = []

    # Extract analysis fields
    analysis_id = analysis_data.get("analysis_id", "N/A")
    image_name = analysis_data.get("image_name", "unnamed_capture")
    timestamp_raw = analysis_data.get("timestamp") or datetime.now(timezone.utc).isoformat()
    try:
        dt = datetime.fromisoformat(timestamp_raw.replace("Z", "+00:00"))
        timestamp_str = dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        timestamp_str = str(timestamp_raw)

    profile = str(analysis_data.get("segmentation_profile", "baseline"))
    dimensions = analysis_data.get("dimensions", {})
    w_px = dimensions.get("width", "—")
    h_px = dimensions.get("height", "—")

    summary = analysis_data.get("summary", {})
    calibration = summary.get("calibration", {})
    is_calibrated = bool(calibration.get("is_calibrated", False))
    mm_per_px = calibration.get("mm_per_pixel")
    consequences = analysis_data.get("consequences") or {}
    exposure_cond = consequences.get("exposure_condition") or summary.get("exposure_condition")
    if exposure_cond == "unknown":
        exposure_label = "Unknown / Not specified"
    elif exposure_cond:
        exposure_label = str(exposure_cond).replace("_", " ").title()
    else:
        exposure_label = "Not recorded (older record)"

    if is_calibrated and mm_per_px is not None:
        calib_str = f"Calibrated ({mm_per_px:.4f} mm/px)"
    else:
        calib_str = "Uncalibrated (Pixel measurements only)"

    visuals = analysis_data.get("visuals", {})

    def _val(val: Optional[float], unit: str, decimals: int = 2) -> str:
        if val is None or val == "":
            return "N/A (Uncalibrated)" if unit == "mm" else "Not recorded"
        return f"{val:.{decimals}f} {unit}"

    # -----------------------------------------------------------------------
    # SIMPLE REPORT MODE (Concise 1-Page Field Summary)
    # -----------------------------------------------------------------------
    if mode == "simple":
        story.append(Paragraph("CRACKGAUGE INSPECTION SUMMARY (ENGLISH)", title_style))
        story.append(
            Paragraph("FIELD PHOTO SCREENING &amp; NEXT-STEP GUIDANCE", subtitle_style)
        )
        story.append(HRFlowable(width="100%", thickness=1.5, color=accent_amber, spaceAfter=8))

        simple_meta = [
            [
                Paragraph("Photo", cell_header),
                Paragraph(str(image_name), cell_style),
                Paragraph("Date / Time", cell_header),
                Paragraph(timestamp_str, cell_style),
            ],
            [
                Paragraph("Calibration", cell_header),
                Paragraph(calib_str, cell_bold if is_calibrated else cell_style),
                Paragraph("Location / Exposure", cell_header),
                Paragraph(exposure_label, cell_style),
            ],
        ]
        sm_table = Table(simple_meta, colWidths=[1.2 * inch, 2.5 * inch, 1.3 * inch, 2.4 * inch])
        sm_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), subtle_bg),
                    ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(sm_table)
        story.append(Spacer(1, 8))

        img_stream = _decode_data_url(visuals.get("overlay")) or _decode_data_url(visuals.get("original"))
        if img_stream:
            story.append(Image(img_stream, width=5.4 * inch, height=2.2 * inch, kind="proportional"))
            story.append(Paragraph("Highlighted Crack Photo (overlay shows detected areas only)", caption_style))
            story.append(Spacer(1, 8))

        reliability = summary.get("reliability") or {}
        rel_status = reliability.get("status", "crack_like_detected")
        rel_suppressed = bool(reliability.get("measurements_suppressed_in_primary_view")) or (
            rel_status in ("unsuitable_input", "no_reliable_crack_detected", "uncertain_detection")
        )
        crack_px = int(summary.get("crack_pixels") or 0)
        if rel_suppressed:
            rel_lbl = reliability.get("label_en") or rel_status.replace("_", " ").title()
            rel_guid = reliability.get("guidance_en") or "Primary measurements withheld pending manual review."
            story.append(Paragraph(f"<b>Reliability Screening: {rel_lbl}</b>", cell_bold))
            story.append(Paragraph(f"Measurements withheld: {rel_guid}", cell_style))
        elif crack_px == 0:
            story.append(Paragraph("Result: No clear crack pattern was detected in this photo.", cell_bold))
        else:
            w_display = (
                f"{summary.get('max_width_mm'):.2f} mm (estimated)"
                if is_calibrated and summary.get("max_width_mm") is not None
                else f"{summary.get('max_width_px', 0):.1f} px (image pixels only — actual mm size unavailable)"
            )
            l_display = (
                f"{summary.get('total_length_mm'):.1f} mm (estimated)"
                if is_calibrated and summary.get("total_length_mm") is not None
                else f"{summary.get('total_length_px', 0):.1f} px (image pixels only — actual mm size unavailable)"
            )
            simple_meas = Table(
                [
                    [Paragraph("Measurement", cell_header), Paragraph("Result", cell_header)],
                    [Paragraph("Maximum Crack Width", cell_bold), Paragraph(w_display, cell_bold)],
                    [Paragraph("Estimated Total Length", cell_bold), Paragraph(l_display, cell_bold)],
                ],
                colWidths=[2.4 * inch, 5.0 * inch],
            )
            simple_meas.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                        ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(simple_meas)

        story.append(Spacer(1, 8))
        story.append(Paragraph("Recommended Next Inspection Steps", section_heading))
        recs = list(consequences.get("recommendations") or [])
        if not is_calibrated and crack_px > 0:
            marker_guidance = (
                "Scale calibration: Retake the photo with a flat 50 mm ArUco reference marker "
                "placed next to the crack on the same surface to measure size in millimetres (mm)."
            )
            if not any("ArUco" in r or "calibration" in r.lower() for r in recs):
                recs.insert(0, marker_guidance)
        if not recs:
            recs = [
                "Show this report to a site supervisor or qualified civil engineer if the crack looks wide or growing."
            ]
        for rec in recs[:4]:
            story.append(Paragraph(f"&bull; {rec}", cell_style))

        proc_res = summary.get("processing_resolution") or {}
        if proc_res.get("was_resized"):
            proc_w = proc_res.get("processing_width")
            proc_h = proc_res.get("processing_height")
            story.append(Spacer(1, 6))
            story.append(
                Paragraph(
                    f"<i>Note: High-resolution photo was scaled to {proc_w} &times; {proc_h} px for analysis; "
                    "very fine hairline cracks may be smoothed by downsampling.</i>",
                    caption_style,
                )
            )

        story.append(Spacer(1, 10))
        story.append(
            Paragraph(
                "<b>Safety Notice:</b> This is a preliminary photo inspection. It cannot determine crack depth or certify structural safety.",
                footer_style,
            )
        )
        doc.build(
            story,
            onFirstPage=lambda c, d: _draw_page_footer(c, d, "Simple Report"),
            onLaterPages=lambda c, d: _draw_page_footer(c, d, "Simple Report"),
        )
        return buffer.getvalue()

    # -----------------------------------------------------------------------
    # ENGINEER REPORT MODE (Comprehensive Technical Inspection Report)
    # -----------------------------------------------------------------------
    story.append(Paragraph("CRACKGAUGE STRUCTURAL INSPECTION REPORT (ENGLISH)", title_style))
    story.append(
        Paragraph(
            "AUTOMATED COMPUTER VISION CRACK QUANTIFICATION &amp; GEOMETRIC PROFILING",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=accent_amber, spaceAfter=10))

    proc_dev = summary.get("processing_device") or {}
    if proc_dev:
        dev_str = (
            f"{proc_dev.get('hostname', '—')} ({proc_dev.get('architecture', '—')}, "
            f"Py {proc_dev.get('python_version', '—')}, CV {proc_dev.get('opencv_version', '—')})"
        )
    else:
        dev_str = "Not recorded (older record)"

    proc_res = summary.get("processing_resolution") or {}
    was_resized = bool(proc_res.get("was_resized"))
    proc_w = proc_res.get("processing_width", w_px)
    proc_h = proc_res.get("processing_height", h_px)
    img_res_str = (
        f"{image_name} ({w_px} &times; {h_px} px &rarr; {proc_w} &times; {proc_h} px)"
        if was_resized
        else f"{image_name} ({w_px} &times; {h_px} px)"
    )

    # Overview metadata table
    meta_data = [
        [
            Paragraph("Inspection ID", cell_header),
            Paragraph(str(analysis_id), cell_style),
            Paragraph("Date / Time", cell_header),
            Paragraph(timestamp_str, cell_style),
        ],
        [
            Paragraph("Target Image", cell_header),
            Paragraph(img_res_str, cell_style),
            Paragraph("Algorithm Profile", cell_header),
            Paragraph(profile.replace("_", " ").title(), cell_style),
        ],
        [
            Paragraph("Calibration Status", cell_header),
            Paragraph(calib_str, cell_bold if is_calibrated else cell_style),
            Paragraph("Dominant Pattern", cell_header),
            Paragraph(
                f"{summary.get('dominant_type', 'Undetermined')}"
                + (
                    f" ({summary['dominant_angle_deg']:.1f}&deg;)"
                    if summary.get("dominant_angle_deg") is not None
                    else ""
                ),
                cell_style,
            ),
        ],
        [
            Paragraph("Exposure Status", cell_header),
            Paragraph(exposure_label, cell_style),
            Paragraph("Processing Device", cell_header),
            Paragraph(dev_str, cell_style),
        ],
    ]

    meta_table = Table(meta_data, colWidths=[1.4 * inch, 2.3 * inch, 1.4 * inch, 2.3 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), subtle_bg),
                ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # -----------------------------------------------------------------------
    # Visual Evidence Section (Original vs Segmented Overlay)
    # -----------------------------------------------------------------------
    story.append(Paragraph("Visual Inspection Evidence", section_heading))

    orig_stream = _decode_data_url(visuals.get("original"))
    overlay_stream = _decode_data_url(visuals.get("overlay"))

    # Desired box dimensions for side-by-side images
    img_max_w = 3.5 * inch
    img_max_h = 2.4 * inch

    img_cells = []
    if orig_stream and overlay_stream:
        img_orig = Image(orig_stream, width=img_max_w, height=img_max_h, kind="proportional")
        img_overlay = Image(overlay_stream, width=img_max_w, height=img_max_h, kind="proportional")
        img_cells = [
            [img_orig, img_overlay],
            [
                Paragraph("Figure 1: Original Concrete Surface", caption_style),
                Paragraph("Figure 2: Crack Detection &amp; Segmentation Overlay", caption_style),
            ],
        ]
    elif overlay_stream:
        img_overlay = Image(overlay_stream, width=img_max_w * 1.5, height=img_max_h * 1.5, kind="proportional")
        img_cells = [
            [img_overlay],
            [Paragraph("Crack Segmentation Overlay", caption_style)],
        ]
    elif orig_stream:
        img_orig = Image(orig_stream, width=img_max_w * 1.5, height=img_max_h * 1.5, kind="proportional")
        img_cells = [
            [img_orig],
            [Paragraph("Original Concrete Surface", caption_style)],
        ]

    if img_cells:
        cols = [3.7 * inch, 3.7 * inch] if len(img_cells[0]) == 2 else [7.4 * inch]
        img_table = Table(img_cells, colWidths=cols)
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(img_table)
    story.append(Spacer(1, 10))

    # -----------------------------------------------------------------------
    # Geometric Quantification Results Table
    # -----------------------------------------------------------------------
    reliability = summary.get("reliability") or {}
    rel_status = reliability.get("status", "crack_like_detected")
    is_unsuitable = rel_status == "unsuitable_input"
    is_unconfirmed = rel_status in ("unsuitable_input", "no_reliable_crack_detected", "uncertain_detection")

    heading_txt = (
        "Diagnostic Geometric Estimates (Unconfirmed Detection)"
        if is_unconfirmed
        else "Quantitative Geometric Measurements"
    )
    story.append(Paragraph(heading_txt, section_heading))
    if is_unconfirmed:
        rel_lbl = reliability.get("label_en") or rel_status.replace("_", " ").title()
        rel_guid = reliability.get("guidance_en") or ""
        story.append(
            Paragraph(
                f"<b>Reliability Warning ({rel_lbl}):</b> "
                + (
                    "Segmentation skipped due to unsuitable input; measurements not recorded."
                    if is_unsuitable
                    else f"Unconfirmed detection — treat values below as diagnostic estimates only. {rel_guid}"
                ),
                cell_style,
            )
        )
        story.append(Spacer(1, 4))

    max_w_px = None if is_unsuitable else summary.get("max_width_px")
    mean_w_px = None if is_unsuitable else summary.get("mean_width_px")
    med_w_px = None if is_unsuitable else summary.get("median_width_px")
    tot_l_px = None if is_unsuitable else summary.get("total_length_px")

    max_w_mm = None if is_unsuitable else (summary.get("max_width_mm") if is_calibrated else None)
    mean_w_mm = None if is_unsuitable else (summary.get("mean_width_mm") if is_calibrated else None)
    med_w_mm = None if is_unsuitable else (summary.get("median_width_mm") if is_calibrated else None)
    tot_l_mm = None if is_unsuitable else (summary.get("total_length_mm") if is_calibrated else None)

    gap_method = summary.get("gap_closing_method")
    bridging_desc = (
        "Morphological ellipse closing"
        if gap_method == "morphological"
        else "Directional collinear endpoint bridging"
    )

    obs_len_px = summary.get("observed_length_px")
    gap_len_px = summary.get("reconstructed_gap_length_px")
    int_mean_px = summary.get("interior_mean_width_px")
    int_med_px = summary.get("interior_median_width_px")
    junc_max_px = summary.get("junction_excluded_max_width_px")

    def _scaled_mm(px_val: Optional[float], decimals: int = 2) -> str:
        if not is_calibrated or mm_per_px is None:
            return "N/A (Uncalibrated)"
        if px_val is None or px_val == "":
            return "Not recorded"
        return f"{float(px_val) * float(mm_per_px):.{decimals}f} mm"

    meas_rows = [
        [
            Paragraph("Geometric Parameter", cell_header),
            Paragraph("Measured Value (Pixel)", cell_header),
            Paragraph("Physical Dimension (Millimetre)", cell_header),
            Paragraph("Measurement Basis &amp; Method", cell_header),
        ],
        [
            Paragraph("Maximum Crack Width", cell_bold),
            Paragraph(_val(max_w_px, "px", 1), cell_style),
            Paragraph(_val(max_w_mm, "mm", 2), cell_bold if is_calibrated else cell_style),
            Paragraph("Medial axis distance transform (w = 2 &times; dist)", cell_style),
        ],
        [
            Paragraph("Mean Crack Width", cell_style),
            Paragraph(_val(mean_w_px, "px", 1), cell_style),
            Paragraph(_val(mean_w_mm, "mm", 2), cell_style),
            Paragraph("Arithmetic mean of widths across skeleton", cell_style),
        ],
        [
            Paragraph("Median Crack Width", cell_style),
            Paragraph(_val(med_w_px, "px", 1), cell_style),
            Paragraph(_val(med_w_mm, "mm", 2), cell_style),
            Paragraph("50th percentile width along crack skeleton", cell_style),
        ],
        [
            Paragraph("Interior Mean Width (non-endpoint)", cell_style),
            Paragraph(_val(int_mean_px, "px", 2), cell_style),
            Paragraph(_scaled_mm(int_mean_px, 2), cell_style),
            Paragraph("Mean width on degree-2 interior skeleton points", cell_style),
        ],
        [
            Paragraph("Interior Median Width (non-endpoint)", cell_style),
            Paragraph(_val(int_med_px, "px", 2), cell_style),
            Paragraph(_scaled_mm(int_med_px, 2), cell_style),
            Paragraph("Median width on degree-2 interior skeleton points", cell_style),
        ],
        [
            Paragraph("Junction-Excluded Max Width", cell_style),
            Paragraph(_val(junc_max_px, "px", 2), cell_style),
            Paragraph(_scaled_mm(junc_max_px, 2), cell_style),
            Paragraph("Maximum width excluding degree &ge; 3 branch junctions", cell_style),
        ],
        [
            Paragraph("Total Crack Length", cell_bold),
            Paragraph(_val(tot_l_px, "px", 1), cell_style),
            Paragraph(_val(tot_l_mm, "mm", 1), cell_bold if is_calibrated else cell_style),
            Paragraph("8-connected graph traversal along medial axis", cell_style),
        ],
        [
            Paragraph("Observed Skeleton Length (unbridged)", cell_style),
            Paragraph(_val(obs_len_px, "px", 1), cell_style),
            Paragraph(_scaled_mm(obs_len_px, 1), cell_style),
            Paragraph("Directly observed skeleton length before gap bridging", cell_style),
        ],
        [
            Paragraph("Reconstructed Gap Length (bridged)", cell_style),
            Paragraph(_val(gap_len_px, "px", 1), cell_style),
            Paragraph(_scaled_mm(gap_len_px, 1), cell_style),
            Paragraph("Estimated collinear gap bridges added", cell_style),
        ],
    ]

    meas_table = Table(
        meas_rows,
        colWidths=[1.9 * inch, 1.45 * inch, 1.55 * inch, 2.5 * inch],
        repeatRows=1,
    )
    meas_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(meas_table)
    story.append(Spacer(1, 8))

    # Orientation, Connectivity & Calibration Diagnostics (Non-millimetre table)
    diag_rows = [
        [
            Paragraph("Diagnostic Parameter", cell_header),
            Paragraph("Measured Value", cell_header),
            Paragraph("Category / Status", cell_header),
            Paragraph("Methodology / Basis", cell_header),
        ],
        [
            Paragraph("Dominant Orientation", cell_style),
            Paragraph(
                f"{summary['dominant_angle_deg']:.1f}&deg;"
                if summary.get("dominant_angle_deg") is not None
                else "Not measured",
                cell_style,
            ),
            Paragraph(str(summary.get("dominant_type") or "Undetermined"), cell_style),
            Paragraph("Principal Component Analysis (PCA eigenvector)", cell_style),
        ],
        [
            Paragraph("Surface Crack Coverage", cell_style),
            Paragraph(
                f"{(summary.get('crack_coverage_percent') or 0):.2f}%"
                if not is_unsuitable
                else "Not measured",
                cell_style,
            ),
            Paragraph(
                f"{(summary.get('crack_pixels') or 0):,} px"
                if not is_unsuitable
                else "Skipped",
                cell_style,
            ),
            Paragraph("Segmented crack pixels vs total frame area", cell_style),
        ],
        [
            Paragraph("Connected Components", cell_style),
            Paragraph(f"{summary.get('component_count', 0)} continuous", cell_style),
            Paragraph(
                f"{summary.get('raw_component_count', summary.get('component_count', 0))} raw",
                cell_style,
            ),
            Paragraph(bridging_desc, cell_style),
        ],
        [
            Paragraph("Calibration Quality", cell_style),
            Paragraph(str(calibration.get("calibration_quality") or "Not recorded"), cell_style),
            Paragraph(
                "Planar Rectified" if calibration.get("plane_rectified") else "Unrectified",
                cell_style,
            ),
            Paragraph("Marker geometry check &amp; planar homography status", cell_style),
        ],
    ]
    diag_table = Table(
        diag_rows,
        colWidths=[1.9 * inch, 1.45 * inch, 1.55 * inch, 2.5 * inch],
        repeatRows=1,
    )
    diag_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(diag_table)
    story.append(Spacer(1, 8))

    # -----------------------------------------------------------------------
    # Continuous Crack Branches (if multiple)
    # -----------------------------------------------------------------------
    components = analysis_data.get("components", [])
    if components and len(components) > 1:
        story.append(Paragraph(f"Continuous Branch Breakdown ({len(components)} branches)", section_heading))
        comp_rows = [
            [
                Paragraph("Branch #", cell_header),
                Paragraph("Length (px)", cell_header),
                Paragraph("Length (mm)", cell_header),
                Paragraph("Mask Area (px)", cell_header),
                Paragraph("Bounding Box (x, y, w, h)", cell_header),
            ]
        ]
        for comp in components[:8]:  # Up to top 8 branches for clean fit
            comp_l_px = comp.get("length_px", 0.0)
            comp_l_mm = comp.get("length_mm") if is_calibrated else None
            bbox_str = f"({comp.get('bbox_x', 0)}, {comp.get('bbox_y', 0)}, {comp.get('bbox_w', 0)}, {comp.get('bbox_h', 0)})"
            comp_rows.append(
                [
                    Paragraph(f"Branch #{comp.get('id', 1)}", cell_style),
                    Paragraph(f"{comp_l_px:.1f} px", cell_style),
                    Paragraph(f"{comp_l_mm:.1f} mm" if comp_l_mm is not None else "N/A", cell_style),
                    Paragraph(f"{comp.get('mask_area_px', 0):,} px", cell_style),
                    Paragraph(bbox_str, cell_style),
                ]
            )

        comp_table = Table(
            comp_rows,
            colWidths=[1.2 * inch, 1.4 * inch, 1.4 * inch, 1.4 * inch, 2.0 * inch],
            repeatRows=1,
        )
        comp_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                    ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ]
            )
        )
        story.append(comp_table)
        if len(components) > 8:
            story.append(Spacer(1, 4))
            story.append(
                Paragraph(
                    f"Note: Showing 8 of {len(components)} detected branches. "
                    f"Export the CSV report for the complete list of all {len(components)} components.",
                    footer_style,
                )
            )

    # -----------------------------------------------------------------------
    # Calibration Warnings & Engineering Assessment Section
    # -----------------------------------------------------------------------
    cal_warnings = calibration.get("warnings") or []
    if cal_warnings:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Calibration Warnings", section_heading))
        for w_msg in cal_warnings:
            story.append(Paragraph(f"&bull; {w_msg}", cell_style))

    if consequences:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Engineering Serviceability Assessment", section_heading))
        tol = consequences.get("tolerable_width_assessment") or {}
        if tol:
            story.append(
                Paragraph(
                    f"<b>Tolerable Width Assessment ({tol.get('status', '—')}):</b> {tol.get('description', '')}",
                    cell_style,
                )
            )
            story.append(Spacer(1, 4))

        for sec_key, sec_title in (
            ("water_ingress", "Water Ingress"),
            ("reinforcement_corrosion", "Reinforcement Corrosion"),
        ):
            sec = consequences.get(sec_key) or {}
            if sec:
                story.append(
                    Paragraph(
                        f"<b>{sec_title} ({sec.get('risk_level', '—')}):</b> "
                        + " ".join(sec.get("implications") or sec.get("mechanisms") or []),
                        cell_style,
                    )
                )
                story.append(Spacer(1, 3))

        recs = consequences.get("recommendations") or []
        if recs:
            story.append(Paragraph("<b>Recommended Next Inspection Steps:</b>", cell_style))
            for r in recs:
                story.append(Paragraph(f"&bull; {r}", cell_style))
            story.append(Spacer(1, 4))

        lims = consequences.get("uncertainty_and_limitations") or []
        if lims:
            story.append(Paragraph("<b>Uncertainty &amp; Limitations:</b>", cell_style))
            for lim in lims:
                story.append(Paragraph(f"&bull; {lim}", cell_style))
            story.append(Spacer(1, 4))

        refs = consequences.get("engineering_references") or {}
        if refs:
            ref_titles = ", ".join(v.get("title", k) for k, v in refs.items())
            story.append(Paragraph(f"<b>Cited Standards:</b> {ref_titles}", cell_style))
    else:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Engineering Serviceability Assessment", section_heading))
        story.append(
            Paragraph(
                "Engineering assessment was not recorded for this older historical record.",
                cell_style,
            )
        )

    if was_resized:
        resize_scale = proc_res.get("resize_scale", 1.0)
        story.append(Spacer(1, 6))
        story.append(
            Paragraph(
                f"<b>Processing Resolution &amp; Limitations:</b> Input image ({w_px} &times; {h_px} px) was bounded to "
                f"{proc_w} &times; {proc_h} px (scale &times;{resize_scale:.3f}). Pixel (px) measurements are in "
                "processing-image coordinates while physical (mm) values use the scaled calibration factor. "
                "Downsampling may smooth or omit thin hairline cracks (&lt;1–2 processing px) and affects "
                "resolution-dependent skeleton length estimates.",
                cell_style,
            )
        )

    # -----------------------------------------------------------------------
    # Footer Notice
    # -----------------------------------------------------------------------
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "This English report is generated deterministically by CrackGauge Computer Vision Analysis System. "
            "2D optical images cannot determine crack depth, rebar condition, or certify structural safety.",
            footer_style,
        )
    )

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_page_footer(c, d, "Engineer Report"),
        onLaterPages=lambda c, d: _draw_page_footer(c, d, "Engineer Report"),
    )
    return buffer.getvalue()


_CSV_COLUMNS = [
    "analysis_id",
    "image_name",
    "timestamp",
    "segmentation_profile",
    "is_calibrated",
    "calibration_status",
    "mm_per_pixel",
    "mm_per_pixel_original",
    "dimensions_width",
    "dimensions_height",
    "processing_width",
    "processing_height",
    "resize_scale",
    "was_resized",
    "measurement_coordinate_space",
    "max_width_px",
    "max_width_mm",
    "mean_width_px",
    "mean_width_mm",
    "median_width_px",
    "median_width_mm",
    "total_length_px",
    "total_length_mm",
    "dominant_angle_deg",
    "dominant_type",
    "crack_coverage_percent",
    "crack_pixels",
    "component_count",
]


def generate_analysis_csv(analysis_data: Dict[str, Any]) -> str:
    """Generate a CSV string for a single analysis record."""
    summary = analysis_data.get("summary", {})
    calibration = summary.get("calibration", {})
    dimensions = analysis_data.get("dimensions", {})
    proc_res = summary.get("processing_resolution") or {}
    is_calibrated = bool(calibration.get("is_calibrated", False))

    row = {
        "analysis_id": analysis_data.get("analysis_id", ""),
        "image_name": analysis_data.get("image_name", ""),
        "timestamp": analysis_data.get("timestamp", ""),
        "segmentation_profile": analysis_data.get("segmentation_profile", "baseline"),
        "is_calibrated": is_calibrated,
        "calibration_status": calibration.get("status", "not_calibrated"),
        "mm_per_pixel": calibration.get("mm_per_pixel", "") if is_calibrated else "",
        "mm_per_pixel_original": calibration.get("mm_per_pixel_original", "") if is_calibrated else "",
        "dimensions_width": dimensions.get("width", ""),
        "dimensions_height": dimensions.get("height", ""),
        "processing_width": proc_res.get("processing_width", dimensions.get("width", "")),
        "processing_height": proc_res.get("processing_height", dimensions.get("height", "")),
        "resize_scale": proc_res.get("resize_scale", 1.0 if dimensions else ""),
        "was_resized": proc_res.get("was_resized", False),
        "measurement_coordinate_space": proc_res.get("coordinate_space", "processing_image"),
        "max_width_px": summary.get("max_width_px", ""),
        "max_width_mm": summary.get("max_width_mm", "") if is_calibrated else "",
        "mean_width_px": summary.get("mean_width_px", ""),
        "mean_width_mm": summary.get("mean_width_mm", "") if is_calibrated else "",
        "median_width_px": summary.get("median_width_px", ""),
        "median_width_mm": summary.get("median_width_mm", "") if is_calibrated else "",
        "total_length_px": summary.get("total_length_px", ""),
        "total_length_mm": summary.get("total_length_mm", "") if is_calibrated else "",
        "dominant_angle_deg": summary.get("dominant_angle_deg", ""),
        "dominant_type": summary.get("dominant_type", ""),
        "crack_coverage_percent": summary.get("crack_coverage_percent", ""),
        "crack_pixels": summary.get("crack_pixels", ""),
        "component_count": summary.get("component_count", ""),
    }

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=_CSV_COLUMNS)
    writer.writeheader()
    writer.writerow(row)
    return output.getvalue()


def generate_history_csv(history_list: List[Dict[str, Any]]) -> str:
    """Generate a combined CSV string for multiple historical analyses."""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=_CSV_COLUMNS)
    writer.writeheader()
    for item in history_list:
        is_cal = bool(item.get("is_calibrated", False))
        dims = item.get("dimensions", {})
        writer.writerow(
            {
                "analysis_id": item.get("analysis_id", ""),
                "image_name": item.get("image_name", ""),
                "timestamp": item.get("timestamp", ""),
                "segmentation_profile": item.get("segmentation_profile", "baseline"),
                "is_calibrated": is_cal,
                "calibration_status": item.get("calibration_status", "not_calibrated"),
                "mm_per_pixel": item.get("mm_per_pixel", "") if is_cal else "",
                "mm_per_pixel_original": item.get("mm_per_pixel_original", ""),
                "dimensions_width": dims.get("width", ""),
                "dimensions_height": dims.get("height", ""),
                "processing_width": item.get("processing_width", ""),
                "processing_height": item.get("processing_height", ""),
                "resize_scale": item.get("resize_scale", ""),
                "was_resized": item.get("was_resized", ""),
                "measurement_coordinate_space": item.get("measurement_coordinate_space", "processing_image"),
                "max_width_px": item.get("max_width_px", ""),
                "max_width_mm": item.get("max_width_mm", "") if is_cal else "",
                "mean_width_px": item.get("mean_width_px", ""),
                "mean_width_mm": item.get("mean_width_mm", "") if is_cal else "",
                "median_width_px": item.get("median_width_px", ""),
                "median_width_mm": item.get("median_width_mm", "") if is_cal else "",
                "total_length_px": item.get("total_length_px", ""),
                "total_length_mm": item.get("total_length_mm", "") if is_cal else "",
                "dominant_angle_deg": item.get("dominant_angle_deg", ""),
                "dominant_type": item.get("dominant_type", ""),
                "crack_coverage_percent": item.get("crack_coverage_percent", ""),
                "crack_pixels": item.get("crack_pixels", ""),
                "component_count": item.get("component_count", ""),
            }
        )
    return output.getvalue()

