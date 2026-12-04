"""Generate print-ready vector A4 PDF calibration & measurement validation specimens.

Creates a 5-page A4 (210 x 297 mm) vector PDF in:
    docs/validation/physical_calibration/CrackGauge_A4_Validation_Specimens.pdf

Each page contains:
- A single nominal crack-like vector bar of length 50.0 mm and width in {0.5, 1.0, 2.0, 3.0, 5.0} mm.
- A 50.0 x 50.0 mm vector ArUco marker (DICT_4X4_50, IDs 0..4) with >= 15 mm white quiet zone.
- A 100.0 mm vector ruler-verification reference bar (with 10 mm and 1 mm ticks) at the bottom.
- Printing instructions (Actual Size / 100% scale, no "Fit to Page").
"""
from __future__ import annotations

import os
import sys
import cv2
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_PDF = os.path.join(
    PROJECT_ROOT,
    "docs",
    "validation",
    "physical_calibration",
    "CrackGauge_A4_Validation_Specimens.pdf",
)

SPECIMENS = [
    {"id": 0, "width_mm": 0.5, "length_mm": 50.0},
    {"id": 1, "width_mm": 1.0, "length_mm": 50.0},
    {"id": 2, "width_mm": 2.0, "length_mm": 50.0},
    {"id": 3, "width_mm": 3.0, "length_mm": 50.0},
    {"id": 4, "width_mm": 5.0, "length_mm": 50.0},
]


def _draw_vector_aruco(
    c: canvas.Canvas,
    marker_id: int,
    x_mm: float,
    y_mm: float,
    size_mm: float = 50.0,
) -> None:
    """Draw an exact vector DICT_4X4_50 ArUco marker at (x_mm, y_mm) bottom-left."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    grid = cv2.aruco.generateImageMarker(dictionary, marker_id, 6)
    cell_mm = size_mm / 6.0

    # White quiet zone background (15 mm around marker)
    c.setFillColorRGB(1.0, 1.0, 1.0)
    c.rect((x_mm - 15.0) * mm, (y_mm - 15.0) * mm, (size_mm + 30.0) * mm, (size_mm + 30.0) * mm, stroke=0, fill=1)

    c.setFillColorRGB(0.0, 0.0, 0.0)
    for row in range(6):
        for col in range(6):
            if grid[row, col] == 0:
                # ReportLab y=0 is bottom; OpenCV row=0 is top
                ry = y_mm + (5 - row) * cell_mm
                rx = x_mm + col * cell_mm
                c.rect(rx * mm, ry * mm, cell_mm * mm, cell_mm * mm, stroke=0, fill=1)


def _draw_ruler_reference(c: canvas.Canvas, x_mm: float, y_mm: float, length_mm: float = 100.0) -> None:
    """Draw a 100.0 mm vector ruler-verification scale bar."""
    c.setStrokeColorRGB(0.0, 0.0, 0.0)
    c.setLineWidth(0.35 * mm)
    c.line(x_mm * mm, y_mm * mm, (x_mm + length_mm) * mm, y_mm * mm)
    for step in range(int(length_mm) + 1):
        tx = (x_mm + step) * mm
        if step % 10 == 0:
            tick_h = 5.0 * mm
            c.setLineWidth(0.45 * mm)
            c.line(tx, y_mm * mm, tx, (y_mm + tick_h) * mm)
            c.setFont("Helvetica", 7.5)
            c.setFillColorRGB(0.15, 0.15, 0.15)
            c.drawCentredString(tx, (y_mm - 4.0) * mm, f"{step}")
        elif step % 5 == 0:
            tick_h = 3.5 * mm
            c.setLineWidth(0.3 * mm)
            c.line(tx, y_mm * mm, tx, (y_mm + tick_h) * mm)
        else:
            tick_h = 2.0 * mm
            c.setLineWidth(0.2 * mm)
            c.line(tx, y_mm * mm, tx, (y_mm + tick_h) * mm)
    c.setFont("Helvetica-Bold", 8.5)
    c.setFillColorRGB(0.1, 0.1, 0.1)
    c.drawString(x_mm * mm, (y_mm + 7.5) * mm, "100.0 mm Ruler Verification Reference (Verify with mm ruler before testing)")


def generate_pdf(out_path: str = OUT_PDF) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    page_w_pt, page_h_pt = A4  # 210 x 297 mm
    c = canvas.Canvas(out_path, pagesize=A4)
    c.setTitle("CrackGauge Physical Calibration & Measurement Validation Specimens")

    for idx, spec in enumerate(SPECIMENS):
        w_mm = spec["width_mm"]
        l_mm = spec["length_mm"]
        m_id = spec["id"]

        # Clean white page background
        c.setFillColorRGB(1.0, 1.0, 1.0)
        c.rect(0, 0, page_w_pt, page_h_pt, stroke=0, fill=1)

        # Header block (top of page, outside central capture zone)
        c.setFillColorRGB(0.1, 0.1, 0.1)
        c.setFont("Helvetica-Bold", 13)
        c.drawString(20 * mm, 276 * mm, f"CrackGauge Validation Specimen #{idx + 1}: Nominal {w_mm:.1f} mm x {l_mm:.1f} mm")
        c.setFont("Helvetica", 9.5)
        c.drawString(
            20 * mm,
            269 * mm,
            f"ArUco Dictionary: DICT_4X4_50 | Marker ID: {m_id} | Marker Size: 50.0 x 50.0 mm | Print at 100% Actual Size (No Scaling)",
        )
        c.setFont("Helvetica", 8.5)
        c.setFillColorRGB(0.3, 0.3, 0.3)
        c.drawString(
            20 * mm,
            263 * mm,
            "Note: Nominal printed dimensions are uncertified targets; verify marker & 100 mm bar with a physical mm ruler.",
        )

        # Central clean capture zone (y = 85 mm to 235 mm)
        # Left: 50.0 x 50.0 mm ArUco marker at x=30 mm, y=135 mm (with >= 15 mm white quiet zone)
        _draw_vector_aruco(c, marker_id=m_id, x_mm=30.0, y_mm=135.0, size_mm=50.0)

        # Right: Single nominal crack-like specimen bar (50.0 mm long, w_mm wide) at x=125 mm, centered at y=160 mm
        spec_x = 125.0
        spec_y = 160.0 - (w_mm / 2.0)
        c.setFillColorRGB(0.0, 0.0, 0.0)
        c.rect(spec_x * mm, spec_y * mm, l_mm * mm, w_mm * mm, stroke=0, fill=1)

        # Subtle framing corner ticks around the central capture zone (very faint gray so not segmented as cracks)
        c.setStrokeColorRGB(0.78, 0.78, 0.78)
        c.setLineWidth(0.25 * mm)
        for cx, cy, sx, sy in (
            (15, 225, 1, -1),
            (195, 225, -1, -1),
            (15, 95, 1, 1),
            (195, 95, -1, 1),
        ):
            c.line(cx * mm, cy * mm, (cx + sx * 6) * mm, cy * mm)
            c.line(cx * mm, cy * mm, cx * mm, (cy + sy * 6) * mm)

        # Footer: 100.0 mm ruler verification bar (well below central capture zone)
        _draw_ruler_reference(c, x_mm=55.0, y_mm=36.0, length_mm=100.0)

        c.setFont("Helvetica", 8)
        c.setFillColorRGB(0.35, 0.35, 0.35)
        c.drawString(20 * mm, 18 * mm, "Capture instruction: Frame the dashed central region on a flat surface under even lighting, keeping camera parallel.")

        c.showPage()

    c.save()
    return out_path


if __name__ == "__main__":
    path = generate_pdf()
    print(f"Generated vector A4 validation PDF: {path}")
