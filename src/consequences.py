"""Crack consequence and deterioration evaluation engine.

Deterministic, rule-based civil engineering risk assessment based on
published structural standards:
- ACI 224R-01: Control of Cracking in Concrete Structures
- IS 456:2000: Plain and Reinforced Concrete - Code of Practice
- EN 1992-1-1:2004 (Eurocode 2): Design of Concrete Structures
- CIRIA C766: Control of Cracking Caused by Restrained Deformation
- ACI 201.2R: Guide to Durable Concrete
- ACI 224.1R: Causes, Evaluation, and Repair of Cracks in Concrete Structures

IMPORTANT SAFETY AND LIMITATION NOTICE:
- Surface photographs cannot establish crack depth, rebar condition,
  subsurface delamination, or remaining structural load capacity.
- Crack width alone does not establish structural safety or failure dates.
- This engine provides automated serviceability screening guidelines;
  it does NOT predict failure dates or declare buildings safe or unsafe.
- Always consult a licensed structural engineer for structural integrity audits.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union


# ---------------------------------------------------------------------------
# Supported exposure conditions and standard tolerable crack widths
# ---------------------------------------------------------------------------

SUPPORTED_EXPOSURES: Tuple[str, ...] = (
    "dry_interior",
    "humid_outdoor",
    "marine_chemical",
    "water_retaining",
)

DEFAULT_EXPOSURE: str = "humid_outdoor"

# Tolerable crack widths (mm) based on ACI 224R-01 (Table 4.1) and IS 456:2000 (Clause 35.3.2)
TOLERABLE_CRACK_WIDTHS_MM: Dict[str, float] = {
    "dry_interior": 0.41,      # ACI 224R-01: Dry air or protective membrane (0.41 mm)
    "humid_outdoor": 0.30,     # ACI 224R-01 & IS 456: Humidity, moist air, soil (0.30 mm)
    "marine_chemical": 0.15,   # ACI 224R-01: Seawater, seawater spray, wetting & drying (0.15 mm)
    "water_retaining": 0.10,   # ACI 224R-01 & CIRIA C766: Water-retaining structures (0.10 mm)
}

# Standard engineering references cited by the consequence engine
ENGINEERING_REFERENCES: Dict[str, Dict[str, str]] = {
    "ACI_224R_01": {
        "title": "Control of Cracking in Concrete Structures (ACI 224R-01)",
        "author_or_body": "American Concrete Institute (ACI Committee 224)",
        "section": "Table 4.1: Tolerable crack widths, reinforced concrete",
        "url_or_standard": "ACI 224R-01, Reapproved 2008",
        "summary": "Establishes reasonable serviceability crack-width limits for reinforced concrete under service loads to mitigate corrosion and aesthetic concerns.",
    },
    "IS_456_2000": {
        "title": "Plain and Reinforced Concrete - Code of Practice (IS 456:2000)",
        "author_or_body": "Bureau of Indian Standards (BIS)",
        "section": "Clause 35.3.2: Limits of crack width",
        "url_or_standard": "IS 456:2000, Fourth Revision",
        "summary": "Specifies that surface crack width should generally not exceed 0.3 mm, reduced to 0.1–0.2 mm in aggressive or severe environmental exposure.",
    },
    "EN_1992_1_1": {
        "title": "Eurocode 2: Design of concrete structures - Part 1-1 (EN 1992-1-1:2004)",
        "author_or_body": "European Committee for Standardization (CEN)",
        "section": "Section 7.3: Crack control (Table 7.1N)",
        "url_or_standard": "EN 1992-1-1:2004",
        "summary": "Recommends maximum crack width w_max = 0.3 mm for standard exposure classes under quasi-permanent load combinations to prevent premature corrosion.",
    },
    "CIRIA_C766": {
        "title": "Control of Cracking Caused by Restrained Deformation in Concrete (CIRIA C766)",
        "author_or_body": "Construction Industry Research and Information Association (CIRIA)",
        "section": "Chapter 4: Durability, water-tightness, and crack mechanisms",
        "url_or_standard": "CIRIA Report C766, 2018",
        "summary": "Covers through-crack water leakage, self-healing thresholds (< 0.1–0.2 mm), and serviceability implications under hydrostatic gradients.",
    },
    "ACI_201_2R": {
        "title": "Guide to Durable Concrete (ACI 201.2R-16)",
        "author_or_body": "American Concrete Institute (ACI Committee 201)",
        "section": "Chapters 4 & 5: Corrosion of metals and freeze-thaw degradation",
        "url_or_standard": "ACI 201.2R-16",
        "summary": "Details depassivation, chloride threshold values, rust volumetric expansion (2x–6x parent steel volume), internal hoop stresses, and concrete cover spalling.",
    },
    "ACI_224_1R": {
        "title": "Causes, Evaluation, and Repair of Cracks in Concrete Structures (ACI 224.1R-07)",
        "author_or_body": "American Concrete Institute (ACI Committee 224)",
        "section": "Chapter 2: Structural crack patterns and orientations",
        "url_or_standard": "ACI 224.1R-07",
        "summary": "Correlates surface crack orientation (flexural horizontal, shear diagonal, shrinkage vertical/map) with underlying structural stress distributions.",
    },
}

SAFETY_DISCLAIMERS: List[str] = [
    "Surface optical photography cannot determine crack depth, subsurface delamination, or reinforcement condition.",
    "Crack width alone does not establish structural safety, load-carrying capacity, or reserve strength.",
    "This tool provides automated serviceability screening guidelines only; it does NOT predict failure dates or declare a structure safe or unsafe.",
    "Environmental exposure, concrete cover depth, concrete quality, and live loading are critical variables not captured in 2D surface photographs.",
    "A comprehensive structural condition evaluation requires in-situ non-destructive testing (e.g. covermeter, ultrasonic pulse velocity) and review by a licensed professional structural engineer.",
]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_numeric(val: Optional[float], name: str, allow_none: bool = True) -> Optional[float]:
    """Validate a numeric scalar value. Raise ValueError if invalid or negative."""
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{name} cannot be None")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid numeric value; got {val!r}") from exc

    if math.isnan(fval) or math.isinf(fval):
        raise ValueError(f"{name} cannot be NaN or Infinity")
    if fval < 0.0:
        raise ValueError(f"{name} must be non-negative; got {fval}")
    return fval


def _normalize_exposure(exposure: str) -> str:
    """Validate and normalize the environmental exposure condition string."""
    if not isinstance(exposure, str):
        raise ValueError(
            f"exposure_condition must be a string; got {type(exposure).__name__}"
        )
    normalized = exposure.strip().lower()
    if normalized not in SUPPORTED_EXPOSURES and normalized != "unknown":
        raise ValueError(
            f"Unsupported exposure_condition '{exposure}'. "
            f"Supported values: {list(SUPPORTED_EXPOSURES) + ['unknown']}"
        )
    return normalized


def _normalize_orientation(
    deg: Optional[float], orientation_type: Optional[str]
) -> Tuple[Optional[float], str]:
    """Normalize orientation angle and type.

    Treats PCA angle as geometric orientation only, never as a structural diagnosis.
    Normalizes known classifications (e.g. 'Diagonal / Oblique' -> 'Diagonal')
    and infers geometric orientation sector if unassigned but angle is provided.
    """
    norm_deg = _validate_numeric(deg, "orientation_deg", allow_none=True)
    norm_type = "Undetermined"

    if isinstance(orientation_type, str):
        t_upper = orientation_type.strip().upper()
        if "HORIZONTAL" in t_upper:
            norm_type = "Horizontal"
        elif "VERTICAL" in t_upper:
            norm_type = "Vertical"
        elif "DIAGONAL" in t_upper or "OBLIQUE" in t_upper:
            norm_type = "Diagonal"
        elif t_upper in ("UNDETERMINED", "UNKNOWN", "NONE", ""):
            norm_type = "Undetermined"
        else:
            norm_type = orientation_type.strip().capitalize()

    # If orientation_type was not explicitly resolved or is Undetermined,
    # but a valid numeric angle is available, resolve geometric sector:
    if norm_type in ("Undetermined", "Unknown") and norm_deg is not None:
        norm_angle = norm_deg % 180.0
        if norm_angle <= 15.0 or norm_angle >= 165.0:
            norm_type = "Horizontal"
        elif 75.0 <= norm_angle <= 105.0:
            norm_type = "Vertical"
        else:
            norm_type = "Diagonal"

    return norm_deg, norm_type


# ---------------------------------------------------------------------------
# Consequence Engine Core Logic
# ---------------------------------------------------------------------------

def evaluate_crack_consequences(
    max_width_mm: Optional[float] = None,
    mean_width_mm: Optional[float] = None,
    length_mm: Optional[float] = None,
    total_length_px: Optional[float] = None,
    orientation_deg: Optional[float] = None,
    orientation_type: Optional[str] = None,
    exposure_condition: str = DEFAULT_EXPOSURE,
    observations: Optional[Union[Dict[str, Any], List[str], str]] = None,
) -> Dict[str, Any]:
    """Evaluate potential concrete deterioration mechanisms and serviceability risks.

    Parameters
    ----------
    max_width_mm : Optional[float]
        Maximum measured crack width in millimetres (when calibrated).
    mean_width_mm : Optional[float]
        Mean measured crack width in millimetres (when calibrated).
    length_mm : Optional[float]
        Total crack length in millimetres (when calibrated).
    total_length_px : Optional[float]
        Total crack length in pixels (available whether calibrated or not).
    orientation_deg : Optional[float]
        Dominant orientation angle in degrees (-90 to +90).
    orientation_type : Optional[str]
        Orientation classification ("Horizontal", "Vertical", "Diagonal", "Undetermined").
    exposure_condition : str
        Environmental exposure condition. One of:
        "dry_interior", "humid_outdoor", "marine_chemical", "water_retaining".
        Default is "humid_outdoor".
    observations : Optional[Union[Dict[str, Any], List[str], str]]
        Optional field notes or inspection observations (e.g. dampness, rust staining).

    Returns
    -------
    Dict[str, Any]
        Deterministic, structured evaluation report adhering to civil engineering standards.
    """
    # 1. Input validation & normalization
    exposure = _normalize_exposure(exposure_condition)
    max_w = _validate_numeric(max_width_mm, "max_width_mm", allow_none=True)
    mean_w = _validate_numeric(mean_width_mm, "mean_width_mm", allow_none=True)
    len_mm = _validate_numeric(length_mm, "length_mm", allow_none=True)
    len_px = _validate_numeric(total_length_px, "total_length_px", allow_none=True)
    orient_deg, orient_type = _normalize_orientation(orientation_deg, orientation_type)

    is_calibrated = max_w is not None
    is_exposure_unknown = exposure == "unknown"
    tolerable_limit = TOLERABLE_CRACK_WIDTHS_MM.get(exposure)

    # Normalize observations
    obs_summary: Dict[str, Any] = {}
    if isinstance(observations, dict):
        obs_summary = observations
    elif isinstance(observations, list):
        obs_summary = {"notes": observations}
    elif isinstance(observations, str) and observations.strip():
        obs_summary = {"notes": [observations.strip()]}

    has_rust_stain = bool(obs_summary.get("rust_staining") or "rust" in str(obs_summary).lower())
    has_dampness = bool(obs_summary.get("dampness") or obs_summary.get("efflorescence") or "damp" in str(obs_summary).lower() or "efflorescence" in str(obs_summary).lower())
    has_spalling = bool(obs_summary.get("spalling") or "spall" in str(obs_summary).lower())
    obs_text = str(obs_summary).lower()
    has_pattern_evidence = bool(
        obs_summary.get("pattern_evidence")
        or obs_summary.get("map_cracking")
        or any(k in obs_text for k in ("map cracking", "crazing", "polygonal", "network cracking"))
    )

    # 2. Observed facts section (strictly distinguishes facts from hypotheses)
    observed_facts: Dict[str, Any] = {
        "calibration_status": "calibrated" if is_calibrated else "uncalibrated",
        "max_width_mm": max_w,
        "mean_width_mm": mean_w,
        "length_mm": len_mm,
        "total_length_px": len_px,
        "orientation_deg": orient_deg,
        "orientation_type": orient_type,
        "exposure_condition": exposure,
        "user_observations": obs_summary if obs_summary else None,
    }

    # 3. Tolerable width standard comparison
    if is_exposure_unknown:
        tolerable_width_assessment = {
            "standard_applied": "ACI 224R-01 Table 4.1 / IS 456:2000 Clause 35.3.2",
            "tolerable_limit_mm": None,
            "measured_max_width_mm": max_w if is_calibrated else None,
            "difference_mm": None,
            "width_to_limit_ratio": None,
            "status": "exposure_unknown",
            "description": (
                "Environmental exposure condition was not specified (unknown). "
                "Exposure-dependent tolerable crack-width limits (ACI 224R-01 Table 4.1 / IS 456) "
                "cannot be confirmed until an exposure condition is provided."
            ),
            "references": ["ACI_224R_01", "IS_456_2000"],
        }
    elif is_calibrated:
        diff_mm = round(max_w - tolerable_limit, 4)
        ratio = round(max_w / tolerable_limit, 3) if tolerable_limit > 0 else 1.0

        if max_w <= tolerable_limit:
            width_status = "within_tolerable_limit"
            status_desc = (
                f"Maximum crack width ({max_w:.2f} mm) is within the standard tolerable "
                f"limit of {tolerable_limit:.2f} mm for {exposure.replace('_', ' ')} exposure "
                f"(ACI 224R-01 Table 4.1)."
            )
        elif max_w <= 1.5 * tolerable_limit:
            width_status = "exceeds_tolerable_limit"
            status_desc = (
                f"Maximum crack width ({max_w:.2f} mm) exceeds the standard tolerable limit "
                f"of {tolerable_limit:.2f} mm by {diff_mm:.2f} mm for {exposure.replace('_', ' ')} "
                f"exposure (ACI 224R-01 / IS 456)."
            )
        else:
            width_status = "significantly_exceeds_limit"
            status_desc = (
                f"Maximum crack width ({max_w:.2f} mm) significantly exceeds the standard "
                f"tolerable limit of {tolerable_limit:.2f} mm ({ratio:.1f}x threshold) for "
                f"{exposure.replace('_', ' ')} exposure (ACI 224R-01 / IS 456)."
            )

        tolerable_width_assessment = {
            "standard_applied": "ACI 224R-01 Table 4.1 / IS 456:2000 Clause 35.3.2",
            "tolerable_limit_mm": tolerable_limit,
            "measured_max_width_mm": max_w,
            "difference_mm": diff_mm,
            "width_to_limit_ratio": ratio,
            "status": width_status,
            "description": status_desc,
            "references": ["ACI_224R_01", "IS_456_2000", "EN_1992_1_1"],
        }
    else:
        tolerable_width_assessment = {
            "standard_applied": "ACI 224R-01 Table 4.1 / IS 456:2000 Clause 35.3.2",
            "tolerable_limit_mm": tolerable_limit,
            "measured_max_width_mm": None,
            "difference_mm": None,
            "width_to_limit_ratio": None,
            "status": "uncalibrated_guidance_only",
            "description": (
                f"Uncalibrated image (pixel measurements only). Standard tolerable limit for "
                f"{exposure.replace('_', ' ')} exposure is {tolerable_limit:.2f} mm. "
                "Quantitative standard comparison cannot be performed without physical scale calibration."
            ),
            "references": ["ACI_224R_01", "IS_456_2000"],
        }

    # 4. Water Ingress & Seepage Implications
    water_mechanisms: List[str] = []
    water_implications: List[str] = []

    if not is_calibrated:
        water_risk = "uncalibrated_qualitative"
        water_mechanisms.append(
            "Capillary suction enables moisture entry along surface micro-cracks; "
            "hydrostatic or gravitational flow dominates wider apertures."
        )
        water_implications.append(
            "Uncalibrated surface fissure. Ingress severity depends on physical width, "
            "crack depth through the member, and environmental moisture head."
        )
    elif is_exposure_unknown:
        water_risk = "exposure_unknown"
        water_mechanisms.append(
            "Capillary suction and moisture transport depend on both crack aperture and whether the "
            "member faces interior dry air, outdoor rain, chlorides, or standing water."
        )
        water_implications.append(
            "Environmental exposure is unknown; confirm whether the crack is exposed to rain, "
            "damp soil, or standing water before assessing seepage severity."
        )
    elif max_w < 0.10:
        water_risk = "low"
        water_mechanisms.append(
            "Micro-crack width is below 0.10 mm. Under continuous moist conditions, "
            "autogenous healing (calcite precipitation from unhydrated cement particles) "
            "may naturally seal the fracture if water flow is slow (CIRIA C766)."
        )
        water_implications.append(
            "Liquid percolation risk is low under ambient gravity runoff, though capillary "
            "vapor absorption remains possible."
        )
    elif max_w <= tolerable_limit:
        water_risk = "moderate"
        water_mechanisms.append(
            "Capillary sorption draws liquid water into the concrete cover zone. "
            "Moisture migration dissolves soluble calcium hydroxide (free lime), which "
            "migrates to the surface upon drying, forming calcium carbonate efflorescence."
        )
        water_implications.append(
            "Elevated dampness risk during driving rain or sustained humidity. "
            "Aesthetic discoloration and localized moisture retention expected."
        )
    else:
        water_risk = "high"
        water_mechanisms.append(
            "Crack aperture exceeds the serviceability threshold. Gravity and hydrostatic "
            "flow can bypass the protective concrete cover, establishing direct hydraulic "
            "connectivity to embedded reinforcement and internal voids."
        )
        water_implications.append(
            "High seepage vulnerability. For liquid-retaining structures, active leaking "
            "and continuous leaching of hydration products can degrade concrete matrix density."
        )

    if exposure == "water_retaining":
        water_implications.append(
            "Water-retaining structures: Hydrostatic head accelerates seepage rates through "
            "interconnected cracks, risking fluid loss and internal matrix leaching."
        )
    if has_dampness:
        water_implications.append(
            "Observation confirmed: Active dampness or efflorescence indicates established "
            "moisture transport through the crack path."
        )

    water_ingress = {
        "risk_level": water_risk,
        "mechanisms": water_mechanisms,
        "implications": water_implications,
        "references": ["ACI_224R_01", "CIRIA_C766"],
    }

    # 5. Reinforcement Corrosion Mechanisms
    corrosion_mechanisms: List[str] = []
    corrosion_implications: List[str] = []

    if not is_calibrated:
        corrosion_risk = "uncalibrated_qualitative"
        corrosion_mechanisms.append(
            "Surface cracks act as preferential conduits for carbon dioxide (CO2) and "
            "chlorides, accelerating the breakdown of the steel passivation layer."
        )
        corrosion_implications.append(
            "Corrosion initiation rate is heavily dependent on actual crack width, cover thickness, "
            "and local chemical exposure (chlorides/sulfates)."
        )
    elif is_exposure_unknown:
        corrosion_risk = "exposure_unknown"
        corrosion_mechanisms.append(
            "Reinforcement corrosion risk depends strongly on environmental moisture, carbonation, "
            "and chloride exposure, which were marked as unknown."
        )
        corrosion_implications.append(
            "Confirm environmental exposure conditions before evaluating corrosion incubation or "
            "serviceability compliance."
        )
    else:
        # Calibrated corrosion evaluation
        if exposure == "dry_interior":
            if max_w <= tolerable_limit:
                corrosion_risk = "low"
            else:
                corrosion_risk = "moderate"
            corrosion_mechanisms.append(
                "In dry interior environments (relative humidity < 60%), low electrolyte "
                "availability severely restricts galvanic corrosion cell activity even if carbonation penetrates."
            )
            corrosion_implications.append(
                "Active rebar corrosion risk is low in dry ambient conditions unless intermittent "
                "plumbing leaks or condensation cycles occur."
            )
        elif exposure in ("humid_outdoor", "water_retaining"):
            if max_w <= tolerable_limit:
                corrosion_risk = "moderate"
                corrosion_mechanisms.append(
                    "Atmospheric carbonation proceeds along crack flanks. Dissolved CO2 neutralizes "
                    "pore water alkalinity (reducing pH below ~9.0), depassivating the steel's protective "
                    "gamma-Fe2O3 layer over time."
                )
                corrosion_implications.append(
                    "Corrosion incubation phase in progress. Periodic wetting and drying cycles "
                    "facilitate oxygen diffusion, sustaining electro-chemical oxidation."
                )
            else:
                corrosion_risk = "high"
                corrosion_mechanisms.append(
                    "Wide crack aperture permits rapid penetration of carbonation front and moisture directly "
                    "to the reinforcement layer, bypassing uncracked cover protection."
                )
                corrosion_implications.append(
                    "High probability of active reinforcement depassivation. Accelerated rust generation "
                    "threatens structural rebar cross-section."
                )
        else:  # marine_chemical
            corrosion_risk = "high"
            corrosion_mechanisms.append(
                "Aggressive marine chlorides (Cl-) rapidly penetrate through the crack aperture. "
                "Chloride ions destroy the passive film even in alkaline concrete (critical chloride "
                "threshold ~0.2–0.4% by weight of cement), initiating aggressive localized pitting corrosion."
            )
            corrosion_implications.append(
                "Extreme corrosion vulnerability. Localized pitting corrosion severely reduces rebar "
                "tensile ductility and can cause sudden rebar rupture under service fatigue."
            )

    if has_rust_stain:
        corrosion_risk = "high"
        corrosion_implications.append(
            "Observation confirmed: Surface rust bleeding confirms active subterranean corrosion "
            "of embedded steel and ferrous migration along the crack path."
        )

    reinforcement_corrosion = {
        "risk_level": corrosion_risk,
        "mechanisms": corrosion_mechanisms,
        "implications": corrosion_implications,
        "references": ["ACI_224R_01", "IS_456_2000", "EN_1992_1_1", "ACI_201_2R"],
    }

    # 6. Progressive Deterioration & Spalling Mechanisms
    deterioration_mechanisms: List[str] = []
    deterioration_implications: List[str] = []

    # Spalling mechanics: Volumetric expansion of rust products
    deterioration_mechanisms.append(
        "Volumetric rust expansion: Iron oxidation products (Fe(OH)2, Fe(OH)3, Fe2O3·H2O) "
        "occupy 2.0 to 6.5 times the volume of the original steel. This volumetric expansion generates "
        "radial tensile hoop stresses within the surrounding concrete cover."
    )

    if not is_calibrated:
        spall_risk = "uncalibrated_qualitative"
        freeze_thaw_risk = "uncalibrated_qualitative" if exposure != "dry_interior" else "low"
        deterioration_implications.append(
            "If internal expansion exceeds concrete tensile capacity (~2–3 MPa), longitudinal cover "
            "cracking will progress to delamination and spalling."
        )
    elif max_w < 0.20 and not has_rust_stain:
        spall_risk = "low"
        freeze_thaw_risk = "low" if exposure == "dry_interior" else "moderate"
        deterioration_implications.append(
            "Minimal immediate spalling hazard. Cover stress levels remain low assuming "
            "absence of pre-existing rebar corrosion."
        )
    elif is_exposure_unknown:
        spall_risk = "exposure_unknown"
        freeze_thaw_risk = "exposure_unknown"
        deterioration_implications.append(
            "Environmental exposure is unknown; confirm moisture and freeze-thaw exposure before assessing spalling progression."
        )
    elif max_w <= tolerable_limit and not has_rust_stain:
        spall_risk = "moderate"
        freeze_thaw_risk = "moderate" if exposure != "dry_interior" else "low"
        deterioration_implications.append(
            "Developing risk of cover delamination over multi-year horizon under sustained "
            "environmental moisture cycles."
        )
    else:
        spall_risk = "high"
        freeze_thaw_risk = "high" if exposure != "dry_interior" else "low"
        deterioration_implications.append(
            "High spalling vulnerability. Continued internal hoop stress can induce complete detachment "
            "of the concrete cover slab, exposing reinforcing bars directly to the atmosphere."
        )

    if exposure != "dry_interior":
        deterioration_mechanisms.append(
            "Freeze-thaw cycling: Water trapped in surface fractures expands by ~9% upon freezing. "
            "Cyclic hydraulic expansion wedges crack walls apart, extending micro-crack tips deeper."
        )

    if has_spalling:
        spall_risk = "high"
        deterioration_implications.append(
            "Observation confirmed: Active spalling or delamination detected. Concrete cover has lost "
            "cohesive bond with reinforcement."
        )

    progressive_deterioration = {
        "spalling_risk": spall_risk,
        "freeze_thaw_risk": freeze_thaw_risk,
        "mechanisms": deterioration_mechanisms,
        "implications": deterioration_implications,
        "references": ["ACI_201_2R", "ACI_224R_01"],
    }

    # 7. Structural & Orientation Mechanisms
    struct_causes: List[str] = []
    struct_significance: List[str] = []

    if orient_type == "Horizontal":
        struct_causes.append(
            "Multiple potential causes: geometric orientation alone cannot distinguish between flexural tension, "
            "plastic settlement, or construction joint behavior without structural element identification and load history."
        )
        struct_causes.append(
            "Possible flexural tension: Flexural tensile strain on the tension face of bending members (e.g. beam soffits, slab mid-spans)."
        )
        struct_causes.append(
            "Possible plastic settlement: Horizontal plastic settlement cracks developing over longitudinal top reinforcing bars in deep pours."
        )
        struct_causes.append(
            "Possible joint movement: Thermal or drying shrinkage along horizontal construction joints."
        )
        struct_significance.append(
            "Flexural cracks perpendicular to the member axis are common in reinforced concrete under design service "
            "loads. If calibrated width is within tolerable limits, the crack generally reflects normal flexural tension "
            "action; excessive width indicates potential section overload or insufficient tensile reinforcement."
        )
    elif orient_type == "Vertical":
        struct_causes.append(
            "Multiple potential causes: geometric orientation alone cannot distinguish between restrained drying shrinkage, "
            "thermal contraction, or compressive splitting without structural element identification and boundary conditions."
        )
        struct_causes.append(
            "Possible restrained shrinkage: Restrained drying shrinkage or thermal contraction in walls, slabs, or continuous grade beams."
        )
        struct_causes.append(
            "Possible compressive splitting: Lateral bursting / splitting tension in columns or piers under high axial compressive stress."
        )
        struct_significance.append(
            "In walls and retaining structures, vertical cracks typically reflect restrained shrinkage during early curing. "
            "However, in primary compressive columns or load-bearing piers, vertical splitting cracks indicate lateral Poisson "
            "strain and compressive distress, which is a serious structural stability concern."
        )
    elif orient_type == "Diagonal":
        struct_causes.append(
            "Multiple potential causes: geometric inclination alone cannot distinguish between shear distress, torsion, "
            "restrained shrinkage, or settlement without structural element identification and crack-pattern evidence."
        )
        struct_causes.append(
            "Possible principal diagonal tension arising from combined shear and flexure, commonly located near beam supports or load transfer points."
        )
        struct_causes.append(
            "Possible torsional shear stresses in members subjected to eccentric loading."
        )
        struct_causes.append(
            "Possible differential foundation settlement inducing in-plane racking distress in masonry or concrete infill walls."
        )
        struct_significance.append(
            "Geometric orientation only: Dominant PCA angle reflects 2D surface trajectory (~15° to ~75° from horizontal), not a confirmed structural diagnosis."
        )
        struct_significance.append(
            "Potential shear concern: Diagonal cracks in structural members can indicate principal tensile stress under shear action, which is critical due to brittle failure modes. However, orientation alone does not confirm shear distress or exclude non-structural causes."
        )
        struct_significance.append(
            "Pattern distinction: Geometric inclination alone does not indicate map cracking, plastic shrinkage, alkali-silica reaction (ASR), or thermal shock without crack-pattern evidence."
        )
    else:  # Undetermined / Multi-directional
        if has_pattern_evidence:
            struct_causes.append(
                "Multi-directional crack network noted in inspection observations: Potential non-structural mechanisms include "
                "early-age plastic shrinkage, drying shrinkage, or material durability distress (such as alkali-silica reaction or thermal shock)."
            )
            struct_significance.append(
                "Interconnected or multi-directional cracking reported in field observations indicates volumetric surface contraction or internal "
                "chemical distress rather than a single unidirectional load path. Field petrographic analysis is recommended to confirm cause."
            )
        else:
            struct_causes.append(
                "Multiple potential causes: geometric orientation alone is inconclusive and cannot distinguish between shrinkage, "
                "thermal effects, construction joints, or load-induced stress without structural and crack-pattern evidence."
            )
            struct_significance.append(
                "Orientation undetermined: Visible 2D surface geometry does not show a single dominant directional axis. "
                "Crack-pattern evidence (such as interconnected polygonal network mapping or petrographic data) is unavailable from orientation alone; "
                "material degradation mechanisms (e.g. ASR or thermal shock) cannot be inferred without field pattern evidence."
            )

    struct_significance.append(
        "Note: Orientation analysis is inferred from visible 2D surface geometry. Definite structural load-path "
        "determination requires structural drawings, boundary constraints, and live load history."
    )

    structural_mechanisms = {
        "orientation_type": orient_type,
        "dominant_angle_deg": orient_deg,
        "possible_causes": struct_causes,
        "structural_significance": struct_significance,
        "references": ["ACI_224_1R"],
    }

    # 8. Overall Risk Category Stratification
    if not is_calibrated:
        overall_risk = "uncalibrated_screening"
    elif is_exposure_unknown:
        overall_risk = "exposure_unknown"
    elif orient_type == "Diagonal" and max_w > tolerable_limit:
        overall_risk = "high_concern"
    elif max_w > 1.5 * tolerable_limit or has_spalling or (exposure == "marine_chemical" and max_w > tolerable_limit):
        overall_risk = "high_concern"
    elif max_w > tolerable_limit or orient_type == "Diagonal" or has_rust_stain:
        overall_risk = "elevated"
    elif max_w > 0.5 * tolerable_limit or exposure in ("humid_outdoor", "water_retaining"):
        overall_risk = "moderate"
    else:
        overall_risk = "low"

    # 9. Recommended Next Inspection / Professional Review Steps
    recommendations: List[str] = []

    if not is_calibrated:
        recommendations.append(
            "Scale calibration: Re-photograph the crack with an ArUco marker or physical millimeter scale in the crack plane "
            "to establish verified physical dimensions."
        )

    recommendations.append(
        "Monitoring: Install a calibrated mechanical crack monitor (e.g. Avongard tell-tale gauge or demec strain gauge) "
        "to determine if the crack is actively moving with temperature/live load or dormant."
    )

    if is_exposure_unknown:
        recommendations.append(
            "Exposure confirmation: Specify the environmental exposure condition (dry interior, "
            "humid outdoor, marine/chemical, or water-retaining) to enable ACI 224R-01 / IS 456 limit checks."
        )

    if orient_type == "Diagonal":
        recommendations.append(
            "Shear distress priority: Given the diagonal geometric orientation, arrange a visual and structural review by "
            "a licensed structural engineer to evaluate shear capacity near supports."
        )
    elif is_calibrated and tolerable_limit is not None and max_w > tolerable_limit:
        recommendations.append(
            "Engineering review: Calibrated width exceeds serviceability thresholds. Request a formal condition assessment "
            "from a qualified civil/structural engineer."
        )

    if exposure in ("marine_chemical", "water_retaining") or has_dampness or has_rust_stain:
        recommendations.append(
            "Non-destructive testing (NDT): Conduct an electromagnetic covermeter scan to verify concrete cover thickness "
            "and half-cell potential mapping (ASTM C876) to detect active rebar corrosion."
        )
        recommendations.append(
            "Waterproofing & remediation: Investigate source of water ingress and consider crack injection (epoxy for structural "
            "dormant cracks, polyurethane for active water-bearing leaks) per ACI 224.1R."
        )
    else:
        recommendations.append(
            "Periodic re-inspection: Re-evaluate at 3 to 6 month intervals to track environmental degradation and crack tip propagation."
        )

    # 10. Compile final deterministic result payload
    return {
        "evaluation_version": "1.0",
        "exposure_condition": exposure,
        "calibration_status": "calibrated" if is_calibrated else "uncalibrated",
        "observed_facts": observed_facts,
        "tolerable_width_assessment": tolerable_width_assessment,
        "water_ingress": water_ingress,
        "reinforcement_corrosion": reinforcement_corrosion,
        "progressive_deterioration": progressive_deterioration,
        "structural_mechanisms": structural_mechanisms,
        "overall_risk_category": overall_risk,
        "recommendations": recommendations,
        "uncertainty_and_limitations": list(SAFETY_DISCLAIMERS),
        "engineering_references": ENGINEERING_REFERENCES,
    }
