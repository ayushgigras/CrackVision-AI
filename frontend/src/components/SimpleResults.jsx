import React, { useState } from 'react';
import {
  getSimpleNextSteps,
  t,
  translateReliabilityFlags,
  translateRiskCategory,
} from '../i18n/translations';
import SafetyNotice from './SafetyNotice';

export default function SimpleResults({
  lang,
  result,
  isUncertainLocation,
  isGeneratingPdf,
  onDownloadPdf,
  onReset,
}) {
  const [imageTab, setImageTab] = useState('overlay');
  const summary = result?.summary || {};
  const calibration = summary.calibration || {};
  const isCalibrated = Boolean(calibration.is_calibrated);
  const crackPixels = Number(summary.crack_pixels || 0);
  const reliability = summary.reliability || null;
  const relState = reliability?.status || (crackPixels > 0 ? 'crack_like_detected' : 'no_reliable_crack_detected');
  const measurementsSuppressed = Boolean(
    reliability?.measurements_suppressed_in_primary_view ||
    relState !== 'crack_like_detected'
  );
  const hasCrack = crackPixels > 0 && !measurementsSuppressed;
  const riskCategory = result?.consequences?.overall_risk_category;
  const backendExposureUnknown = result?.consequences?.exposure_condition === 'unknown';
  const exposureUnknown = Boolean(isUncertainLocation || backendExposureUnknown);
  const autoSelection = summary.auto_selection;

  const relLabel = reliability
    ? (lang === 'hi' ? reliability.label_hi : reliability.label_en)
    : (hasCrack ? t(lang, 'res_crack_detected') : t(lang, 'res_no_crack'));
  const relGuidance = reliability
    ? (lang === 'hi' ? reliability.guidance_hi : reliability.guidance_en)
    : (!hasCrack ? t(lang, 'res_no_crack_desc') : '');
  const relSafety = reliability
    ? (lang === 'hi' ? reliability.safety_notice_hi : reliability.safety_notice_en)
    : '';
  const relReasons = translateReliabilityFlags(lang, reliability?.flags);

  const nextSteps =
    relState === 'crack_like_detected'
      ? getSimpleNextSteps(lang, result, exposureUnknown)
      : [
          relGuidance || t(lang, 'res_no_crack_desc'),
          relSafety || t(lang, 'step_no_crack_2'),
        ];

  const fmt = (val, decimals = 2) => {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
    return Number(val).toFixed(decimals);
  };

  const hasTiltWarning =
    calibration.calibration_quality === 'moderate_tilt' ||
    calibration.calibration_quality === 'poor' ||
    (Array.isArray(calibration.warnings) && calibration.warnings.length > 0);

  // Dedicated bilingual rejection screen for unsuitable_input
  if (relState === 'unsuitable_input') {
    return (
      <div className="results-wrapper">
        <div className="status-banner none" role="alert">
          <div className="status-banner-main">
            <strong>{relLabel}</strong>
          </div>
          {relReasons && (
            <p className="status-banner-desc" style={{ marginTop: '6px' }}>
              <strong>{t(lang, 'rej_reason_lbl')}:</strong> {relReasons}
            </p>
          )}
          {relGuidance && (
            <p className="status-banner-desc" style={{ marginTop: '6px' }}>
              {relGuidance}
            </p>
          )}
          {relSafety && (
            <p className="muted-note" style={{ marginTop: '6px' }}>
              {relSafety}
            </p>
          )}
        </div>

        {result?.visuals?.original && (
          <div className="visual-viewer-card">
            <div className="viewer-canvas">
              <img
                src={result.visuals.original}
                alt={t(lang, 'tab_original')}
                className="viewer-canvas-img"
              />
            </div>
            <div className="viewer-note-bar">{t(lang, 'tab_original')}</div>
          </div>
        )}

        <SafetyNotice lang={lang} />

        <div className="simple-bottom-actions">
          <button type="button" className="btn-primary" onClick={onReset}>
            {t(lang, 'btn_retake_upload')}
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="results-wrapper">
      {/* 1. Detection Status Banner */}
      <div className={`status-banner ${relState === 'crack_like_detected' ? 'detected' : 'none'}`}>
        <div className="status-banner-main">
          <strong>{relLabel}</strong>
          {hasCrack && (
            <span className="risk-pill risk-neutral">
              {translateRiskCategory(lang, riskCategory, exposureUnknown)}
            </span>
          )}
        </div>
        {relGuidance && <p className="status-banner-desc">{relGuidance}</p>}
        {relSafety && <p className="muted-note" style={{ marginTop: '6px' }}>{relSafety}</p>}
        {autoSelection?.selected_profile && (
          <p className="muted-note" style={{ marginTop: '4px' }}>
            {t(lang, 'auto_selected_lbl')}: <strong>{autoSelection.selected_profile}</strong>
          </p>
        )}
      </div>

      {/* 2. Highlighted / Original Image Switcher */}
      <div className="visual-viewer-card">
        <div className="simple-image-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={imageTab === 'overlay'}
            className={`tab-btn ${imageTab === 'overlay' ? 'active' : ''}`}
            onClick={() => setImageTab('overlay')}
          >
            {t(lang, 'tab_highlighted')}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={imageTab === 'original'}
            className={`tab-btn ${imageTab === 'original' ? 'active' : ''}`}
            onClick={() => setImageTab('original')}
          >
            {t(lang, 'tab_original')}
          </button>
        </div>

        <div className="viewer-canvas">
          {result?.visuals?.overlay && (
            <img
              src={result.visuals.overlay}
              alt={t(lang, 'tab_highlighted')}
              className="viewer-canvas-img"
              style={{ display: imageTab === 'overlay' ? 'block' : 'none' }}
            />
          )}
          {(imageTab === 'original') && result?.visuals?.original && (
            <img
              src={result.visuals.original}
              alt={t(lang, 'tab_original')}
              className="viewer-canvas-img"
            />
          )}
        </div>
        <div className="viewer-note-bar">{t(lang, 'highlight_note')}</div>
      </div>

      {/* 3. Display Width & Length Cards (withheld when reliability screening does not confirm crack) */}
      <div className="card">
        {measurementsSuppressed ? (
          <div className="notice-inline warn">
            <strong>{relLabel}:</strong> {t(lang, 'rel_withheld_banner')}
          </div>
        ) : (
        <div className="simple-metrics-grid">
          <div className={`simple-metric-box ${hasCrack ? 'highlight' : ''}`}>
            <span className="metric-label">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" aria-hidden="true" style={{ verticalAlign: 'middle', marginRight: '5px' }}>
                <path d="M5 12h14M8 9l-3 3 3 3M16 9l3 3-3 3" />
              </svg>
              {t(lang, 'est_max_width')}
            </span>
            <div className="metric-primary-val">
              {isCalibrated && summary.max_width_mm !== undefined ? (
                <>
                  {fmt(summary.max_width_mm, 2)} <span className="metric-unit">mm</span>
                </>
              ) : (
                <>
                  {fmt(summary.max_width_px, 1)} <span className="metric-unit">px</span>
                </>
              )}
            </div>
          </div>

          <div className="simple-metric-box">
            <span className="metric-label">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" aria-hidden="true" style={{ verticalAlign: 'middle', marginRight: '5px' }}>
                <path d="M4 20L20 4M9 4h11v11" />
              </svg>
              {t(lang, 'est_total_length')}
            </span>
            <div className="metric-primary-val">
              {isCalibrated && summary.total_length_mm !== undefined ? (
                <>
                  {fmt(summary.total_length_mm, 1)} <span className="metric-unit">mm</span>
                </>
              ) : (
                <>
                  {fmt(summary.total_length_px, 1)} <span className="metric-unit">px</span>
                </>
              )}
            </div>
          </div>
        </div>
        )}

        {!measurementsSuppressed && (
          isCalibrated ? (
            <p className="muted-note">{t(lang, 'cal_uncertainty_note')}</p>
          ) : (
            <div className="notice-inline warn" style={{ marginTop: '12px' }}>
              <strong>{t(lang, 'uncal_title')}:</strong> {t(lang, 'uncal_desc')}
            </div>
          )
        )}

        {!measurementsSuppressed && hasTiltWarning && (
          <div className="notice-inline warn" style={{ marginTop: '10px' }}>
            {t(lang, 'cal_tilt_warn')}
          </div>
        )}
        {!measurementsSuppressed && exposureUnknown && (
          <div className="notice-inline info" style={{ marginTop: '10px' }}>
            {t(lang, 'exposure_uncertain_note')}
          </div>
        )}
      </div>

      {/* 4. Practical Next Steps */}
      <div className="card">
        <h3 className="card-title">{t(lang, 'next_steps_title')}</h3>
        <ul className="next-steps-list">
          {nextSteps.map((step, i) => (
            <li key={i}>{step}</li>
          ))}
        </ul>
      </div>

      {/* 5. Mandatory Safety Notice */}
      <SafetyNotice lang={lang} />

      {/* 6. Report & Next Inspection Actions */}
      <div className="simple-bottom-actions">
        <button
          type="button"
          className="btn-secondary"
          onClick={() => onDownloadPdf(result)}
          disabled={isGeneratingPdf}
        >
          {isGeneratingPdf ? t(lang, 'btn_generating_pdf') : t(lang, 'btn_download_pdf_en')}
        </button>
        <button type="button" className="btn-primary" onClick={onReset}>
          {t(lang, 'btn_scan_another')}
        </button>
      </div>
    </div>
  );
}
