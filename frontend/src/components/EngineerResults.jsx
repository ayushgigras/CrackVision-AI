import React, { useState } from 'react';
import {
  t,
  translateCalibrationQuality,
  translateCalibrationStatus,
  translateOrientation,
  translateRiskCategory,
  translateRiskLevel,
  translateTolerableStatus,
} from '../i18n/translations';
import BackendDiagnostics from './BackendDiagnostics';
import SafetyNotice from './SafetyNotice';

export default function EngineerResults({
  lang,
  result,
  serverInfo,
  backendStatus,
  activeVisualTab,
  onTabChange,
  zoomLevel,
  panPosition,
  isDragging,
  onZoomIn,
  onZoomOut,
  onFitScreen,
  onDownloadPng,
  onMouseDown,
  onMouseMove,
  onMouseUp,
  onTouchStart,
  onTouchMove,
  onTouchEnd,
  isGeneratingPdf,
  isExportingCsv,
  onDownloadPdf,
  onDownloadCsv,
  onDiagnosticOverride,
  onReset,
}) {
  const [showReferences, setShowReferences] = useState(false);
  const [visitedByAnalysis, setVisitedByAnalysis] = useState({});
  const aidKey = result?.analysis_id || 'cur';
  const visitedTabs = React.useMemo(() => {
    const base = visitedByAnalysis[aidKey] || ['overlay'];
    return activeVisualTab && !base.includes(activeVisualTab) ? [...base, activeVisualTab] : base;
  }, [visitedByAnalysis, aidKey, activeVisualTab]);

  const summary = result?.summary || {};
  const calibration = summary.calibration || {};
  const isCalibrated = Boolean(calibration.is_calibrated);
  const consequences = result?.consequences;
  const reliability = summary.reliability || null;
  const autoSelection = summary.auto_selection || null;
  const segmentationSkipped = summary.gap_closing_method === 'skipped_unsuitable_input';
  const measurementsSuppressed = Boolean(
    reliability?.measurements_suppressed_in_primary_view ||
    (reliability?.status && reliability.status !== 'crack_like_detected')
  );

  const fmt = (num, decimals = 2) => {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return '—';
    return Number(num).toFixed(decimals);
  };

  const visualTabs = [
    { id: 'original', label: t(lang, 'vtab_original') },
    { id: 'overlay', label: t(lang, 'vtab_overlay') },
    { id: 'crack_mask', label: t(lang, 'vtab_crack_mask') },
    { id: 'width_heatmap', label: t(lang, 'vtab_width_heatmap') },
    { id: 'length_map', label: t(lang, 'vtab_length_map') },
    { id: 'orientation_map', label: t(lang, 'vtab_orientation_map') },
  ];
  if (result?.visuals?.rectified_marker) {
    visualTabs.push({ id: 'rectified_marker', label: t(lang, 'vtab_rectified_marker') });
  }

  const activeTabLabel = visualTabs.find((vt) => vt.id === activeVisualTab)?.label || activeVisualTab;

  return (
    <div className="results-wrapper engineer-results">
      {/* Classification Header */}
      <div className="classification-banner">
        <div className="classification-info">
          <span className="classification-label">{t(lang, 'lbl_orientation')}</span>
          <span className="classification-value">
            {segmentationSkipped
              ? t(lang, 'lbl_not_measured')
              : `${translateOrientation(lang, summary.dominant_type)} (${fmt(summary.dominant_angle_deg, 1)}°)`}
          </span>
        </div>
        {consequences && (
          <span className="risk-pill risk-neutral">
            {translateRiskCategory(lang, consequences.overall_risk_category)}
          </span>
        )}
      </div>

      {/* Reliability & Auto-Profile Screening Banners */}
      {reliability && (
        <section className={`card reliability-card state-${reliability.status}`} style={{ marginBottom: '16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
            <strong>
              {t(lang, 'rel_section_title')}: {lang === 'hi' ? reliability.label_hi : reliability.label_en}
            </strong>
            {Array.isArray(reliability.flags) && reliability.flags.length > 0 && (
              <span className="muted-note">
                {t(lang, 'rel_flags_lbl')}: {reliability.flags.join(', ')}
              </span>
            )}
          </div>
          <p className="muted-note" style={{ marginTop: '6px' }}>
            {lang === 'hi' ? reliability.guidance_hi : reliability.guidance_en}
          </p>
          <p className="muted-note" style={{ marginTop: '4px' }}>
            {lang === 'hi' ? reliability.safety_notice_hi : reliability.safety_notice_en}
          </p>
          {reliability.ml_classification && (
            <p className="muted-note" style={{ marginTop: '6px' }}>
              <strong>{t(lang, 'ml_gate_lbl')}:</strong>{' '}
              {reliability.ml_classification.available ? (
                <>
                  {reliability.ml_classification.decision_class}
                  {' | '}
                  {t(lang, 'ml_score_lbl')}: {fmt(reliability.ml_classification.calibrated_score, 4)}
                  {' | '}
                  {t(lang, 'ml_time_lbl')}: {fmt(reliability.ml_classification.inference_ms, 1)} ms
                </>
              ) : (
                reliability.ml_classification.error || 'Unavailable'
              )}
            </p>
          )}
          {measurementsSuppressed && (
            <div className="notice-inline warn" style={{ marginTop: '8px' }}>
              {t(lang, 'rel_eng_diag_title')}
            </div>
          )}
          {reliability.status === 'unsuitable_input' &&
            Array.isArray(reliability.flags) &&
            reliability.flags.includes('ml_non_concrete_unsuitable') &&
            !reliability.flags.includes('prominent_face_detected') &&
            !reliability.flags.includes('unsuitable_image_quality') &&
            !reliability.flags.includes('heterogeneous_non_concrete_scene') &&
            onDiagnosticOverride && (
              <div style={{ marginTop: '10px' }}>
                <button type="button" className="btn-secondary" onClick={onDiagnosticOverride}>
                  {t(lang, 'btn_diagnostic_override')}
                </button>
              </div>
            )}
        </section>
      )}

      {autoSelection && (
        <section className="card" style={{ marginBottom: '16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
            <span>
              <strong>{t(lang, 'auto_selected_lbl')}:</strong> {autoSelection.selected_profile}
              {autoSelection.fallback_used && ` (${t(lang, 'auto_fallback_lbl')}: ${autoSelection.fallback_from})`}
            </span>
          </div>
          <p className="muted-note" style={{ marginTop: '4px' }}>
            <strong>{t(lang, 'auto_rationale_lbl')}:</strong> {autoSelection.rationale}
          </p>
        </section>
      )}

      {/* Responsive 2-column grid on desktop for Overview + Visuals */}
      <div className="eng-two-col">
        {/* A. Measurement Overview */}
        <section className="card">
          <h3 className="section-heading">
            {segmentationSkipped
              ? t(lang, 'lbl_seg_skipped')
              : measurementsSuppressed
                ? t(lang, 'rel_eng_diag_title')
                : t(lang, 'sec_overview')}
          </h3>
          <div className="metrics-grid">
            <div className="metric-card highlight">
              <div className="metric-header">{t(lang, 'lbl_max_width')}</div>
              <div className="metric-primary-val">
                {segmentationSkipped ? (
                  t(lang, 'lbl_not_measured')
                ) : isCalibrated && summary.max_width_mm !== undefined ? (
                  <>
                    {fmt(summary.max_width_mm, 2)} <span className="metric-unit">mm</span>
                  </>
                ) : (
                  <>
                    {fmt(summary.max_width_px, 1)} <span className="metric-unit">px</span>
                  </>
                )}
              </div>
              <div className="metric-secondary-val">
                {segmentationSkipped
                  ? t(lang, 'lbl_seg_skipped')
                  : isCalibrated
                    ? `${fmt(summary.max_width_px, 1)} px`
                    : t(lang, 'lbl_uncalibrated_short')}
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-header">{t(lang, 'lbl_total_length')}</div>
              <div className="metric-primary-val">
                {segmentationSkipped ? (
                  t(lang, 'lbl_not_measured')
                ) : isCalibrated && summary.total_length_mm !== undefined ? (
                  <>
                    {fmt(summary.total_length_mm, 1)} <span className="metric-unit">mm</span>
                  </>
                ) : (
                  <>
                    {fmt(summary.total_length_px, 1)} <span className="metric-unit">px</span>
                  </>
                )}
              </div>
              <div className="metric-secondary-val">
                {segmentationSkipped
                  ? t(lang, 'lbl_not_measured')
                  : isCalibrated
                    ? `${fmt(summary.total_length_px, 1)} px`
                    : `${summary.component_count ?? 0} ${t(lang, 'lbl_components')}`}
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-header">{t(lang, 'lbl_mean_width')}</div>
              <div className="metric-primary-val">
                {segmentationSkipped ? (
                  t(lang, 'lbl_not_measured')
                ) : isCalibrated && summary.mean_width_mm !== undefined ? (
                  <>
                    {fmt(summary.mean_width_mm, 2)} <span className="metric-unit">mm</span>
                  </>
                ) : (
                  <>
                    {fmt(summary.mean_width_px, 1)} <span className="metric-unit">px</span>
                  </>
                )}
              </div>
              <div className="metric-secondary-val">
                {segmentationSkipped ? (
                  t(lang, 'lbl_not_measured')
                ) : (
                  <>
                    {t(lang, 'lbl_median_width')}:{' '}
                    {isCalibrated && summary.median_width_mm !== undefined
                      ? `${fmt(summary.median_width_mm, 2)} mm`
                      : `${fmt(summary.median_width_px, 1)} px`}
                  </>
                )}
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-header">{t(lang, 'lbl_coverage')}</div>
              <div className="metric-primary-val">
                {segmentationSkipped ? (
                  t(lang, 'lbl_not_measured')
                ) : (
                  <>
                    {fmt(summary.crack_coverage_percent, 2)} <span className="metric-unit">%</span>
                  </>
                )}
              </div>
              <div className="metric-secondary-val">
                {segmentationSkipped
                  ? t(lang, 'lbl_seg_skipped')
                  : `${Number(summary.crack_pixels || 0).toLocaleString()} px | ${summary.component_count ?? 0} ${t(lang, 'lbl_components')}`}
              </div>
            </div>
          </div>

          <div className="cal-summary-line">
            <span className={isCalibrated ? 'badge-calibrated' : 'badge-uncalibrated'}>
              {isCalibrated ? t(lang, 'hist_cal_mm') : t(lang, 'hist_cal_px')}
            </span>
            <span className="muted-text">
              {isCalibrated
                ? `${fmt(calibration.mm_per_pixel, 4)} mm/px${calibration.marker_id !== null && calibration.marker_id !== undefined ? ` (ArUco ID ${calibration.marker_id})` : ''}`
                : translateCalibrationStatus(lang, calibration.status)}
            </span>
          </div>
        </section>

        {/* B. Image Analysis */}
        <section className="visual-viewer-card">
          <div className="viewer-section-head">
            <h3 className="section-heading">{t(lang, 'sec_visuals')}</h3>
          </div>

          <div className="visual-tabs-scroll" role="tablist">
            {visualTabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={activeVisualTab === tab.id}
                className={`tab-btn ${activeVisualTab === tab.id ? 'active' : ''}`}
                onClick={() => {
                  setVisitedByAnalysis((prev) => {
                    const cur = prev[aidKey] || ['overlay'];
                    return cur.includes(tab.id) ? prev : { ...prev, [aidKey]: [...cur, tab.id] };
                  });
                  onTabChange(tab.id);
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="viewer-controls-bar">
            <div className="viewer-zoom-group">
              <button
                type="button"
                className="control-btn"
                onClick={onZoomOut}
                disabled={zoomLevel <= 0.5}
                aria-label="Zoom Out"
              >
                −
              </button>
              <span className="zoom-indicator">{Math.round(zoomLevel * 100)}%</span>
              <button
                type="button"
                className="control-btn"
                onClick={onZoomIn}
                disabled={zoomLevel >= 3.0}
                aria-label="Zoom In"
              >
                +
              </button>
              <button type="button" className="control-btn" onClick={onFitScreen}>
                {t(lang, 'btn_fit_screen')}
              </button>
            </div>

            <button type="button" className="control-btn" onClick={onDownloadPng}>
              {t(lang, 'btn_download_png')}
            </button>
          </div>

          <div
            className={`viewer-canvas ${zoomLevel > 1.0 ? (isDragging ? 'is-dragging' : 'is-zoomed') : ''}`}
            onMouseDown={onMouseDown}
            onMouseMove={onMouseMove}
            onMouseUp={onMouseUp}
            onMouseLeave={onMouseUp}
            onTouchStart={onTouchStart}
            onTouchMove={onTouchMove}
            onTouchEnd={onTouchEnd}
          >
            {result?.visuals?.[activeVisualTab] ? (
              visitedTabs
                .filter((tabId) => Boolean(result?.visuals?.[tabId]))
                .map((tabId) => {
                  const isActive = tabId === activeVisualTab;
                  const tabMeta = visualTabs.find((vt) => vt.id === tabId);
                  return (
                    <img
                      key={`${result?.analysis_id || 'cur'}_${tabId}`}
                      src={result.visuals[tabId]}
                      alt={tabMeta?.label || activeTabLabel}
                      className="viewer-canvas-img"
                      style={{
                        display: isActive ? 'block' : 'none',
                        transform: isActive
                          ? `scale(${zoomLevel}) translate(${panPosition.x / zoomLevel}px, ${panPosition.y / zoomLevel}px)`
                          : undefined,
                        transition: isDragging ? 'none' : 'transform 0.15s ease-out',
                      }}
                      draggable={false}
                    />
                  );
                })
            ) : (
              <div className="history-empty-state">{t(lang, 'lbl_not_recorded')}</div>
            )}
          </div>

          <div className="viewer-caption">
            <span>
              {result?.dimensions?.width} × {result?.dimensions?.height} px
            </span>
            <span>
              {activeVisualTab === 'length_map'
                ? `${t(lang, 'lbl_total_length')}: ${fmt(summary.total_length_px, 1)} px | ${summary.component_count ?? 0} ${t(lang, 'lbl_components')}`
                : activeVisualTab === 'orientation_map'
                  ? `${translateOrientation(lang, summary.dominant_type)} (${fmt(summary.dominant_angle_deg, 1)}°)`
                  : activeTabLabel}
            </span>
          </div>
        </section>
      </div>

      {/* C. Advanced Measurement Details */}
      <section className="card">
        <h3 className="section-heading">{t(lang, 'sec_advanced')}</h3>
        <div className="facts-grid">
          <div className="facts-item">
            <span className="facts-item-label">{t(lang, 'lbl_observed_len')}</span>
            <span className="facts-item-val">
              {segmentationSkipped
                ? t(lang, 'lbl_not_measured')
                : summary.observed_length_px !== undefined && summary.observed_length_px !== null
                  ? `${fmt(summary.observed_length_px, 1)} px`
                  : t(lang, 'lbl_not_recorded')}
            </span>
          </div>
          <div className="facts-item">
            <span className="facts-item-label">{t(lang, 'lbl_gap_len')}</span>
            <span className="facts-item-val">
              {segmentationSkipped
                ? t(lang, 'lbl_not_measured')
                : summary.reconstructed_gap_length_px !== undefined && summary.reconstructed_gap_length_px !== null
                  ? `${fmt(summary.reconstructed_gap_length_px, 1)} px`
                  : t(lang, 'lbl_not_recorded')}
            </span>
          </div>
          <div className="facts-item">
            <span className="facts-item-label">{t(lang, 'lbl_int_mean_w')}</span>
            <span className="facts-item-val">
              {summary.interior_mean_width_px !== undefined && summary.interior_mean_width_px !== null
                ? `${fmt(summary.interior_mean_width_px, 2)} px`
                : t(lang, 'lbl_not_recorded')}
            </span>
          </div>
          <div className="facts-item">
            <span className="facts-item-label">{t(lang, 'lbl_int_median_w')}</span>
            <span className="facts-item-val">
              {summary.interior_median_width_px !== undefined && summary.interior_median_width_px !== null
                ? `${fmt(summary.interior_median_width_px, 2)} px`
                : t(lang, 'lbl_not_recorded')}
            </span>
          </div>
          <div className="facts-item">
            <span className="facts-item-label">{t(lang, 'lbl_junc_max_w')}</span>
            <span className="facts-item-val">
              {summary.junction_excluded_max_width_px !== undefined && summary.junction_excluded_max_width_px !== null
                ? `${fmt(summary.junction_excluded_max_width_px, 2)} px`
                : t(lang, 'lbl_not_recorded')}
            </span>
          </div>
          <div className="facts-item">
            <span className="facts-item-label">{t(lang, 'lbl_cal_quality')}</span>
            <span className="facts-item-val">
              {translateCalibrationQuality(lang, calibration.calibration_quality)}
            </span>
          </div>
          <div className="facts-item">
            <span className="facts-item-label">{t(lang, 'lbl_plane_rect')}</span>
            <span className="facts-item-val">
              {'plane_rectified' in calibration
                ? (calibration.plane_rectified ? t(lang, 'lbl_yes') : t(lang, 'lbl_no'))
                : t(lang, 'lbl_not_recorded')}
            </span>
          </div>
          {summary.processing_resolution && (
            <>
              <div className="facts-item">
                <span className="facts-item-label">{t(lang, 'lbl_orig_res')}</span>
                <span className="facts-item-val">
                  {summary.processing_resolution.original_width} × {summary.processing_resolution.original_height} px
                </span>
              </div>
              <div className="facts-item">
                <span className="facts-item-label">{t(lang, 'lbl_proc_res')}</span>
                <span className="facts-item-val">
                  {summary.processing_resolution.processing_width} × {summary.processing_resolution.processing_height} px
                  {summary.processing_resolution.was_resized
                    ? ` (×${Number(summary.processing_resolution.resize_scale).toFixed(3)})`
                    : ' (1:1)'}
                </span>
              </div>
            </>
          )}
          {summary.timings_ms?.total_ms !== undefined && (
            <div className="facts-item">
              <span className="facts-item-label">{t(lang, 'lbl_proc_time')}</span>
              <span className="facts-item-val">{fmt(summary.timings_ms.total_ms, 0)} ms</span>
            </div>
          )}
          {summary.morphology_breakdown && (
            <div className="facts-item">
              <span className="facts-item-label">{t(lang, 'lbl_morphology_summary')}</span>
              <span className="facts-item-val" title={summary.morphology_breakdown.disclaimer || ''}>
                {summary.morphology_breakdown.trusted_crack_component_count ?? 0} crack-like /{' '}
                {summary.morphology_breakdown.ambiguous_or_cavity_component_count ?? 0} cavity-or-ambiguous
              </span>
            </div>
          )}
        </div>

        {summary.processing_resolution?.was_resized && (
          <div className="notice-inline warn" style={{ marginTop: '12px' }}>
            {t(lang, 'lbl_resize_notice')}
          </div>
        )}

        {Array.isArray(calibration.warnings) && calibration.warnings.length > 0 && (
          <div className="notice-inline warn" style={{ marginTop: '12px' }}>
            <strong>{t(lang, 'lbl_cal_warnings')}:</strong> {calibration.warnings.join(' ')}
          </div>
        )}
      </section>

      {/* D. Engineering Assessment */}
      <section className="card">
        <h3 className="section-heading">{t(lang, 'sec_assessment')}</h3>
        <SafetyNotice lang={lang} />

        {consequences ? (
          <div className="eng-consequences-stack">
            {consequences.tolerable_width_assessment && (
              <div className="subpanel">
                <div className="subpanel-head">
                  <strong>ACI 224R-01 / IS 456</strong>
                  <span className="risk-pill risk-neutral">
                    {translateTolerableStatus(lang, consequences.tolerable_width_assessment.status)}
                  </span>
                </div>
                {consequences.calibration_status === 'calibrated' &&
                consequences.tolerable_width_assessment.tolerable_limit_mm !== null ? (
                  <div className="facts-grid">
                    <div className="facts-item">
                      <span className="facts-item-label">{t(lang, 'lbl_max_width')}</span>
                      <span className="facts-item-val">
                        {fmt(consequences.tolerable_width_assessment.measured_max_width_mm, 2)} mm
                      </span>
                    </div>
                    <div className="facts-item">
                      <span className="facts-item-label">Tolerable Limit</span>
                      <span className="facts-item-val">
                        {fmt(consequences.tolerable_width_assessment.tolerable_limit_mm, 2)} mm
                      </span>
                    </div>
                    <div className="facts-item">
                      <span className="facts-item-label">Margin</span>
                      <span className="facts-item-val">
                        {fmt(consequences.tolerable_width_assessment.difference_mm, 2)} mm
                      </span>
                    </div>
                    <div className="facts-item">
                      <span className="facts-item-label">Ratio</span>
                      <span className="facts-item-val">
                        {fmt(consequences.tolerable_width_assessment.width_to_limit_ratio, 2)}×
                      </span>
                    </div>
                  </div>
                ) : null}
                <p className="muted-note">{consequences.tolerable_width_assessment.description}</p>
              </div>
            )}

            {consequences.uncertainty_and_limitations?.length > 0 && (
              <div className="subpanel">
                <strong>Uncertainty &amp; Engineering Limitations</strong>
                <ul className="plain-list">
                  {consequences.uncertainty_and_limitations.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}

            <details className="eng-details">
              <summary>Water Ingress, Corrosion, Spalling &amp; Structural Mechanisms</summary>
              <div className="eng-details-body">
                {consequences.water_ingress && (
                  <div className="subpanel">
                    <strong>Water Ingress ({translateRiskLevel(lang, consequences.water_ingress.risk_level)})</strong>
                    <ul className="plain-list">
                      {(consequences.water_ingress.mechanisms || []).map((m, i) => (
                        <li key={i}>{m}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {consequences.reinforcement_corrosion && (
                  <div className="subpanel">
                    <strong>
                      Reinforcement Corrosion ({translateRiskLevel(lang, consequences.reinforcement_corrosion.risk_level)})
                    </strong>
                    <ul className="plain-list">
                      {(consequences.reinforcement_corrosion.mechanisms || []).map((m, i) => (
                        <li key={i}>{m}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {consequences.progressive_deterioration && (
                  <div className="subpanel">
                    <strong>
                      Progressive Deterioration ({translateRiskLevel(lang, consequences.progressive_deterioration.spalling_risk)})
                    </strong>
                    <ul className="plain-list">
                      {(consequences.progressive_deterioration.mechanisms || []).map((m, i) => (
                        <li key={i}>{m}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {consequences.structural_mechanisms && (
                  <div className="subpanel">
                    <strong>
                      Structural Mechanisms ({translateOrientation(lang, consequences.structural_mechanisms.orientation_type)})
                    </strong>
                    <ul className="plain-list">
                      {(consequences.structural_mechanisms.possible_causes || []).map((c, i) => (
                        <li key={i}>{c}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </details>

            {consequences.recommendations?.length > 0 && (
              <details className="eng-details" open>
                <summary>{t(lang, 'next_steps_title')} ({consequences.recommendations.length})</summary>
                <div className="eng-details-body">
                  <ul className="plain-list">
                    {consequences.recommendations.map((rec, i) => (
                      <li key={i}>{rec}</li>
                    ))}
                  </ul>
                </div>
              </details>
            )}

            {consequences.engineering_references && (
              <div className="references-card">
                <button
                  type="button"
                  className="references-header"
                  onClick={() => setShowReferences(!showReferences)}
                >
                  <span>
                    {t(lang, 'lbl_cited_standards')} ({Object.keys(consequences.engineering_references).length})
                  </span>
                  <span>{showReferences ? '▲' : '▼'}</span>
                </button>
                {showReferences && (
                  <div className="references-list">
                    {Object.entries(consequences.engineering_references).map(([key, ref]) => (
                      <div key={key} className="reference-entry">
                        <div className="reference-entry-title">{ref.title}</div>
                        <div className="reference-entry-meta">
                          {ref.author_or_body} • {ref.section}
                        </div>
                        <div className="reference-entry-summary">{ref.summary}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        ) : (
          <p className="muted-note">
            {segmentationSkipped ? t(lang, 'lbl_seg_skipped') : t(lang, 'lbl_not_recorded')}
          </p>
        )}
      </section>

      {/* E. Reports & F. Backend Diagnostics */}
      <div className="eng-two-col">
        <section className="card">
          <h3 className="section-heading">{t(lang, 'sec_reports')}</h3>
          <div className="report-action-card">
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onDownloadPdf(result)}
              disabled={isGeneratingPdf}
            >
              {isGeneratingPdf ? t(lang, 'btn_generating_pdf') : t(lang, 'btn_download_pdf_en')}
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onDownloadCsv(result)}
              disabled={isExportingCsv}
            >
              {isExportingCsv ? t(lang, 'btn_exporting_csv') : t(lang, 'btn_export_csv')}
            </button>
          </div>
          <div style={{ marginTop: '12px' }}>
            <button type="button" className="btn-primary" onClick={onReset}>
              {t(lang, 'btn_scan_another')}
            </button>
          </div>
        </section>

        <section>
          <h3 className="section-heading" style={{ marginBottom: '8px' }}>
            {t(lang, 'sec_diagnostics')}
          </h3>
          <BackendDiagnostics serverInfo={serverInfo} backendStatus={backendStatus} lang={lang} />
        </section>
      </div>
    </div>
  );
}
