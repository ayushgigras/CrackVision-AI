import React from 'react';
import { t } from '../i18n/translations';

export default function ImagePreview({
  lang,
  uiMode,
  previewUrl,
  selectedFile,
  segmentationProfile,
  exposureSelection,
  calibrationMode,
  markerSizeMm,
  mmPerPixel,
  onRunAnalysis,
  onReset,
}) {
  const isSimple = uiMode === 'simple';

  return (
    <div className="preview-card card">
      <h2 className="card-title">
        {isSimple ? t(lang, 'preview_title_simple') : t(lang, 'preview_title_engineer')}
      </h2>

      <div className="preview-media-wrap">
        <img src={previewUrl} alt={t(lang, 'preview_title_simple')} />
      </div>

      {isSimple ? (
        <>
          <p className="preview-tip">{t(lang, 'preview_tip_simple')}</p>
          <div className={`notice-inline ${calibrationMode !== 'none' ? 'info' : 'warn'}`}>
            {calibrationMode !== 'none' ? t(lang, 'preview_cal_ready') : t(lang, 'preview_cal_none')}
          </div>
        </>
      ) : (
        <>
          <div className="file-meta-row">
            <span>{selectedFile?.name || 'capture.jpg'}</span>
            <span>{selectedFile ? `${(selectedFile.size / 1024).toFixed(1)} KB` : '—'}</span>
          </div>
          <div className="preview-config-summary">
            <span className="preview-config-tag">Profile: {segmentationProfile}</span>
            <span className="preview-config-tag">Exposure: {exposureSelection}</span>
            <span className="preview-config-tag">
              Scale:{' '}
              {calibrationMode === 'none'
                ? 'Pixels Only'
                : calibrationMode === 'aruco'
                  ? `ArUco ${markerSizeMm} mm`
                  : `${mmPerPixel} mm/px`}
            </span>
          </div>
        </>
      )}

      <div className="preview-actions">
        <button type="button" className="btn-primary" onClick={onRunAnalysis}>
          <span>{t(lang, 'btn_start_inspection')}</span>
        </button>
        <button type="button" className="btn-secondary" onClick={onReset}>
          <span>{t(lang, 'btn_choose_another')}</span>
        </button>
      </div>
    </div>
  );
}
