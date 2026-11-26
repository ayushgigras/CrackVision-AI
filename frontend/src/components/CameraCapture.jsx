import React from 'react';
import { t } from '../i18n/translations';

export default function CameraCapture({ videoRef, onCapture, onClose, lang }) {
  return (
    <div className="webcam-container card" role="region" aria-label={t(lang, 'cam_title')}>
      <h3 className="section-heading">{t(lang, 'cam_title')}</h3>
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className="webcam-video"
      />
      <div className="webcam-actions">
        <button
          type="button"
          className="btn-primary"
          onClick={onCapture}
        >
          {t(lang, 'cam_btn_capture')}
        </button>
        <button
          type="button"
          className="btn-secondary"
          onClick={onClose}
        >
          {t(lang, 'cam_btn_close')}
        </button>
      </div>
    </div>
  );
}
