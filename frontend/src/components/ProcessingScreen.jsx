import React from 'react';
import { t } from '../i18n/translations';

export default function ProcessingScreen({ lang, uiMode }) {
  const isSimple = uiMode === 'simple';

  return (
    <div className="loading-box card" role="status" aria-live="polite">
      <div className="radar-spinner" aria-hidden="true" />
      <div>
        <h2 className="loading-title">
          {isSimple ? t(lang, 'proc_title_simple') : t(lang, 'proc_title_engineer')}
        </h2>
        <p className="loading-subtitle">
          {isSimple ? t(lang, 'proc_subtitle_simple') : t(lang, 'proc_subtitle_engineer')}
        </p>
      </div>

      {!isSimple && (
        <div className="loading-steps">
          <div className="step-item">{t(lang, 'proc_step_1')}</div>
          <div className="step-item">{t(lang, 'proc_step_2')}</div>
          <div className="step-item">{t(lang, 'proc_step_3')}</div>
          <div className="step-item">{t(lang, 'proc_step_4')}</div>
        </div>
      )}
    </div>
  );
}
