import React from 'react';
import { t } from '../i18n/translations';

export default function ModeSwitcher({ uiMode, onChangeMode, lang }) {
  return (
    <div className="segmented-toggle" role="group" aria-label={t(lang, 'mode_label')}>
      <button
        type="button"
        className={`seg-btn ${uiMode === 'simple' ? 'active' : ''}`}
        onClick={() => onChangeMode('simple')}
        aria-pressed={uiMode === 'simple'}
      >
        {t(lang, 'mode_simple')}
      </button>
      <button
        type="button"
        className={`seg-btn ${uiMode === 'engineer' ? 'active' : ''}`}
        onClick={() => onChangeMode('engineer')}
        aria-pressed={uiMode === 'engineer'}
      >
        {t(lang, 'mode_engineer')}
      </button>
    </div>
  );
}
