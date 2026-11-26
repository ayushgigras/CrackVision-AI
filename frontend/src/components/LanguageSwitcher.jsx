import React from 'react';
import { t } from '../i18n/translations';

export default function LanguageSwitcher({ lang, onChangeLang }) {
  return (
    <div className="segmented-toggle" role="group" aria-label={t(lang, 'lang_label')}>
      <button
        type="button"
        className={`seg-btn ${lang === 'en' ? 'active' : ''}`}
        onClick={() => onChangeLang('en')}
        aria-pressed={lang === 'en'}
      >
        EN
      </button>
      <button
        type="button"
        className={`seg-btn ${lang === 'hi' ? 'active' : ''}`}
        onClick={() => onChangeLang('hi')}
        aria-pressed={lang === 'hi'}
      >
        हिन्दी
      </button>
    </div>
  );
}
