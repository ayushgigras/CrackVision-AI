import React from 'react';
import { t } from '../i18n/translations';

export default function ReferenceCardGuide({ lang }) {
  return (
    <div className="ref-guide-box" role="note" aria-label={t(lang, 'ref_guide_title')}>
      <div className="ref-guide-header">
        <strong>{t(lang, 'ref_guide_title')}</strong>
      </div>

      <svg
        viewBox="0 0 320 110"
        className="ref-guide-svg"
        role="img"
        aria-label={t(lang, 'ref_guide_caption')}
      >
        {/* Concrete surface plane */}
        <rect x="10" y="10" width="300" height="90" rx="8" fill="#16233f" stroke="#2c4270" strokeWidth="1.5" />

        {/* Crack line */}
        <path
          d="M 45 78 L 80 62 L 108 66 L 135 42 L 165 34"
          fill="none"
          stroke="#f59e0b"
          strokeWidth="3.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {/* Illustrative ArUco Marker on same plane */}
        <rect x="200" y="24" width="62" height="62" rx="3" fill="#ffffff" />
        <rect x="208" y="32" width="46" height="46" fill="#0f172a" />
        <rect x="215" y="39" width="12" height="12" fill="#ffffff" />
        <rect x="235" y="39" width="12" height="12" fill="#ffffff" />
        <rect x="225" y="55" width="14" height="14" fill="#ffffff" />

        {/* Dimension arrow */}
        <line x1="200" y1="93" x2="262" y2="93" stroke="#cbd5e1" strokeWidth="1.2" />
        <text x="231" y="98" fill="#cbd5e1" fontSize="9" textAnchor="middle">
          50 mm
        </text>
        <text x="95" y="94" fill="#fbbf24" fontSize="9" textAnchor="middle">
          {lang === 'hi' ? 'दरार (Crack)' : 'Crack'}
        </text>
      </svg>

      <p className="ref-guide-caption">{t(lang, 'ref_guide_caption')}</p>
      <p className="ref-guide-warn">{t(lang, 'ref_guide_warn')}</p>
    </div>
  );
}
