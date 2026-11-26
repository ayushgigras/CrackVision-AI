import React, { useMemo, useState } from 'react';
import { t, translateOrientation } from '../i18n/translations';

export default function InspectionHistory({
  lang,
  uiMode,
  isOpen,
  historyItems,
  historyCount,
  isLoadingHistory,
  onClose,
  onLoadItem,
  onDownloadPdf,
  onDownloadCsv,
  onExportAllCsv,
  onDeleteItem,
}) {
  const [searchTerm, setSearchTerm] = useState('');
  const [dateFilter, setDateFilter] = useState('all');
  const [filterRefMs, setFilterRefMs] = useState(() => Date.now());

  const isSimple = uiMode === 'simple';

  const fmt = (num, decimals = 2) => {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return '—';
    return Number(num).toFixed(decimals);
  };

  const formatDate = (isoStr) => {
    if (!isoStr) return '—';
    try {
      return new Date(isoStr).toLocaleString(lang === 'hi' ? 'hi-IN' : undefined, {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch {
      return isoStr;
    }
  };

  const filteredItems = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    return historyItems.filter((item) => {
      if (q && !(item.image_name || '').toLowerCase().includes(q)) {
        return false;
      }
      if (dateFilter !== 'all' && item.timestamp) {
        const ts = new Date(item.timestamp).getTime();
        if (!Number.isNaN(ts)) {
          const ageDays = (filterRefMs - ts) / (1000 * 60 * 60 * 24);
          if (dateFilter === 'today' && ageDays > 1) return false;
          if (dateFilter === '7days' && ageDays > 7) return false;
        }
      }
      return true;
    });
  }, [historyItems, searchTerm, dateFilter, filterRefMs]);

  if (!isOpen) return null;

  return (
    <div className="history-backdrop" onClick={onClose}>
      <div
        className="history-drawer"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label={t(lang, 'hist_title')}
      >
        <div className="history-drawer-header">
          <h2 className="history-title">{t(lang, 'hist_title')}</h2>
          <button
            type="button"
            className="history-close-btn"
            onClick={onClose}
            aria-label={t(lang, 'cam_btn_close')}
          >
            &times;
          </button>
        </div>

        <div className="history-toolbar">
          <span>
            {historyCount} {t(lang, 'hist_saved_count')}
          </span>
          {!isSimple && historyCount > 0 && (
            <button type="button" className="control-btn" onClick={onExportAllCsv}>
              {t(lang, 'hist_export_all')}
            </button>
          )}
        </div>

        <div className="history-filters">
          <input
            type="search"
            className="form-input"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder={t(lang, 'hist_search_placeholder')}
            aria-label={t(lang, 'hist_search_placeholder')}
          />
          <select
            className="form-select"
            value={dateFilter}
            onChange={(e) => {
              setFilterRefMs(Date.now());
              setDateFilter(e.target.value);
            }}
            aria-label={t(lang, 'hist_all_dates')}
          >
            <option value="all">{t(lang, 'hist_all_dates')}</option>
            <option value="today">{t(lang, 'hist_today')}</option>
            <option value="7days">{t(lang, 'hist_7days')}</option>
          </select>
        </div>

        <div className="history-drawer-body">
          {isLoadingHistory ? (
            <div className="history-empty-state">{t(lang, 'status_checking')}</div>
          ) : filteredItems.length === 0 ? (
            <div className="history-empty-state">{t(lang, 'hist_empty')}</div>
          ) : (
            filteredItems.map((item) => (
              <div key={item.analysis_id} className="history-item-card">
                <div className="history-card-top">
                  <div>
                    <div className="history-item-name">{item.image_name}</div>
                    <div className="history-item-time">{formatDate(item.timestamp)}</div>
                  </div>
                  {!isSimple && (
                    <span className="profile-chip">
                      {item.segmentation_profile || 'baseline'}
                    </span>
                  )}
                </div>

                {isSimple ? (
                  <div className="history-simple-meta">
                    <span className={item.is_calibrated ? 'badge-calibrated' : 'badge-uncalibrated'}>
                      {item.is_calibrated ? t(lang, 'hist_cal_mm') : t(lang, 'hist_cal_px')}
                    </span>
                    {item.is_calibrated && item.max_width_mm !== null && (
                      <span className="history-metric-val">
                        {fmt(item.max_width_mm, 2)} mm × {fmt(item.total_length_mm, 1)} mm
                      </span>
                    )}
                  </div>
                ) : (
                  <div className="history-metrics-summary">
                    <div className="history-metric-col">
                      <span className="history-metric-lbl">{t(lang, 'lbl_max_width')}</span>
                      <span className="history-metric-val">
                        {item.is_calibrated && item.max_width_mm !== null
                          ? `${fmt(item.max_width_mm, 2)} mm`
                          : `${fmt(item.max_width_px, 1)} px`}
                      </span>
                    </div>
                    <div className="history-metric-col">
                      <span className="history-metric-lbl">{t(lang, 'lbl_total_length')}</span>
                      <span className="history-metric-val">
                        {item.is_calibrated && item.total_length_mm !== null
                          ? `${fmt(item.total_length_mm, 1)} mm`
                          : `${fmt(item.total_length_px, 1)} px`}
                      </span>
                    </div>
                    <div className="history-metric-col">
                      <span className="history-metric-lbl">{t(lang, 'lbl_orientation')}</span>
                      <span className="history-metric-val">
                        {translateOrientation(lang, item.dominant_type)} ({fmt(item.dominant_angle_deg, 1)}°)
                      </span>
                    </div>
                    <div className="history-metric-col">
                      <span className="history-metric-lbl">{t(lang, 'lbl_coverage')}</span>
                      <span className="history-metric-val">{fmt(item.crack_coverage_percent, 2)}%</span>
                    </div>
                  </div>
                )}

                <div className="history-card-actions">
                  <button
                    type="button"
                    className="btn-card-action primary-action"
                    onClick={() => onLoadItem(item.analysis_id)}
                  >
                    {t(lang, 'hist_open')}
                  </button>
                  <button
                    type="button"
                    className="btn-card-action"
                    onClick={() =>
                      onDownloadPdf({
                        analysis_id: item.analysis_id,
                        image_name: item.image_name,
                      })
                    }
                  >
                    {t(lang, 'hist_pdf')}
                  </button>
                  {!isSimple && (
                    <button
                      type="button"
                      className="btn-card-action"
                      onClick={() =>
                        onDownloadCsv({
                          analysis_id: item.analysis_id,
                          image_name: item.image_name,
                        })
                      }
                    >
                      {t(lang, 'hist_csv')}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn-card-action btn-card-delete"
                    onClick={(e) => onDeleteItem(e, item.analysis_id)}
                  >
                    {t(lang, 'hist_delete')}
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
