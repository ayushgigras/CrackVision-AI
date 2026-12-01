import React from 'react';
import { t } from '../i18n/translations';
import LanguageSwitcher from './LanguageSwitcher';
import ModeSwitcher from './ModeSwitcher';

export default function AppHeader({
  lang,
  onChangeLang,
  uiMode,
  onChangeMode,
  backendStatus,
  serverInfo,
  historyCount,
  onOpenHistory,
  onCheckHealth,
  onGoHome,
  authUser,
  onLogout,
}) {
  const statusLabel =
    backendStatus === 'online'
      ? `${t(lang, 'status_online')}${uiMode === 'engineer' && serverInfo?.version ? ` v${serverInfo.version}` : ''}`
      : backendStatus === 'checking'
        ? t(lang, 'status_checking')
        : t(lang, 'status_offline');

  return (
    <header className="app-header">
      <div className="header-top-row">
        <button type="button" className="brand-btn" onClick={onGoHome}>
          <span className="brand-icon" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              <path d="M2 12h20M12 2v20M8 8l8 8M16 8l-8 8" />
            </svg>
          </span>
          <span className="brand-title">{t(lang, 'app_name')}</span>
        </button>

        <div className="header-controls-right">
          <button
            type="button"
            className="btn-header-pill"
            onClick={onOpenHistory}
            aria-label={t(lang, 'history_btn')}
          >
            <span>{t(lang, 'history_btn')}</span>
            <span className="history-count-badge">{historyCount}</span>
          </button>

          <button
            type="button"
            className={`health-status ${backendStatus}`}
            onClick={onCheckHealth}
            title={statusLabel}
          >
            <span className={`status-dot ${backendStatus === 'online' ? 'online' : 'offline'}`} aria-hidden="true" />
            <span>{statusLabel}</span>
          </button>

          {authUser && (
            <div className="user-pill">
              <span className="user-pill-name" title={`${t(lang, 'auth_signed_in_as')} ${authUser.username}`}>
                {authUser.username}
              </span>
              <button
                type="button"
                className="btn-logout"
                onClick={onLogout}
              >
                {t(lang, 'auth_logout')}
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="header-switchers-row">
        <LanguageSwitcher lang={lang} onChangeLang={onChangeLang} />
        <ModeSwitcher uiMode={uiMode} onChangeMode={onChangeMode} lang={lang} />
      </div>
    </header>
  );
}
