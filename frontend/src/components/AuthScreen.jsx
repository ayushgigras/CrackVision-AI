import React, { useState } from 'react';
import { t } from '../i18n/translations';
import LanguageSwitcher from './LanguageSwitcher';

export default function AuthScreen({
  lang,
  onChangeLang,
  apiBase,
  onAuthSuccess,
}) {
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState('operator');
  const [error, setError] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);
    const trimmed = username.trim();
    if (!trimmed || !password) {
      setError(t(lang, 'auth_err_required'));
      return;
    }

    setSubmitting(true);
    try {
      const endpoint = mode === 'register' ? '/api/auth/register' : '/api/auth/login';
      const url = apiBase ? `${apiBase}${endpoint}` : endpoint;
      const body = mode === 'register'
        ? { username: trimmed, password, role }
        : { username: trimmed, password };

      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify(body),
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const msg =
          typeof data?.detail === 'string'
            ? data.detail
            : data?.detail?.message || t(lang, 'auth_err_failed');
        setError(msg);
        return;
      }

      onAuthSuccess(data);
    } catch {
      setError(t(lang, 'err_server_unavailable'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-shell">
      <div className="auth-card card">
        <div className="auth-header-row">
          <div className="brand-btn" style={{ cursor: 'default' }}>
            <span className="brand-icon" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                <path d="M2 12h20M12 2v20M8 8l8 8M16 8l-8 8" />
              </svg>
            </span>
            <span className="brand-title">{t(lang, 'app_name')}</span>
          </div>
          <LanguageSwitcher lang={lang} onChangeLang={onChangeLang} />
        </div>

        <h2 className="auth-title">
          {mode === 'login' ? t(lang, 'auth_login_title') : t(lang, 'auth_register_title')}
        </h2>
        <p className="auth-subtitle">{t(lang, 'auth_offline_note')}</p>

        <div className="auth-mode-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'login'}
            className={`tab-btn ${mode === 'login' ? 'active' : ''}`}
            onClick={() => {
              setMode('login');
              setError(null);
            }}
          >
            {t(lang, 'auth_tab_login')}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'register'}
            className={`tab-btn ${mode === 'register' ? 'active' : ''}`}
            onClick={() => {
              setMode('register');
              setError(null);
            }}
          >
            {t(lang, 'auth_tab_register')}
          </button>
        </div>

        {error && (
          <div className="notice-inline warn" role="alert" style={{ marginBottom: '12px' }}>
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="auth-form">
          <div className="form-group">
            <label className="form-label" htmlFor="auth-username">
              {t(lang, 'auth_username_label')}
            </label>
            <input
              id="auth-username"
              type="text"
              className="form-input"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
              placeholder={t(lang, 'auth_username_ph')}
              required
            />
          </div>

          <div className="form-group">
            <label className="form-label" htmlFor="auth-password">
              {t(lang, 'auth_password_label')}
            </label>
            <input
              id="auth-password"
              type="password"
              className="form-input"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
              placeholder={t(lang, 'auth_password_ph')}
              required
            />
            {mode === 'register' && (
              <span className="form-hint">{t(lang, 'auth_password_hint')}</span>
            )}
          </div>

          {mode === 'register' && (
            <div className="form-group">
              <label className="form-label" htmlFor="auth-role">
                {t(lang, 'auth_role_label')}
              </label>
              <select
                id="auth-role"
                className="form-select"
                value={role}
                onChange={(e) => setRole(e.target.value)}
              >
                <option value="operator">{t(lang, 'auth_role_operator')}</option>
                <option value="engineer">{t(lang, 'auth_role_engineer')}</option>
              </select>
            </div>
          )}

          <button
            type="submit"
            className="btn-primary auth-submit-btn"
            disabled={submitting}
          >
            {submitting
              ? t(lang, 'auth_submitting')
              : mode === 'login'
                ? t(lang, 'auth_btn_login')
                : t(lang, 'auth_btn_register')}
          </button>
        </form>
      </div>
    </div>
  );
}
