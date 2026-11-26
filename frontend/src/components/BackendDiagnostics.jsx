import React from 'react';
import { t } from '../i18n/translations';

export default function BackendDiagnostics({ serverInfo, backendStatus, lang }) {
  if (!serverInfo && backendStatus !== 'online') {
    return (
      <div className="card">
        <p className="muted-text">{t(lang, 'status_offline')}</p>
      </div>
    );
  }

  const arch = (serverInfo?.architecture || '').toLowerCase();
  const plat = (serverInfo?.platform || '').toLowerCase();
  const isArmPi = (arch.includes('aarch64') || arch.includes('arm64')) && plat.includes('linux');

  return (
    <div className="card diag-card">
      <div className="diag-status-line">
        <span className={`risk-pill ${isArmPi ? 'risk-low' : 'risk-neutral'}`}>
          {isArmPi ? t(lang, 'lbl_pi_runtime') : t(lang, 'lbl_host_runtime')}
        </span>
      </div>
      <div className="facts-grid">
        <div className="facts-item">
          <span className="facts-item-label">Hostname</span>
          <span className="facts-item-val">{serverInfo?.hostname || '—'}</span>
        </div>
        <div className="facts-item">
          <span className="facts-item-label">Architecture</span>
          <span className="facts-item-val">{serverInfo?.architecture || '—'}</span>
        </div>
        <div className="facts-item">
          <span className="facts-item-label">Platform</span>
          <span className="facts-item-val">{serverInfo?.platform || '—'}</span>
        </div>
        <div className="facts-item">
          <span className="facts-item-label">API Version</span>
          <span className="facts-item-val">{serverInfo?.version || '—'}</span>
        </div>
        <div className="facts-item">
          <span className="facts-item-label">Python</span>
          <span className="facts-item-val">{serverInfo?.python_version || '—'}</span>
        </div>
        <div className="facts-item">
          <span className="facts-item-label">OpenCV / ArUco</span>
          <span className="facts-item-val">
            {serverInfo?.opencv_version || '—'} ({serverInfo?.aruco_available ? 'ArUco OK' : 'No ArUco'})
          </span>
        </div>
      </div>
    </div>
  );
}
