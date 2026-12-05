import React from 'react';
import { t } from '../i18n/translations';
import CameraCapture from './CameraCapture';
import ReferenceCardGuide from './ReferenceCardGuide';

export default function HomeScreen({
  lang,
  uiMode,
  isWebcamOpen,
  isStartingWebcam,
  videoRef,
  onStartWebcam,
  onCaptureWebcam,
  onStopWebcam,
  onTriggerFilePicker,
  calibrationMode,
  onChangeCalibrationMode,
  markerSizeMm,
  onChangeMarkerSizeMm,
  mmPerPixel,
  onChangeMmPerPixel,
  segmentationProfile,
  onChangeSegmentationProfile,
  exposureSelection,
  onChangeExposureSelection,
}) {
  const isSimple = uiMode === 'simple';

  return (
    <div className="home-stack">
      <section className="hero-box">
        <h2 className="hero-title">
          {isSimple ? t(lang, 'home_title_simple') : t(lang, 'home_title_engineer')}
        </h2>
        <p className="hero-desc">
          {isSimple ? t(lang, 'home_subtitle_simple') : t(lang, 'home_subtitle_engineer')}
        </p>

        {!isWebcamOpen && (
          <div className="home-primary-actions">
            <button
              type="button"
              className="btn-primary"
              onClick={onStartWebcam}
              disabled={isStartingWebcam}
            >
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                <circle cx="12" cy="13" r="4" />
              </svg>
              <span>{t(lang, 'btn_take_photo')}</span>
            </button>

            <button
              type="button"
              className="btn-secondary"
              onClick={onTriggerFilePicker}
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
              <span>{t(lang, 'btn_choose_photo')}</span>
            </button>
          </div>
        )}
      </section>

      {isWebcamOpen && (
        <CameraCapture
          videoRef={videoRef}
          onCapture={onCaptureWebcam}
          onClose={onStopWebcam}
          lang={lang}
        />
      )}

      {isSimple ? (
        <div className="home-two-col">
          <section className="card">
            <h3 className="card-title">{t(lang, 'guide_title')}</h3>
            <ul className="guide-list">
              <li>{t(lang, 'guide_tip_1')}</li>
              <li>{t(lang, 'guide_tip_2')}</li>
              <li>{t(lang, 'guide_tip_3')}</li>
            </ul>
            <ReferenceCardGuide lang={lang} />
          </section>

          <section className="card setup-card">
            <div className="form-group">
              <label className="form-label" htmlFor="simple-ref-card">
                {t(lang, 'q_ref_card')}
              </label>
              <select
                id="simple-ref-card"
                className="form-select"
                value={calibrationMode === 'aruco' ? 'aruco' : 'none'}
                onChange={(e) => {
                  const val = e.target.value;
                  onChangeCalibrationMode(val);
                  if (val === 'aruco' && (!markerSizeMm || Number(markerSizeMm) <= 0)) {
                    onChangeMarkerSizeMm('50.0');
                  }
                }}
              >
                <option value="none">{t(lang, 'ref_card_no')}</option>
                <option value="aruco">{t(lang, 'ref_card_yes')}</option>
              </select>
              <span className="form-hint">{t(lang, 'ref_card_note')}</span>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="simple-location">
                {t(lang, 'q_location')}
              </label>
              <select
                id="simple-location"
                className="form-select"
                value={exposureSelection}
                onChange={(e) => onChangeExposureSelection(e.target.value)}
              >
                <option value="unknown">{t(lang, 'loc_not_sure')}</option>
                <option value="humid_outdoor">{t(lang, 'loc_humid_outdoor')}</option>
                <option value="dry_interior">{t(lang, 'loc_dry_interior')}</option>
                <option value="marine_chemical">{t(lang, 'loc_marine_chemical')}</option>
                <option value="water_retaining">{t(lang, 'loc_water_retaining')}</option>
              </select>
            </div>
            <p className="muted-note" style={{ marginTop: '6px' }}>{t(lang, 'simple_auto_note')}</p>
          </section>
        </div>
      ) : (
        <section className="card setup-card">
          <h3 className="card-title">{t(lang, 'eng_settings_title')}</h3>

          <div className="eng-settings-grid">
            <div className="form-group">
              <label className="form-label" htmlFor="eng-cal-source">
                {t(lang, 'cal_source_label')}
              </label>
              <select
                id="eng-cal-source"
                className="form-select"
                value={calibrationMode}
                onChange={(e) => onChangeCalibrationMode(e.target.value)}
              >
                <option value="none">{t(lang, 'cal_none')}</option>
                <option value="aruco">{t(lang, 'cal_aruco')}</option>
                <option value="scale">{t(lang, 'cal_scale')}</option>
              </select>
            </div>

            {calibrationMode === 'aruco' && (
              <div className="form-group">
                <label className="form-label" htmlFor="eng-aruco-size">
                  {t(lang, 'aruco_size_label')}
                </label>
                <input
                  id="eng-aruco-size"
                  type="number"
                  step="0.5"
                  min="1"
                  className="form-input"
                  value={markerSizeMm}
                  onChange={(e) => onChangeMarkerSizeMm(e.target.value)}
                  placeholder="50.0"
                />
              </div>
            )}

            {calibrationMode === 'scale' && (
              <div className="form-group">
                <label className="form-label" htmlFor="eng-scale-factor">
                  {t(lang, 'scale_factor_label')}
                </label>
                <input
                  id="eng-scale-factor"
                  type="number"
                  step="0.001"
                  min="0.001"
                  className="form-input"
                  value={mmPerPixel}
                  onChange={(e) => onChangeMmPerPixel(e.target.value)}
                  placeholder="0.150"
                />
              </div>
            )}

            <div className="form-group">
              <label className="form-label" htmlFor="eng-profile-select">
                {t(lang, 'profile_label')}
              </label>
              <select
                id="eng-profile-select"
                className="form-select"
                value={segmentationProfile}
                onChange={(e) => onChangeSegmentationProfile(e.target.value)}
              >
                <option value="auto">{t(lang, 'profile_auto')}</option>
                <option value="baseline">{t(lang, 'profile_baseline')}</option>
                <option value="adaptive_recovery">{t(lang, 'profile_adaptive')}</option>
                <option value="guided_recovery">{t(lang, 'profile_guided')}</option>
                <option value="hysteresis_recovery">{t(lang, 'profile_hysteresis')}</option>
                <option value="hybrid_recovery">{t(lang, 'profile_hybrid')}</option>
                <option value="multiscale_fusion">{t(lang, 'profile_multiscale')}</option>
              </select>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="eng-exposure-select">
                {t(lang, 'exposure_label')}
              </label>
              <select
                id="eng-exposure-select"
                className="form-select"
                value={exposureSelection}
                onChange={(e) => onChangeExposureSelection(e.target.value)}
              >
                <option value="unknown">{t(lang, 'loc_not_sure')}</option>
                <option value="humid_outdoor">{t(lang, 'loc_humid_outdoor')} (0.30 mm)</option>
                <option value="dry_interior">{t(lang, 'loc_dry_interior')} (0.41 mm)</option>
                <option value="marine_chemical">{t(lang, 'loc_marine_chemical')} (0.15 mm)</option>
                <option value="water_retaining">{t(lang, 'loc_water_retaining')} (0.10 mm)</option>
              </select>
            </div>
          </div>

          {calibrationMode === 'aruco' && <ReferenceCardGuide lang={lang} />}
        </section>
      )}
    </div>
  );
}
