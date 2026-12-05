import React, { useState, useEffect, useRef, useCallback } from 'react';
import { t } from './i18n/translations';
import AppHeader from './components/AppHeader';
import HomeScreen from './components/HomeScreen';
import ImagePreview from './components/ImagePreview';
import ProcessingScreen from './components/ProcessingScreen';
import SimpleResults from './components/SimpleResults';
import EngineerResults from './components/EngineerResults';
import InspectionHistory from './components/InspectionHistory';
import AuthScreen from './components/AuthScreen';

// Get API base URL from Vite environment or default to proxy/relative path
const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');

export default function App() {
  // Language & UI Mode Preferences (persisted in localStorage)
  const [lang, setLang] = useState(() => {
    const saved = localStorage.getItem('crackgauge_lang');
    return saved === 'hi' ? 'hi' : 'en';
  });
  const [uiMode, setUiMode] = useState(() => {
    const saved = localStorage.getItem('crackgauge_ui_mode');
    return saved === 'engineer' ? 'engineer' : 'simple';
  });

  // Navigation / Workflow State: 'home' | 'preview' | 'analyzing' | 'results'
  const [stage, setStage] = useState('home');

  // Client ownership scoping for persistent history
  const [clientId] = useState(() => {
    let id = localStorage.getItem('crackgauge_client_id');
    if (!id || !/^[a-zA-Z0-9_-]{1,64}$/.test(id)) {
      id = 'op_' + Math.random().toString(36).substring(2, 10);
      localStorage.setItem('crackgauge_client_id', id);
    }
    return id;
  });

  // Input & Upload State
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);
  const analyzeAbortRef = useRef(null);

  // Offline Authentication & Session State
  const [authUser, setAuthUser] = useState(null);
  const [csrfToken, setCsrfToken] = useState('');
  const [authLoading, setAuthLoading] = useState(true);

  // Calibration & Configuration Options (Auto is default for Simple and Engineer modes)
  const [calibrationMode, setCalibrationMode] = useState('none'); // 'none' | 'aruco' | 'scale'
  const [markerSizeMm, setMarkerSizeMm] = useState('50.0');
  const [mmPerPixel, setMmPerPixel] = useState('0.15');
  const [segmentationProfile, setSegmentationProfile] = useState('auto');
  const [exposureSelection, setExposureSelection] = useState('unknown');

  const handleChangeLang = useCallback((nextLang) => {
    setLang(nextLang);
    localStorage.setItem('crackgauge_lang', nextLang);
  }, []);

  const handleChangeMode = useCallback((nextMode) => {
    setUiMode(nextMode);
    localStorage.setItem('crackgauge_ui_mode', nextMode);
    if (nextMode === 'simple') {
      setSegmentationProfile('auto');
    }
  }, []);

  // Backend Health & Connectivity
  const [backendStatus, setBackendStatus] = useState('checking'); // 'online' | 'offline' | 'checking'
  const [serverInfo, setServerInfo] = useState(null);

  // Analysis Result State
  const [result, setResult] = useState(null);
  const [activeVisualTab, setActiveVisualTab] = useState('overlay');

  // Viewer Zoom & Pan State
  const [zoomLevel, setZoomLevel] = useState(1.0);
  const [panPosition, setPanPosition] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0 });

  // History Drawer State
  const [showHistoryDrawer, setShowHistoryDrawer] = useState(false);
  const [historyItems, setHistoryItems] = useState([]);
  const [historyCount, setHistoryCount] = useState(0);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);

  // Reporting State
  const [isGeneratingPdf, setIsGeneratingPdf] = useState(false);
  const [isExportingCsv, setIsExportingCsv] = useState(false);

  // File Input Refs & Live Webcam State
  const cameraInputRef = useRef(null);
  const fileInputRef = useRef(null);
  const [isWebcamOpen, setIsWebcamOpen] = useState(false);
  const [isStartingWebcam, setIsStartingWebcam] = useState(false);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const isMountedRef = useRef(true);
  const webcamRequestIdRef = useRef(0);
  const historyAbortRef = useRef(null);

  // ---------------------------------------------------------------------------
  // Backend Health & History
  // ---------------------------------------------------------------------------
  const checkHealth = useCallback(() => {
    const url = API_BASE ? `${API_BASE}/api/health` : '/api/health';
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    fetch(url, { signal: controller.signal })
      .then((res) => {
        if (res.ok) return res.json();
        throw new Error('Offline');
      })
      .then((data) => {
        setBackendStatus('online');
        setServerInfo(data);
      })
      .catch(() => {
        setBackendStatus('offline');
      })
      .finally(() => clearTimeout(timer));
  }, []);

  const fetchHistory = useCallback(() => {
    const url = API_BASE ? `${API_BASE}/api/history` : '/api/history';
    return fetch(url, { credentials: 'include' })
      .then((res) => {
        if (res.status === 401) {
          setAuthUser(null);
          setCsrfToken('');
          setHistoryItems([]);
          setHistoryCount(0);
          return null;
        }
        if (res.ok) return res.json();
        throw new Error('Failed to load history');
      })
      .then((data) => {
        if (!data) return;
        setHistoryItems(data.analyses || []);
        setHistoryCount(data.total || 0);
      })
      .catch((err) => {
        console.warn('Failed to fetch history:', err);
      })
      .finally(() => {
        setIsLoadingHistory(false);
      });
  }, []);

  const checkSession = useCallback(() => {
    const url = API_BASE ? `${API_BASE}/api/auth/me` : '/api/auth/me';
    fetch(url, { credentials: 'include' })
      .then((res) => {
        if (!res.ok) return null;
        return res.json();
      })
      .then((data) => {
        if (data?.authenticated && data?.user) {
          setAuthUser(data.user);
          setCsrfToken(data.csrf_token || '');
          fetchHistory();
        } else {
          setAuthUser(null);
          setCsrfToken('');
        }
      })
      .catch(() => {
        setAuthUser(null);
      })
      .finally(() => {
        setAuthLoading(false);
      });
  }, [fetchHistory]);

  const handleAuthSuccess = useCallback((data) => {
    setAuthUser(data?.user || null);
    setCsrfToken(data?.csrf_token || '');
    setResult(null);
    setSelectedFile(null);
    setPreviewUrl(null);
    setErrorMsg(null);
    setHistoryItems([]);
    setHistoryCount(0);
    setShowHistoryDrawer(false);
    setStage('home');
    if (data?.user?.role === 'engineer') {
      handleChangeMode('engineer');
    }
    fetchHistory();
  }, [fetchHistory, handleChangeMode]);

  const handleLogout = useCallback(async () => {
    try {
      const url = API_BASE ? `${API_BASE}/api/auth/logout` : '/api/auth/logout';
      await fetch(url, {
        method: 'POST',
        credentials: 'include',
        headers: csrfToken ? { 'X-CSRF-Token': csrfToken } : {},
      });
    } catch {
      // Clear local state regardless of network hiccup
    }
    setAuthUser(null);
    setCsrfToken('');
    setResult(null);
    setSelectedFile(null);
    setPreviewUrl(null);
    setErrorMsg(null);
    setHistoryItems([]);
    setHistoryCount(0);
    setShowHistoryDrawer(false);
    setStage('home');
  }, [csrfToken]);

  useEffect(() => {
    checkHealth();
    checkSession();
  }, [checkHealth, checkSession]);

  // ---------------------------------------------------------------------------
  // Webcam Lifecycle & Object URL Cleanup
  // ---------------------------------------------------------------------------
  const stopWebcamTracks = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const stopWebcam = useCallback(() => {
    webcamRequestIdRef.current += 1;
    stopWebcamTracks();
    if (isMountedRef.current) {
      setIsStartingWebcam(false);
      setIsWebcamOpen(false);
    }
  }, [stopWebcamTracks]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      webcamRequestIdRef.current += 1;
      stopWebcamTracks();
    };
  }, [stopWebcamTracks]);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  useEffect(() => {
    const videoEl = videoRef.current;
    if (isWebcamOpen && videoEl && streamRef.current) {
      videoEl.srcObject = streamRef.current;
      videoEl.play?.().catch(() => {});
    }
    return () => {
      if (videoEl) {
        videoEl.srcObject = null;
      }
    };
  }, [isWebcamOpen]);

  const triggerCamera = () => {
    if (cameraInputRef.current) {
      cameraInputRef.current.value = '';
      cameraInputRef.current.click();
    }
  };

  const triggerFilePicker = () => {
    stopWebcam();
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
      fileInputRef.current.click();
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const validExtensions = /\.(jpe?g|png|bmp|webp)$/i;
    if (!validExtensions.test(file.name) && !file.type.startsWith('image/')) {
      setErrorMsg(t(lang, 'err_invalid_file'));
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setErrorMsg(t(lang, 'err_file_size'));
      return;
    }

    stopWebcam();
    setErrorMsg(null);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setStage('preview');
  };

  const startWebcam = async () => {
    if (isStartingWebcam || isWebcamOpen) return;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (cameraInputRef.current) {
        triggerCamera();
      } else {
        setErrorMsg(t(lang, 'err_cam_unavailable'));
      }
      return;
    }

    const requestId = ++webcamRequestIdRef.current;
    setIsStartingWebcam(true);
    setErrorMsg(null);
    stopWebcamTracks();

    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: 'environment',
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });
      } catch (constraintErr) {
        if (
          (constraintErr?.name === 'OverconstrainedError' ||
            constraintErr?.name === 'ConstraintNotSatisfiedError') &&
          isMountedRef.current &&
          requestId === webcamRequestIdRef.current
        ) {
          stream = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false,
          });
        } else {
          throw constraintErr;
        }
      }

      if (!isMountedRef.current || requestId !== webcamRequestIdRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      streamRef.current = stream;
      setIsWebcamOpen(true);
    } catch (error) {
      if (!isMountedRef.current || requestId !== webcamRequestIdRef.current) {
        return;
      }
      console.error('Webcam error:', error);
      let key = 'err_cam_unavailable';
      switch (error?.name) {
        case 'NotAllowedError':
        case 'PermissionDeniedError':
          key = 'err_cam_denied';
          break;
        case 'NotFoundError':
        case 'DevicesNotFoundError':
          key = 'err_cam_not_found';
          break;
        case 'NotReadableError':
        case 'TrackStartError':
          key = 'err_cam_in_use';
          break;
        case 'SecurityError':
          key = 'err_cam_security';
          break;
        default:
          break;
      }
      setErrorMsg(t(lang, key));
    } finally {
      if (isMountedRef.current && requestId === webcamRequestIdRef.current) {
        setIsStartingWebcam(false);
      }
    }
  };

  const captureWebcam = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight || video.readyState < 2) {
      setErrorMsg(t(lang, 'err_cam_not_ready'));
      return;
    }

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext('2d');
    if (!context) {
      setErrorMsg(t(lang, 'err_capture_failed'));
      return;
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob((blob) => {
      if (!isMountedRef.current) return;
      if (!blob) {
        setErrorMsg(t(lang, 'err_capture_failed'));
        return;
      }
      const file = new File(
        [blob],
        `crackgauge_capture_${Date.now()}.jpg`,
        { type: 'image/jpeg' }
      );
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setErrorMsg(null);
      stopWebcam();
      setStage('preview');
    }, 'image/jpeg', 0.95);
  };

  // ---------------------------------------------------------------------------
  // Analysis Execution (POST /api/analyze)
  // ---------------------------------------------------------------------------
  const runAnalysis = async (allowMlOverride = false) => {
    if (!selectedFile) return;

    if (calibrationMode === 'aruco') {
      const parsed = parseFloat(markerSizeMm);
      if (Number.isNaN(parsed) || parsed <= 0) {
        setErrorMsg(t(lang, 'err_invalid_marker'));
        return;
      }
    } else if (calibrationMode === 'scale') {
      const parsed = parseFloat(mmPerPixel);
      if (Number.isNaN(parsed) || parsed <= 0) {
        setErrorMsg(t(lang, 'err_invalid_scale'));
        return;
      }
    }

    setStage('analyzing');
    setErrorMsg(null);

    const backendExposure = exposureSelection || 'unknown';
    const effectiveProfile = uiMode === 'simple' ? 'auto' : segmentationProfile;

    const formData = new FormData();
    formData.append('file', selectedFile, selectedFile.name);
    formData.append('segmentation_profile', effectiveProfile);
    formData.append('exposure_condition', backendExposure);

    if (calibrationMode === 'aruco') {
      formData.append('marker_size_mm', parseFloat(markerSizeMm).toString());
    } else if (calibrationMode === 'scale') {
      formData.append('mm_per_pixel', parseFloat(mmPerPixel).toString());
    }
    formData.append('include_visuals', 'false');
    if (allowMlOverride === true && uiMode === 'engineer') {
      formData.append('allow_ml_override', 'true');
    }

    if (analyzeAbortRef.current) {
      analyzeAbortRef.current.abort('superseded');
    }
    const controller = new AbortController();
    analyzeAbortRef.current = controller;
    let timedOut = false;
    const timeoutId = setTimeout(() => {
      timedOut = true;
      controller.abort('timeout');
    }, 120000);

    try {
      const targetUrl = API_BASE ? `${API_BASE}/api/analyze` : '/api/analyze';
      const analyzeHeaders = { 'X-Client-Id': clientId };
      if (csrfToken) analyzeHeaders['X-CSRF-Token'] = csrfToken;
      const response = await fetch(targetUrl, {
        method: 'POST',
        credentials: 'include',
        headers: analyzeHeaders,
        body: formData,
        signal: controller.signal,
      });

      if (!response.ok) {
        if (response.status === 408 || response.status === 504) {
          throw Object.assign(new Error(t(lang, 'err_timeout')), { errCategory: 'timeout' });
        }
        if (response.status === 502 || response.status === 503) {
          throw Object.assign(new Error(t(lang, 'err_server_unavailable')), { errCategory: 'unavailable' });
        }
        let errDetail = t(lang, 'err_processing_failed');
        try {
          const errJson = await response.json();
          if (errJson.detail) {
            errDetail = typeof errJson.detail === 'string'
              ? errJson.detail
              : errJson.detail.message || JSON.stringify(errJson.detail);
          }
        } catch {
          errDetail = `${t(lang, 'err_processing_failed')} (HTTP ${response.status})`;
        }
        throw Object.assign(new Error(errDetail), { errCategory: 'processing' });
      }

      const data = await response.json();
      if (data?.visuals) {
        for (const [k, v] of Object.entries(data.visuals)) {
          if (typeof v === 'string' && v.startsWith('/api/')) {
            const baseUrl = API_BASE ? `${API_BASE}${v}` : v;
            data.visuals[k] = baseUrl.includes('?') ? baseUrl : `${baseUrl}?variant=preview`;
          }
        }
      }
      setResult(data);
      setStage('results');
      setActiveVisualTab('overlay');
      setZoomLevel(1.0);
      setPanPosition({ x: 0, y: 0 });
      setTimeout(() => {
        fetchHistory();
      }, 80);
    } catch (err) {
      if (err?.name === 'AbortError' && !timedOut) {
        return;
      }
      console.error('Analysis failed:', err);
      if (timedOut || err?.name === 'AbortError' || err?.errCategory === 'timeout') {
        setErrorMsg(t(lang, 'err_timeout'));
      } else if (
        err?.errCategory === 'unavailable' ||
        (err?.name === 'TypeError' && String(err?.message).toLowerCase().includes('fetch'))
      ) {
        setErrorMsg(t(lang, 'err_server_unavailable'));
      } else {
        setErrorMsg(err?.message || t(lang, 'err_processing_failed'));
      }
      setStage('preview');
    } finally {
      clearTimeout(timeoutId);
      if (analyzeAbortRef.current === controller) {
        analyzeAbortRef.current = null;
      }
    }
  };

  // ---------------------------------------------------------------------------
  // History & Reporting Actions
  // ---------------------------------------------------------------------------
  const handleReset = () => {
    if (analyzeAbortRef.current) {
      analyzeAbortRef.current.abort('reset');
      analyzeAbortRef.current = null;
    }
    stopWebcam();
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setErrorMsg(null);
    setZoomLevel(1.0);
    setPanPosition({ x: 0, y: 0 });
    setStage('home');
  };

  const loadHistoricalAnalysis = async (analysisId) => {
    if (historyAbortRef.current) {
      historyAbortRef.current.abort('superseded');
    }
    const controller = new AbortController();
    historyAbortRef.current = controller;
    try {
      stopWebcam();
      const base = API_BASE ? `${API_BASE}/api/history/${analysisId}` : `/api/history/${analysisId}`;
      const url = `${base}?include_visuals=false`;
      const res = await fetch(url, { credentials: 'include', signal: controller.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data?.visuals) {
        for (const [k, v] of Object.entries(data.visuals)) {
          if (typeof v === 'string' && v.startsWith('/api/')) {
            const baseUrl = API_BASE ? `${API_BASE}${v}` : v;
            data.visuals[k] = baseUrl.includes('?') ? baseUrl : `${baseUrl}?variant=preview`;
          }
        }
      }
      setResult(data);
      setStage('results');
      setShowHistoryDrawer(false);
      setActiveVisualTab('overlay');
      setZoomLevel(1.0);
      setPanPosition({ x: 0, y: 0 });
    } catch (err) {
      if (err?.name === 'AbortError') return;
      setErrorMsg(`${t(lang, 'err_analysis_failed')} (${err.message})`);
    }
  };

  const deleteHistoricalAnalysis = async (e, analysisId) => {
    e.stopPropagation();
    if (!window.confirm(t(lang, 'hist_confirm_delete'))) return;
    try {
      const url = API_BASE ? `${API_BASE}/api/history/${analysisId}` : `/api/history/${analysisId}`;
      const res = await fetch(url, {
        method: 'DELETE',
        credentials: 'include',
        headers: csrfToken ? { 'X-CSRF-Token': csrfToken } : {},
      });
      if (res.ok) {
        fetchHistory();
        if (result?.analysis_id === analysisId) handleReset();
      } else {
        setErrorMsg(`HTTP ${res.status}`);
      }
    } catch (err) {
      setErrorMsg(err.message || t(lang, 'err_network'));
    }
  };

  const downloadPdfReport = async (targetResult = result) => {
    if (!targetResult) return;
    setIsGeneratingPdf(true);
    try {
      let res;
      if (targetResult.analysis_id) {
        const url = API_BASE
          ? `${API_BASE}/api/history/${targetResult.analysis_id}/pdf?report_mode=${uiMode}`
          : `/api/history/${targetResult.analysis_id}/pdf?report_mode=${uiMode}`;
        res = await fetch(url, { credentials: 'include' });
      }
      if (!res || !res.ok) {
        const postUrl = API_BASE
          ? `${API_BASE}/api/report/pdf?report_mode=${uiMode}`
          : `/api/report/pdf?report_mode=${uiMode}`;
        res = await fetch(postUrl, {
          method: 'POST',
          credentials: 'include',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(targetResult),
        });
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const downloadUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = downloadUrl;
      link.download = `crackgauge_report_${targetResult.image_name || 'inspection'}.pdf`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(downloadUrl);
    } catch (err) {
      setErrorMsg(`PDF: ${err.message}`);
    } finally {
      setIsGeneratingPdf(false);
    }
  };

  const downloadCsvMeasurements = async (targetResult = result) => {
    if (!targetResult) return;
    setIsExportingCsv(true);
    try {
      let csvText = '';
      if (targetResult.analysis_id) {
        const url = API_BASE
          ? `${API_BASE}/api/history/${targetResult.analysis_id}/csv`
          : `/api/history/${targetResult.analysis_id}/csv`;
        const res = await fetch(url, { credentials: 'include' });
        if (res.ok) csvText = await res.text();
      }
      if (!csvText) throw new Error('CSV unavailable');
      const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' });
      const downloadUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = downloadUrl;
      link.download = `crackgauge_${targetResult.image_name || 'inspection'}_measurements.csv`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(downloadUrl);
    } catch (err) {
      setErrorMsg(`CSV: ${err.message}`);
    } finally {
      setIsExportingCsv(false);
    }
  };

  const exportAllHistory = async () => {
    try {
      const url = API_BASE ? `${API_BASE}/api/history/export/csv` : '/api/history/export/csv';
      const res = await fetch(url, { credentials: 'include' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const csvText = await res.text();
      const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' });
      const downloadUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = downloadUrl;
      link.download = 'crackgauge_history.csv';
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(downloadUrl);
    } catch (err) {
      setErrorMsg(`CSV: ${err.message}`);
    }
  };

  const downloadActiveImage = async () => {
    const src = result?.visuals?.[activeVisualTab];
    if (!src) return;
    const filename = `${result.image_name || 'crack'}_${activeVisualTab}.png`;
    if (src.startsWith('data:')) {
      const link = document.createElement('a');
      link.href = src;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      return;
    }
    try {
      const fullSrc = src.replace('?variant=preview', '?variant=full');
      const res = await fetch(fullSrc, { credentials: 'include' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(blobUrl);
    } catch (err) {
      setErrorMsg(`PNG: ${err.message}`);
    }
  };

  // Viewer Zoom/Pan Handlers
  const handleTabChange = (tabId) => {
    setActiveVisualTab(tabId);
    setZoomLevel(1.0);
    setPanPosition({ x: 0, y: 0 });
  };
  const handleZoomIn = () => setZoomLevel((p) => Math.min(3.0, Number((p + 0.25).toFixed(2))));
  const handleZoomOut = () =>
    setZoomLevel((p) => {
      const next = Math.max(0.5, Number((p - 0.25).toFixed(2)));
      if (next <= 1.0) setPanPosition({ x: 0, y: 0 });
      return next;
    });
  const handleFitScreen = () => {
    setZoomLevel(1.0);
    setPanPosition({ x: 0, y: 0 });
  };

  if (!authLoading && !authUser) {
    return (
      <AuthScreen
        lang={lang}
        onChangeLang={handleChangeLang}
        apiBase={API_BASE}
        onAuthSuccess={handleAuthSuccess}
      />
    );
  }

  return (
    <div className={`app-container ${uiMode === 'engineer' ? 'mode-engineer' : 'mode-simple'}`}>
      <input
        ref={cameraInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        className="file-input-hidden"
        onChange={handleFileChange}
      />
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/bmp,image/webp"
        className="file-input-hidden"
        onChange={handleFileChange}
      />

      <AppHeader
        lang={lang}
        onChangeLang={handleChangeLang}
        uiMode={uiMode}
        onChangeMode={handleChangeMode}
        backendStatus={backendStatus}
        serverInfo={serverInfo}
        historyCount={historyCount}
        onOpenHistory={() => {
          setShowHistoryDrawer(true);
          setIsLoadingHistory(true);
          fetchHistory();
        }}
        onCheckHealth={checkHealth}
        onGoHome={handleReset}
        authUser={authUser}
        onLogout={handleLogout}
      />

      <main className="main-content">
        {errorMsg && (
          <div className="error-card" role="alert">
            <div className="error-header">
              <strong>{t(lang, 'alert_title')}</strong>
              <button
                type="button"
                className="error-dismiss"
                onClick={() => setErrorMsg(null)}
                aria-label="Dismiss"
              >
                &times;
              </button>
            </div>
            <p className="error-message">{errorMsg}</p>
          </div>
        )}

        {stage === 'home' && (
          <HomeScreen
            lang={lang}
            uiMode={uiMode}
            isWebcamOpen={isWebcamOpen}
            isStartingWebcam={isStartingWebcam}
            videoRef={videoRef}
            onStartWebcam={startWebcam}
            onCaptureWebcam={captureWebcam}
            onStopWebcam={stopWebcam}
            onTriggerFilePicker={triggerFilePicker}
            onOpenHistory={() => {
              setShowHistoryDrawer(true);
              fetchHistory();
            }}
            calibrationMode={calibrationMode}
            onChangeCalibrationMode={setCalibrationMode}
            markerSizeMm={markerSizeMm}
            onChangeMarkerSizeMm={setMarkerSizeMm}
            mmPerPixel={mmPerPixel}
            onChangeMmPerPixel={setMmPerPixel}
            segmentationProfile={segmentationProfile}
            onChangeSegmentationProfile={setSegmentationProfile}
            exposureSelection={exposureSelection}
            onChangeExposureSelection={setExposureSelection}
          />
        )}

        {stage === 'preview' && (
          <ImagePreview
            lang={lang}
            uiMode={uiMode}
            previewUrl={previewUrl}
            selectedFile={selectedFile}
            segmentationProfile={segmentationProfile}
            exposureSelection={exposureSelection}
            calibrationMode={calibrationMode}
            markerSizeMm={markerSizeMm}
            mmPerPixel={mmPerPixel}
            onRunAnalysis={runAnalysis}
            onReset={handleReset}
          />
        )}

        {stage === 'analyzing' && <ProcessingScreen lang={lang} uiMode={uiMode} />}

        {stage === 'results' && result && (
          uiMode === 'simple' ? (
            <SimpleResults
              lang={lang}
              result={result}
              isUncertainLocation={exposureSelection === 'unknown'}
              isGeneratingPdf={isGeneratingPdf}
              onDownloadPdf={downloadPdfReport}
              onReset={handleReset}
            />
          ) : (
            <EngineerResults
              lang={lang}
              result={result}
              serverInfo={serverInfo}
              backendStatus={backendStatus}
              activeVisualTab={activeVisualTab}
              onTabChange={handleTabChange}
              zoomLevel={zoomLevel}
              panPosition={panPosition}
              isDragging={isDragging}
              onZoomIn={handleZoomIn}
              onZoomOut={handleZoomOut}
              onFitScreen={handleFitScreen}
              onDownloadPng={downloadActiveImage}
              onMouseDown={(e) => {
                if (zoomLevel <= 1.0) return;
                setIsDragging(true);
                dragStartRef.current = { x: e.clientX - panPosition.x, y: e.clientY - panPosition.y };
              }}
              onMouseMove={(e) => {
                if (!isDragging || zoomLevel <= 1.0) return;
                setPanPosition({ x: e.clientX - dragStartRef.current.x, y: e.clientY - dragStartRef.current.y });
              }}
              onMouseUp={() => setIsDragging(false)}
              onTouchStart={(e) => {
                if (zoomLevel <= 1.0 || e.touches.length !== 1) return;
                setIsDragging(true);
                dragStartRef.current = { x: e.touches[0].clientX - panPosition.x, y: e.touches[0].clientY - panPosition.y };
              }}
              onTouchMove={(e) => {
                if (!isDragging || zoomLevel <= 1.0 || e.touches.length !== 1) return;
                setPanPosition({ x: e.touches[0].clientX - dragStartRef.current.x, y: e.touches[0].clientY - dragStartRef.current.y });
              }}
              onTouchEnd={() => setIsDragging(false)}
              isGeneratingPdf={isGeneratingPdf}
              isExportingCsv={isExportingCsv}
              onDownloadPdf={downloadPdfReport}
              onDownloadCsv={downloadCsvMeasurements}
              onDiagnosticOverride={selectedFile ? () => runAnalysis(true) : null}
              onReset={handleReset}
            />
          )
        )}
      </main>

      <InspectionHistory
        lang={lang}
        uiMode={uiMode}
        isOpen={showHistoryDrawer}
        historyItems={historyItems}
        historyCount={historyCount}
        isLoadingHistory={isLoadingHistory}
        onClose={() => setShowHistoryDrawer(false)}
        onLoadItem={loadHistoricalAnalysis}
        onDownloadPdf={downloadPdfReport}
        onDownloadCsv={downloadCsvMeasurements}
        onExportAllCsv={exportAllHistory}
        onDeleteItem={deleteHistoricalAnalysis}
      />
    </div>
  );
}
