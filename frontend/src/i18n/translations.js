/**
 * Centralized English & Hindi (Devanagari) translation dictionary for CrackGauge.
 * Zero external dependencies. Preserves numeric values and measurement units.
 */

export const TRANSLATIONS = {
  en: {
    btn_diagnostic_override: 'Run Diagnostic Geometric Inspection (Override ML Rejection)',
    app_name: 'CrackGauge',
    mode_simple: 'Simple',
    mode_engineer: 'Engineer',
    mode_label: 'Interface Mode',
    lang_label: 'Language',
    history_btn: 'History',
    status_online: 'Online',
    status_offline: 'Offline',
    status_checking: 'Checking...',
    alert_title: 'Notice',

    home_title_simple: 'Check Concrete Crack',
    home_subtitle_simple: 'Take or choose a clear photo of the crack to inspect it.',
    home_title_engineer: 'Concrete Crack Measurement',
    home_subtitle_engineer: 'Quantitative width, length, orientation, calibration, and serviceability screening.',
    btn_take_photo: 'Take Photo',
    btn_choose_photo: 'Choose Photo',

    guide_title: 'Before you take the photo',
    guide_tip_1: 'Hold the camera straight and flat facing the concrete wall.',
    guide_tip_2: 'Use good, even lighting without dark shadows across the crack.',
    guide_tip_3: 'Place a printed ArUco marker flat on the same surface next to the crack for mm size.',
    q_ref_card: 'Is a printed ArUco reference marker in the photo?',
    ref_card_yes: 'Yes, 50 mm ArUco marker is in the photo',
    ref_card_no: 'No reference marker',
    ref_card_note: 'Physical dimensions in millimetres (mm) require a printed ArUco marker matching the configured size.',
    ref_guide_title: 'How to place the reference marker',
    ref_guide_caption: 'Keep marker and crack flat on the same plane, facing the camera in good light.',
    ref_guide_warn: 'Illustrative diagram only — do not use an arbitrary card. Printed ArUco marker size must match the configured mm size.',
    q_location: 'Where is the crack located?',
    loc_not_sure: 'Not sure (Unknown)',
    loc_humid_outdoor: 'Outside wall / Rain / Damp area',
    loc_dry_interior: 'Inside dry room',
    loc_marine_chemical: 'Near sea water / Salt / Chemicals',
    loc_water_retaining: 'Water tank / Pool / Drain',

    eng_settings_title: 'Measurement & Algorithm Settings',
    cal_source_label: 'Physical Calibration Source',
    cal_none: 'None (Pixel measurements only)',
    cal_aruco: 'Automatic ArUco Marker (mm)',
    cal_scale: 'Direct Scale (mm/pixel)',
    aruco_size_label: 'ArUco Marker Physical Size (mm)',
    scale_factor_label: 'Scale Factor (mm per pixel)',
    profile_label: 'Segmentation Algorithm Profile',
    profile_baseline: 'Baseline (Frangi Primary Filter)',
    profile_adaptive: 'Adaptive Recovery (Low contrast)',
    profile_guided: 'Guided Recovery (Faint cracks)',
    profile_hysteresis: 'Hysteresis Recovery (Dual-threshold ridges)',
    profile_hybrid: 'Hybrid Recovery (Wide & spalling cracks)',
    profile_multiscale: 'Multi-Scale Crack Detection',
    lbl_morphology_summary: 'Component Morphology (Heuristic)',
    exposure_label: 'Environmental Exposure Condition (ACI 224R-01 / IS 456)',

    cam_title: 'Live Camera Preview',
    cam_btn_capture: 'Capture Photo',
    cam_btn_close: 'Close Camera',

    preview_title_simple: 'Check Your Photo',
    preview_tip_simple: 'Make sure the crack is sharp and clearly visible before starting.',
    preview_cal_ready: '50 mm ArUco marker calibration enabled. Estimated mm measurements will be calculated if detected.',
    preview_cal_none: 'No reference marker selected. Photo pixel measurements will be shown, not real mm size.',
    preview_title_engineer: 'Inspect Captured Image',
    btn_start_inspection: 'Start Inspection',
    btn_choose_another: 'Choose Another Photo',

    proc_title_simple: 'Checking your photo',
    proc_subtitle_simple: 'Please wait a moment while the image is being analyzed.',
    proc_title_engineer: 'Processing Crack Analysis',
    proc_subtitle_engineer: 'Running image preprocessing, segmentation, geometry extraction, and screening.',
    proc_step_1: '1. Grayscale & Contrast Enhancement',
    proc_step_2: '2. Ridge / Crack Segmentation',
    proc_step_3: '3. Distance Transform Width Profiling',
    proc_step_4: '4. Skeleton Length & PCA Orientation',

    res_crack_detected: 'Crack Detected',
    res_no_crack: 'No Crack Detected',
    res_no_crack_desc: 'No clear crack pattern was found in this photo. If you can see a crack in person, try a closer, brighter photo.',
    tab_highlighted: 'Highlighted',
    tab_original: 'Original',
    highlight_note: 'Highlighted lines show detected crack areas only. Faint or shadowed parts may be missed.',
    uncal_title: 'Actual size in mm unavailable (Pixels only)',
    uncal_desc: 'No printed ArUco reference marker was detected. The numbers above show size in image pixels (px), not real millimetres (mm). Retake with a flat 50 mm ArUco marker beside the crack for mm size.',
    est_max_width: 'Maximum Crack Width',
    est_total_length: 'Estimated Total Length',
    cal_uncertainty_note: 'Measurements are photo-based estimates and depend on camera angle and reference marker placement.',
    cal_tilt_warn: 'Camera appears tilted relative to the reference marker; accuracy may be reduced.',
    exposure_uncertain_note: 'Crack location was marked "Not sure" (unknown), so location-specific limit checks are withheld. Have a site engineer confirm the exposure condition.',
    next_steps_title: 'Practical Next Steps',
    btn_download_pdf_en: 'Download PDF Report (English)',
    btn_generating_pdf: 'Generating PDF...',
    btn_scan_another: 'Start Another Inspection',

    safety_title: 'Important Safety Notice',
    safety_text: 'This is a preliminary photo inspection. It cannot determine crack depth or certify structural safety.',

    risk_low: 'Low Concern (Surface Check)',
    risk_moderate: 'Moderate — Monitor',
    risk_elevated: 'Elevated — Show Engineer',
    risk_high: 'High Concern — Urgent Engineer Review',
    risk_uncalibrated: 'Reference Needed for Size Check',
    risk_uncertain_loc: 'Location Unknown — Confirm Exposure',

    step_no_crack_1: 'If a crack is visible in person, retake the photo in brighter light.',
    step_no_crack_2: 'Ask a site supervisor if the area shows dampness, flaking, or movement.',
    step_uncal_1: 'Retake the photo with a 50 mm ArUco marker flat beside the crack to measure mm width.',
    step_uncal_2: 'Show this photo to your site supervisor or engineer if the crack looks wide or growing.',
    step_low_1: 'Keep a photo record and check again in a few weeks to see if it grows.',
    step_low_2: 'Watch for water seepage or damp patches around the crack.',
    step_mod_1: 'Report this crack to your site supervisor or engineer.',
    step_mod_2: 'Check whether water, rain, or rust stains are present near the crack.',
    step_high_1: 'Inform a qualified civil or structural engineer promptly before continuing heavy work nearby.',
    step_high_2: 'Do not cover or plaster over the crack before an engineer inspects it.',

    sec_overview: 'A. Measurement Overview',
    sec_visuals: 'B. Image Analysis',
    sec_advanced: 'C. Advanced Measurement Details',
    sec_assessment: 'D. Engineering Assessment',
    sec_reports: 'E. Reports & Exports',
    sec_diagnostics: 'F. Backend Diagnostics',
    lbl_max_width: 'Maximum Width',
    lbl_mean_width: 'Mean Width',
    lbl_median_width: 'Median Width',
    lbl_total_length: 'Total Length',
    lbl_orientation: 'Orientation',
    lbl_coverage: 'Crack Coverage',
    lbl_components: 'components',
    lbl_cal_status: 'Calibration Status',
    lbl_observed_len: 'Observed Skeleton Length',
    lbl_gap_len: 'Reconstructed Gap Length',
    lbl_int_mean_w: 'Interior Mean Width (non-endpoint)',
    lbl_int_median_w: 'Interior Median Width (non-endpoint)',
    lbl_junc_max_w: 'Junction-Excluded Max Width',
    lbl_cal_quality: 'Calibration Quality',
    lbl_plane_rect: 'Planar Perspective Rectification',
    lbl_cal_warnings: 'Calibration Warnings',
    lbl_not_recorded: 'Not recorded (older record)',
    lbl_yes: 'Yes (Applied)',
    lbl_no: 'No',
    btn_export_csv: 'Export CSV',
    btn_exporting_csv: 'Exporting...',
    btn_download_png: 'Download PNG',
    btn_fit_screen: 'Fit',
    lbl_cited_standards: 'Cited Engineering Standards',
    lbl_pi_runtime: 'Raspberry Pi Backend Confirmed',
    lbl_host_runtime: 'Current Backend Runtime',
    lbl_orig_res: 'Original Resolution',
    lbl_proc_res: 'Processing Resolution',
    lbl_proc_time: 'Pipeline Time',
    lbl_resize_notice: 'High-resolution input was bounded for edge processing; pixel (px) metrics are in processing-image coordinates and physical (mm) metrics are scaled consistently. Fine sub-pixel hairline cracks may be smoothed by downsampling.',
    err_timeout: 'Analysis timed out before the server finished. Try a closer photo or retry.',
    err_server_unavailable: 'Backend server is unreachable or restarting. Check server status and try again.',
    err_processing_failed: 'Image processing failed. Please check the image format and settings.',
    lbl_uncalibrated_short: 'Uncalibrated',

    vtab_original: 'Original',
    vtab_overlay: 'Crack Overlay',
    vtab_crack_mask: 'Binary Mask',
    vtab_width_heatmap: 'Width Heatmap',
    vtab_length_map: 'Length Skeleton',
    vtab_orientation_map: 'PCA Orientation',
    vtab_rectified_marker: 'ArUco Marker',

    hist_title: 'Inspection History',
    hist_saved_count: 'saved inspections',
    hist_search_placeholder: 'Search by photo name...',
    hist_all_dates: 'All dates',
    hist_today: 'Today',
    hist_7days: 'Last 7 days',
    hist_export_all: 'Export All CSV',
    hist_empty: 'No inspections saved yet.',
    hist_open: 'Open',
    hist_pdf: 'PDF (EN)',
    hist_csv: 'CSV',
    hist_delete: 'Delete',
    hist_confirm_delete: 'Delete this inspection from history? This cannot be undone.',
    hist_cal_mm: 'Calibrated (mm)',
    hist_cal_px: 'Uncalibrated (px only)',

    profile_auto: 'Auto (Recommended)',
    simple_auto_note: 'Automatic profile selection active — CrackGauge chooses the best segmentation profile for each photo.',
    auto_selected_lbl: 'Selected Profile',
    auto_rationale_lbl: 'Selection Rationale',
    auto_fallback_lbl: 'Bounded fallback applied',

    auth_login_title: 'Sign in to CrackGauge',
    auth_register_title: 'Create Local Account',
    auth_offline_note: '100% Offline Local Account — credentials and inspection history stay on this device only.',
    auth_tab_login: 'Sign In',
    auth_tab_register: 'Create Account',
    auth_username_label: 'Username',
    auth_username_ph: 'e.g. inspector_01',
    auth_password_label: 'Password',
    auth_password_ph: 'Minimum 8 characters',
    auth_password_hint: 'Use 8+ characters. Stored locally with Argon2id hashing.',
    auth_role_label: 'Default Role',
    auth_role_operator: 'Field Operator (Simple Mode)',
    auth_role_engineer: 'Structural Engineer (Engineer Mode)',
    auth_btn_login: 'Sign In',
    auth_btn_register: 'Create Account',
    auth_submitting: 'Please wait...',
    auth_logout: 'Log out',
    auth_signed_in_as: 'Signed in as',
    auth_err_required: 'Please enter both username and password.',
    auth_err_failed: 'Authentication failed. Please check your credentials.',

    rel_section_title: 'Offline Reliability Screening',
    rel_withheld_banner: 'Primary measurements withheld — reliability screening did not confirm a crack-like feature.',
    rel_eng_diag_title: 'Unconfirmed Diagnostic Metrics (Engineering Review Only)',
    rel_flags_lbl: 'Screening Flags',
    lbl_not_measured: 'Not measured',
    lbl_seg_skipped: 'Segmentation skipped (unsuitable input)',
    rej_reason_lbl: 'Reason',
    btn_retake_upload: 'Retake / Upload Another Image',
    ml_gate_lbl: 'Offline Input Classifier (MobileNetV3-Small)',
    ml_score_lbl: 'Calibrated Score',
    ml_time_lbl: 'Classifier Time',

    err_invalid_file: 'Please select a valid image file (JPEG, PNG, WebP, or BMP).',
    err_file_size: 'File exceeds the 20 MB size limit.',
    err_invalid_marker: 'Please enter a valid positive ArUco marker size (mm).',
    err_invalid_scale: 'Please enter a valid positive scale factor (mm per pixel).',
    err_cam_unavailable: 'Live camera preview is unavailable here. Please use Choose Photo.',
    err_cam_denied: 'Camera permission was denied. Allow camera access in browser settings or use Choose Photo.',
    err_cam_not_found: 'No camera was found on this device. Please use Choose Photo.',
    err_cam_in_use: 'Camera is currently in use by another app. Close it and try again.',
    err_cam_security: 'Live camera requires HTTPS or localhost. On mobile over LAN HTTP, use Choose Photo.',
    err_cam_not_ready: 'Camera is not ready yet. Please wait a moment and try again.',
    err_capture_failed: 'Failed to capture photo. Please try again.',
    err_network: 'Cannot reach the inspection server. Check that the backend is running and try again.',
    err_analysis_failed: 'Analysis failed. Please check the image and try again.',
  },

  hi: {
    btn_diagnostic_override: 'नैदानिक ज्यामितीय जाँच चलाएँ (ML अस्वीकृति ओवरराइड)',
    app_name: 'CrackGauge',
    mode_simple: 'आसान मोड',
    mode_engineer: 'इंजीनियर मोड',
    mode_label: 'मोड चुनें',
    lang_label: 'भाषा',
    history_btn: 'पुरानी जाँच',
    status_online: 'online',
    status_offline: 'बंद (Offline)',
    status_checking: 'जाँच हो रही है...',
    alert_title: 'सूचना',

    home_title_simple: 'कंक्रीट की दरार जाँचें',
    home_subtitle_simple: 'दरार की साफ़ फोटो लें या गैलरी से चुनें।',
    home_title_engineer: 'कंक्रीट दरार माप (Concrete Crack Measurement)',
    home_subtitle_engineer: 'चौड़ाई, लंबाई, दिशा, कैलिब्रेशन और ACI 224R-01 / IS 456 जाँच।',
    btn_take_photo: 'फोटो लें',
    btn_choose_photo: 'गैलरी से फोटो चुनें',

    guide_title: 'फोटो लेने से पहले ध्यान दें',
    guide_tip_1: 'कैमरा दीवार के बिल्कुल सामने सीधा रखें, तिरछा न रखें।',
    guide_tip_2: 'दरार पर अच्छी और बराबर रोशनी हो, गहरी छाया न पड़े।',
    guide_tip_3: 'mm में माप चाहिए तो दरार के पास छपा हुआ ArUco मार्कर कार्ड सीधा रखें।',
    q_ref_card: 'क्या फोटो में छपा हुआ ArUco मार्कर कार्ड रखा है?',
    ref_card_yes: 'हाँ, 50 mm ArUco कार्ड फोटो में है',
    ref_card_no: 'कार्ड नहीं है',
    ref_card_note: 'मिलीमीटर (mm) में सही माप के लिए तय आकार का छपा हुआ ArUco कार्ड ज़रूरी है।',
    ref_guide_title: 'रेफरेंस मार्कर कैसे रखें',
    ref_guide_caption: 'मार्कर और दरार एक ही समतल दीवार पर हों और कैमरा सीधा सामने हो।',
    ref_guide_warn: 'यह केवल उदाहरण चित्र है — कोई भी साधारण कार्ड न रखें। छपे हुए ArUco मार्कर का आकार सेटिंग से मेल खाना चाहिए।',
    q_location: 'यह दरार कहाँ पर है?',
    loc_not_sure: 'पता नहीं (अनिश्चित)',
    loc_humid_outdoor: 'बाहर की दीवार / बारिश / सीलन वाली जगह',
    loc_dry_interior: 'अंदर सूखा कमरा',
    loc_marine_chemical: 'समुद्र / खारे पानी / केमिकल के पास',
    loc_water_retaining: 'पानी की टंकी / हौज़ / नाली',

    eng_settings_title: 'माप और एल्गोरिदम सेटिंग्स',
    cal_source_label: 'कैलिब्रेशन स्रोत',
    cal_none: 'कोई नहीं (केवल पिक्सेल माप)',
    cal_aruco: 'ऑटो ArUco मार्कर (mm)',
    cal_scale: 'सीधा स्केल (mm/pixel)',
    aruco_size_label: 'ArUco मार्कर का वास्तविक आकार (mm)',
    scale_factor_label: 'स्केल फैक्टर (mm प्रति पिक्सेल)',
    profile_label: 'सेगमेंटेशन प्रोफाइल',
    profile_baseline: 'Baseline (Frangi Primary Filter)',
    profile_adaptive: 'Adaptive Recovery (कम कंट्रास्ट)',
    profile_guided: 'Guided Recovery (हल्की दरारें)',
    profile_hysteresis: 'Hysteresis Recovery (डुअल-थ्रेशोल्ड)',
    profile_hybrid: 'Hybrid Recovery (चौड़ी और उखड़ी दरारें)',
    profile_multiscale: 'Multi-Scale Crack Detection (मल्टी-स्केल दरार पहचान)',
    lbl_morphology_summary: 'घटक आकृति वर्गीकरण (अनुमानित)',
    exposure_label: 'वातावरण स्थिति (ACI 224R-01 / IS 456)',

    cam_title: 'लाइव कैमरा',
    cam_btn_capture: 'फोटो खींचें',
    cam_btn_close: 'कैमरा बंद करें',

    preview_title_simple: 'अपनी फोटो जाँचें',
    preview_tip_simple: 'जाँच शुरू करने से पहले देख लें कि दरार साफ़ दिख रही है।',
    preview_cal_ready: '50 mm ArUco मार्कर चुना गया है। मार्कर मिलने पर mm में अनुमानित माप दिखेगा।',
    preview_cal_none: 'रेफरेंस मार्कर नहीं चुना गया है। अभी केवल फोटो के पिक्सेल (px) में माप दिखेगा, असली mm नहीं।',
    preview_title_engineer: 'चुनी हुई फोटो जाँचें',
    btn_start_inspection: 'जाँच शुरू करें',
    btn_choose_another: 'दूसरी फोटो चुनें',

    proc_title_simple: 'फोटो की जाँच हो रही है',
    proc_subtitle_simple: 'कृपया थोड़ा रुकें, फोटो देखी जा रही है।',
    proc_title_engineer: 'दरार विश्लेषण चल रहा है',
    proc_subtitle_engineer: 'प्रीप्रोसेसिंग, सेगमेंटेशन, ज्यामिति माप और जाँच हो रही है।',
    proc_step_1: '1. ग्रेस्केल और कंट्रास्ट सुधार',
    proc_step_2: '2. दरार सेगमेंटेशन',
    proc_step_3: '3. Distance Transform चौड़ाई माप',
    proc_step_4: '4. Skeleton लंबाई और PCA दिशा',

    res_crack_detected: 'दरार मिली है',
    res_no_crack: 'कोई साफ़ दरार नहीं मिली',
    res_no_crack_desc: 'इस फोटो में साफ़ दरार नहीं दिखी। अगर सामने दरार दिख रही है, तो पास से और अच्छी रोशनी में दोबारा फोटो लें।',
    tab_highlighted: 'चिह्नित फोटो',
    tab_original: 'असली फोटो',
    highlight_note: 'रंगीन रेखाएँ केवल फोटो में पहचानी गई दरार दिखाती हैं। हल्के या छाया वाले हिस्से छूट सकते हैं।',
    uncal_title: 'mm में वास्तविक माप उपलब्ध नहीं (केवल फोटो पिक्सेल)',
    uncal_desc: 'फोटो में ArUco रेफरेंस कार्ड नहीं मिला। ऊपर दिया गया माप केवल फोटो के पिक्सेल (px) में है, असली मिलीमीटर (mm) में नहीं। असली माप के लिए 50 mm ArUco कार्ड रखकर दोबारा फोटो लें।',
    est_max_width: 'अधिकतम दरार चौड़ाई',
    est_total_length: 'अनुमानित कुल लंबाई',
    cal_uncertainty_note: 'ये फोटो से निकाले गए अनुमानित माप हैं, जो कैमरा कोण और मार्कर रखने के तरीके पर निर्भर करते हैं।',
    cal_tilt_warn: 'कैमरा मार्कर के सामने थोड़ा तिरछा लग रहा है; माप में अंतर आ सकता है।',
    exposure_uncertain_note: 'दरार की जगह "पता नहीं" चुनी गई है, इसलिए जगह के हिसाब से मानक सीमा तय नहीं की जा सकती। साइट इंजीनियर को दिखाएँ।',
    next_steps_title: 'आगे क्या करें',
    btn_download_pdf_en: 'PDF रिपोर्ट डाउनलोड करें (English)',
    btn_generating_pdf: 'PDF बन रही है...',
    btn_scan_another: 'नई जाँच शुरू करें',

    safety_title: 'ज़रूरी सुरक्षा सूचना',
    safety_text: 'यह केवल फोटो की शुरुआती जाँच है। इससे दरार की गहराई या इमारत की सुरक्षा तय नहीं की जा सकती।',

    risk_low: 'कम चिंता (शुरुआती जाँच)',
    risk_moderate: 'मध्यम — ध्यान रखें',
    risk_elevated: 'अधिक — इंजीनियर को दिखाएँ',
    risk_high: 'गंभीर — तुरंत इंजीनियर से जाँच कराएँ',
    risk_uncalibrated: 'सही mm माप के लिए कार्ड ज़रूरी',
    risk_uncertain_loc: 'जगह अनिश्चित — स्थिति पक्की करें',

    step_no_crack_1: 'अगर सामने दरार दिख रही है, तो अच्छी रोशनी में पास से दोबारा फोटो लें।',
    step_no_crack_2: 'अगर दीवार में सीलन, पपड़ी या उभार दिखे, तो साइट सुपरवाइज़र को बताएँ।',
    step_uncal_1: 'mm में चौड़ाई जानने के लिए दरार के पास 50 mm ArUco मार्कर रखकर दोबारा फोटो लें।',
    step_uncal_2: 'अगर दरार चौड़ी या बढ़ती हुई लगे, तो साइट इंजीनियर को दिखाएँ।',
    step_low_1: 'यह फोटो सहेज कर रखें और कुछ हफ्तों बाद फिर जाँच करें कि दरार बढ़ तो नहीं रही।',
    step_low_2: 'दरार के आसपास सीलन या पानी के निशान पर नज़र रखें।',
    step_mod_1: 'यह फोटो अपने साइट सुपरवाइज़र या सिविल इंजीनियर को दिखाएँ।',
    step_mod_2: 'देखें कि दरार के पास पानी का रिसाव या जंग के दाग तो नहीं हैं।',
    step_high_1: 'तुरंत सिविल या स्ट्रक्चरल इंजीनियर से इस हिस्से की जाँच कराएँ।',
    step_high_2: 'इंजीनियर के देखने से पहले दरार पर प्लास्टर या पेंट न करें।',

    sec_overview: 'A. माप का सारांश',
    sec_visuals: 'B. इमेज विश्लेषण',
    sec_advanced: 'C. उन्नत माप विवरण',
    sec_assessment: 'D. इंजीनियरिंग मूल्यांकन (ACI 224R-01 / IS 456)',
    sec_reports: 'E. रिपोर्ट और डेटा डाउनलोड',
    sec_diagnostics: 'F. बैकएंड सिस्टम जानकारी',
    lbl_max_width: 'अधिकतम चौड़ाई',
    lbl_mean_width: 'औसत चौड़ाई',
    lbl_median_width: 'मध्यम चौड़ाई (Median)',
    lbl_total_length: 'कुल लंबाई',
    lbl_orientation: 'दिशा (Orientation)',
    lbl_coverage: 'दरार क्षेत्र (Coverage)',
    lbl_components: 'हिस्से',
    lbl_cal_status: 'कैलिब्रेशन स्थिति',
    lbl_observed_len: 'देखी गई स्केलेटन लंबाई',
    lbl_gap_len: 'जोड़ी गई गैप लंबाई',
    lbl_int_mean_w: 'आंतरिक औसत चौड़ाई (सिरे छोड़कर)',
    lbl_int_median_w: 'आंतरिक मध्यम चौड़ाई (सिरे छोड़कर)',
    lbl_junc_max_w: 'जंक्शन-रहित अधिकतम चौड़ाई',
    lbl_cal_quality: 'कैलिब्रेशन गुणवत्ता',
    lbl_plane_rect: 'पर्सपेक्टिव सुधार (Rectification)',
    lbl_cal_warnings: 'कैलिब्रेशन चेतावनियाँ',
    lbl_not_recorded: 'उपलब्ध नहीं (पुराना रिकॉर्ड)',
    lbl_yes: 'हाँ (लागू)',
    lbl_no: 'नहीं',
    btn_export_csv: 'CSV डाउनलोड करें',
    btn_exporting_csv: 'CSV बन रही है...',
    btn_download_png: 'PNG डाउनलोड',
    btn_fit_screen: 'फिट',
    lbl_cited_standards: 'इंजीनियरिंग मानक (Standards)',
    lbl_pi_runtime: 'Raspberry Pi बैकएंड सक्रिय',
    lbl_host_runtime: 'वर्तमान बैकएंड सिस्टम',
    lbl_orig_res: 'मूल रिज़ॉल्यूशन (Original)',
    lbl_proc_res: 'प्रोसेसिंग रिज़ॉल्यूशन',
    lbl_proc_time: 'प्रोसेसिंग समय',
    lbl_resize_notice: 'एज डिवाइस पर तेज़ प्रोसेसिंग के लिए बड़ी फ़ोटो को स्केल किया गया है; पिक्सेल (px) माप प्रोसेसिंग इमेज के हैं और मिलीमीटर (mm) माप सही स्केल से परिवर्तित किए गए हैं। बहुत बारीक दरारें डाउनसैंपलिंग में हल्की हो सकती हैं।',
    err_timeout: 'विश्लेषण में समय समाप्त (Timeout) हो गया। कृपया दरार के पास से फ़ोटो लें या पुनः प्रयास करें।',
    err_server_unavailable: 'बैकएंड सर्वर से संपर्क नहीं हो पा रहा है या वह रीस्टार्ट हो रहा है। कृपया कुछ देर बाद प्रयास करें।',
    err_processing_failed: 'फ़ोटो प्रोसेसिंग में त्रुटि आई। कृपया फ़ोटो और सेटिंग्स जांचें।',
    lbl_uncalibrated_short: 'बिना स्केल (px)',

    vtab_original: 'असली फोटो',
    vtab_overlay: 'दरार ओवरले',
    vtab_crack_mask: 'बाइनरी मास्क',
    vtab_width_heatmap: 'चौड़ाई हीटमैप',
    vtab_length_map: 'लंबाई स्केलेटन',
    vtab_orientation_map: 'PCA दिशा',
    vtab_rectified_marker: 'ArUco मार्कर',

    hist_title: 'पुरानी जाँच',
    hist_saved_count: 'सहेजी गई जाँच',
    hist_search_placeholder: 'फोटो के नाम से खोजें...',
    hist_all_dates: 'सभी तारीखें',
    hist_today: 'आज',
    hist_7days: 'पिछले 7 दिन',
    hist_export_all: 'सभी CSV डाउनलोड',
    hist_empty: 'अभी कोई जाँच सहेजी नहीं गई है।',
    hist_open: 'खोलें',
    hist_pdf: 'PDF (EN)',
    hist_csv: 'CSV',
    hist_delete: 'हटाएँ',
    hist_confirm_delete: 'क्या आप इस जाँच को हटाना चाहते हैं? यह वापस नहीं आ सकेगी।',
    hist_cal_mm: 'कैलिब्रेटेड (mm)',
    hist_cal_px: 'बिना स्केल (केवल px)',

    err_invalid_file: 'कृपया सही फोटो फ़ाइल चुनें (JPEG, PNG, WebP या BMP)।',
    err_file_size: 'फोटो का आकार 20 MB से अधिक है।',
    err_invalid_marker: 'कृपया 50 mm जैसा सही धनात्मक मार्कर आकार लिखें।',
    err_invalid_scale: 'कृपया सही धनात्मक स्केल मान (mm/pixel) लिखें।',
    err_cam_unavailable: 'यहाँ लाइव कैमरा उपलब्ध नहीं है। कृपया "गैलरी से फोटो चुनें" दबाएँ।',
    err_cam_denied: 'कैमरा की अनुमति नहीं मिली। ब्राउज़र सेटिंग से अनुमति दें या "गैलरी से फोटो चुनें" दबाएँ।',
    err_cam_not_found: 'इस डिवाइस पर कोई कैमरा नहीं मिला। कृपया "गैलरी से फोटो चुनें" दबाएँ।',
    err_cam_in_use: 'कैमरा अभी किसी दूसरे ऐप में चल रहा है। उसे बंद करके फिर कोशिश करें।',
    err_cam_security: 'लाइव कैमरा के लिए HTTPS या localhost ज़रूरी है। मोबाइल पर "फोटो चुनें" इस्तेमाल करें।',
    err_cam_not_ready: 'कैमरा अभी तैयार नहीं है। कृपया एक पल रुककर दोबारा दबाएँ।',
    err_capture_failed: 'फोटो खींचने में समस्या हुई। कृपया दोबारा कोशिश करें।',
    err_network: 'सर्वर से संपर्क नहीं हो पा रहा। कृपया जाँच लें कि बैकएंड चालू है।',
    err_analysis_failed: 'जाँच पूरी नहीं हो सकी। कृपया फोटो बदलकर दोबारा कोशिश करें।',

    profile_auto: 'ऑटो (अनुशंसित)',
    simple_auto_note: 'स्वचालित प्रोफाइल चयन सक्रिय है — सिस्टम प्रत्येक फोटो के लिए उपयुक्त विधि चुनता है।',
    auto_selected_lbl: 'चयनित प्रोफाइल',
    auto_rationale_lbl: 'चयन का कारण',
    auto_fallback_lbl: 'बैकअप प्रोफाइल लागू किया गया',

    auth_login_title: 'CrackGauge में लॉग इन करें',
    auth_register_title: 'नया लोकल खाता बनाएँ',
    auth_offline_note: '100% ऑफलाइन लोकल खाता — पासवर्ड और जाँच इतिहास केवल इसी डिवाइस पर सुरक्षित रहता है।',
    auth_tab_login: 'लॉग इन',
    auth_tab_register: 'नया खाता',
    auth_username_label: 'यूज़रनेम',
    auth_username_ph: 'जैसे: inspector_01',
    auth_password_label: 'पासवर्ड',
    auth_password_ph: 'कम से कम 8 अक्षर',
    auth_password_hint: 'कम से कम 8 अक्षर रखें। Argon2id से लोकल सुरक्षित है।',
    auth_role_label: 'उपयोगकर्ता भूमिका',
    auth_role_operator: 'फील्ड ऑपरेटर (आसान मोड)',
    auth_role_engineer: 'स्ट्रक्चरल इंजीनियर (इंजीनियर मोड)',
    auth_btn_login: 'लॉग इन करें',
    auth_btn_register: 'खाता बनाएँ',
    auth_submitting: 'प्रतीक्षा करें...',
    auth_logout: 'लॉग आउट',
    auth_signed_in_as: 'लॉग इन:',
    auth_err_required: 'कृपया यूज़रनेम और पासवर्ड दोनों लिखें।',
    auth_err_failed: 'लॉग इन असफल रहा। कृपया यूज़रनेम और पासवर्ड जांचें।',

    rel_section_title: 'ऑफलाइन विश्वसनीयता जाँच',
    rel_withheld_banner: 'मुख्य माप छिपाए गए हैं — विश्वसनीयता जाँच में स्पष्ट दरार की पुष्टि नहीं हुई।',
    rel_eng_diag_title: 'अपुष्ट डायग्नोस्टिक माप (केवल इंजीनियरिंग समीक्षा हेतु)',
    rel_flags_lbl: 'जाँच संकेत',
    lbl_not_measured: 'माप नहीं हुआ',
    lbl_seg_skipped: 'सेगमेंटेशन रोका गया (अनुपयुक्त छवि)',
    rej_reason_lbl: 'कारण',
    btn_retake_upload: 'दोबारा लें / दूसरी फोटो अपलोड करें',
    ml_gate_lbl: 'ऑफलाइन इनपुट क्लासिफायर (MobileNetV3-Small)',
    ml_score_lbl: 'कैलिब्रेटेड स्कोर',
    ml_time_lbl: 'क्लासिफायर समय',
  },
};

export function t(lang, key) {
  const dict = TRANSLATIONS[lang] || TRANSLATIONS.en;
  return dict[key] ?? TRANSLATIONS.en[key] ?? key;
}

export function translateOrientation(lang, dominantType) {
  const raw = String(dominantType || '').trim();
  const low = raw.toLowerCase();
  if (low.includes('horizontal')) {
    return lang === 'hi' ? 'आड़ी (Horizontal)' : 'Horizontal';
  }
  if (low.includes('vertical')) {
    return lang === 'hi' ? 'खड़ी (Vertical)' : 'Vertical';
  }
  if (low.includes('diagonal') || low.includes('oblique')) {
    return lang === 'hi' ? 'तिरछी (Diagonal / Oblique)' : 'Diagonal / Oblique';
  }
  if (!raw || low.includes('undetermined') || low.includes('unknown')) {
    return lang === 'hi' ? 'अनिश्चित (Undetermined)' : 'Undetermined';
  }
  return raw;
}

export function translateCalibrationStatus(lang, status) {
  const s = String(status || '').toLowerCase();
  if (lang !== 'hi') {
    switch (s) {
      case 'calibrated': return 'Calibrated (ArUco)';
      case 'manual_scale': return 'Calibrated (Manual Scale)';
      case 'marker_not_detected': return 'ArUco Marker Not Detected';
      case 'marker_not_configured': return 'No Reference Marker Configured';
      default: return 'Uncalibrated';
    }
  }
  switch (s) {
    case 'calibrated': return 'कैलिब्रेटेड (ArUco मार्कर)';
    case 'manual_scale': return 'कैलिब्रेटेड (मैनुअल स्केल)';
    case 'marker_not_detected': return 'ArUco मार्कर नहीं मिला';
    case 'marker_not_configured': return 'कोई रेफरेंस मार्कर नहीं चुना गया';
    default: return 'बिना कैलिब्रेशन (केवल px)';
  }
}

export function translateCalibrationQuality(lang, quality) {
  if (!quality) return t(lang, 'lbl_not_recorded');
  const q = String(quality).toLowerCase();
  if (lang !== 'hi') {
    switch (q) {
      case 'good': return 'Good';
      case 'moderate_tilt': return 'Moderate Tilt Detected';
      case 'poor': return 'Poor / Distorted Marker';
      case 'manual': return 'Manual Scale';
      default: return quality;
    }
  }
  switch (q) {
    case 'good': return 'अच्छा (Good)';
    case 'moderate_tilt': return 'हल्का तिरछापन (Moderate Tilt)';
    case 'poor': return 'खराब / तिरछा मार्कर (Poor)';
    case 'manual': return 'मैनुअल स्केल';
    default: return quality;
  }
}

export function translateTolerableStatus(lang, status) {
  const s = String(status || '').toLowerCase();
  if (lang !== 'hi') {
    switch (s) {
      case 'within_tolerable_limit': return 'Within Tolerable Limit';
      case 'exceeds_tolerable_limit': return 'Exceeds Tolerable Limit';
      case 'significantly_exceeds_limit': return 'Significantly Exceeds Limit';
      case 'exposure_unknown': return 'Exposure Unknown (Limit Unconfirmed)';
      case 'uncalibrated_guidance_only': return 'Uncalibrated (Guidance Only)';
      default: return status || 'Evaluated';
    }
  }
  switch (s) {
    case 'within_tolerable_limit': return 'स्वीकार्य सीमा के भीतर';
    case 'exceeds_tolerable_limit': return 'स्वीकार्य सीमा से अधिक';
    case 'significantly_exceeds_limit': return 'सीमा से बहुत अधिक';
    case 'exposure_unknown': return 'जगह अनिश्चित (सीमा तय नहीं)';
    case 'uncalibrated_guidance_only': return 'बिना स्केल (केवल मार्गदर्शन)';
    default: return status || 'मूल्यांकित';
  }
}

export function translateRiskLevel(lang, risk) {
  const r = String(risk || '').toLowerCase();
  if (lang !== 'hi') {
    switch (r) {
      case 'low': return 'Low';
      case 'moderate': return 'Moderate';
      case 'high': return 'High';
      case 'exposure_unknown': return 'Exposure Unknown';
      case 'uncalibrated_qualitative': return 'Uncalibrated';
      default: return risk || '—';
    }
  }
  switch (r) {
    case 'low': return 'कम';
    case 'moderate': return 'मध्यम';
    case 'high': return 'अधिक';
    case 'exposure_unknown': return 'जगह अनिश्चित';
    case 'uncalibrated_qualitative': return 'बिना स्केल';
    default: return risk || '—';
  }
}

export function translateRiskCategory(lang, category, isUncertainLocation = false) {
  if ((isUncertainLocation || category === 'exposure_unknown') && category !== 'uncalibrated_screening') {
    return t(lang, 'risk_uncertain_loc');
  }
  switch (category) {
    case 'low': return t(lang, 'risk_low');
    case 'moderate': return t(lang, 'risk_moderate');
    case 'elevated': return t(lang, 'risk_elevated');
    case 'high_concern': return t(lang, 'risk_high');
    case 'uncalibrated_screening':
    default: return t(lang, 'risk_uncalibrated');
  }
}

export function getSimpleNextSteps(lang, result, isUncertainLocation = false) {
  const pixels = Number(result?.summary?.crack_pixels || 0);
  if (pixels === 0) {
    return [t(lang, 'step_no_crack_1'), t(lang, 'step_no_crack_2')];
  }
  const isCalibrated = Boolean(result?.summary?.calibration?.is_calibrated);
  if (!isCalibrated) {
    return [t(lang, 'step_uncal_1'), t(lang, 'step_uncal_2')];
  }
  const cat = result?.consequences?.overall_risk_category;
  if (isUncertainLocation || cat === 'exposure_unknown') {
    return [t(lang, 'step_mod_1'), t(lang, 'step_mod_2')];
  }
  if (cat === 'elevated' || cat === 'high_concern') {
    return [t(lang, 'step_high_1'), t(lang, 'step_high_2')];
  }
  if (cat === 'moderate') {
    return [t(lang, 'step_mod_1'), t(lang, 'step_mod_2')];
  }
  return [t(lang, 'step_low_1'), t(lang, 'step_low_2')];
}

export function translateReliabilityFlags(lang, flags) {
  if (!Array.isArray(flags) || flags.length === 0) return '';
  const mapEn = {
    prominent_face_detected: 'Human face detected in frame',
    heterogeneous_non_concrete_scene: 'Multi-object / non-concrete scene detected',
    unsuitable_image_quality: 'Blank frame, severe blur, or extreme exposure',
    uncertain_surface_suitability: 'Surface suitability could not be confirmed',
    no_coherent_crack_component: 'No coherent crack-like component isolated',
    low_local_contrast: 'Low contrast against surrounding surface',
    high_fragmentation: 'Highly fragmented / scattered edge noise',
    moderate_fragmentation: 'Moderately fragmented detections',
    repetitive_linear_texture: 'Repetitive parallel surface texture (e.g., wood/fabric)',
    regular_grid_pattern: 'Regular grid / joint pattern detected',
    manufactured_joint_suspected: 'Straight orthogonal joint / tile-grout geometry suspected',
    non_mineral_surface_cue: 'Warm / non-mineral surface coloration',
    bright_core_shadow_cue: 'Parallel shadows flanking a bright strip/cable',
    ml_non_concrete_unsuitable: 'Offline classifier identified non-concrete / unrelated scene',
    ml_non_concrete_monochrome_review: 'Monochrome input flagged for conservative review',
    ml_uncertain_classification: 'Offline classifier confidence/margin below threshold',
    ml_uncracked_concrete: 'Offline classifier indicated uncracked concrete surface',
    ml_disagreement_uncertain: 'Classifier and segmentation disagreed; marked uncertain',
    ml_manual_inspection_override: 'Engineer Mode manual geometric override (ML non-concrete disagreement)',
    ml_classifier_unavailable: 'Offline ML classifier unavailable; manual review required',
  };
  const mapHi = {
    prominent_face_detected: 'फ़्रेम में मानव चेहरा पाया गया',
    heterogeneous_non_concrete_scene: 'अनेक वस्तुओं वाला / गैर-कंक्रीट दृश्य',
    unsuitable_image_quality: 'खाली फ़्रेम, अत्यधिक धुंधलापन या खराब रोशनी',
    uncertain_surface_suitability: 'सतह की उपयुक्तता की पुष्टि नहीं हो सकी',
    no_coherent_crack_component: 'कोई स्पष्ट दरार आकृति नहीं मिली',
    low_local_contrast: 'आसपास की सतह की तुलना में बहुत कम कंट्रास्ट',
    high_fragmentation: 'अत्यधिक बिखरे हुए छोटे किनारे/शोर',
    moderate_fragmentation: 'मध्यम बिखराव वाले हिस्से',
    repetitive_linear_texture: 'दोहराव वाली समानांतर सतह बनावट (जैसे लकड़ी/कपड़ा)',
    regular_grid_pattern: 'नियमित ग्रिड / टाइल जोड़ पैटर्न',
    manufactured_joint_suspected: 'सीधा समकोण जोड़ / टाइल-ग्राउट ज्यामिति संदिग्ध',
    non_mineral_surface_cue: 'गर्म / गैर-कंक्रीट सतह रंग',
    bright_core_shadow_cue: 'चमकदार पट्टी/केबल के किनारे की समानांतर छाया',
    ml_non_concrete_unsuitable: 'ऑफलाइन क्लासिफायर ने गैर-कंक्रीट / असंबद्ध दृश्य पहचाना',
    ml_non_concrete_monochrome_review: 'मोनोक्रोम छवि रूढ़िवादी समीक्षा के लिए चिह्नित',
    ml_uncertain_classification: 'ऑफलाइन क्लासिफायर स्कोर सीमा से कम है',
    ml_uncracked_concrete: 'ऑफलाइन क्लासिफायर ने बिना दरार वाली कंक्रीट सतह बताई',
    ml_disagreement_uncertain: 'क्लासिफायर और सेगमेंटेशन में असहमति; अनिश्चित चिह्नित',
    ml_manual_inspection_override: 'इंजीनियर मोड मैनुअल ज्यामितीय ओवरराइड (ML असहमति)',
    ml_classifier_unavailable: 'ऑफलाइन ML क्लासिफायर उपलब्ध नहीं है; मैनुअल समीक्षा आवश्यक',
  };
  const m = lang === 'hi' ? mapHi : mapEn;
  return flags.map((f) => m[f] || f).join('; ');
}
