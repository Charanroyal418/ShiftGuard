"""Modular cardiac investigation schemas & acute symptom safety support.

Research-oriented clinical decision support prototypes only.
Never substitutes for emergency care or clinician interpretation of ECG / serial troponin.
"""


CARDIAC_MODALITIES = [
    {
        "id": "uci_stress_ecg_summary",
        "name": "UCI Tabular Stress & Angiography Indicators",
        "status": "implemented",
        "attributes": ["restecg (0-2)", "thalach (bpm)", "exang (0/1)", "oldpeak (ST depression)", "slope (1-3)", "ca (0-3 vessels)", "thal (3/6/7)"],
        "dataset": "UCI Heart Disease (Cleveland, Hungarian, Switzerland, VA; n=887)",
        "notes": "Integrated directly into ML preprocessing pipelines and custom weighted RBF kernel.",
    },
    {
        "id": "ecg_waveform",
        "name": "12-Lead ECG Waveform & Interval Pipeline",
        "status": "awaiting_dataset",
        "attributes": ["Heart rhythm", "PR interval (ms)", "QRS duration (ms)", "QT/QTc (ms)", "ST elevation/depression vector", "T-wave inversion"],
        "dataset": "Awaiting PTB-XL or MIT-BIH integration",
        "notes": "Requires separate waveform/interval preprocessing; intentionally isolated from UCI tabular risk model.",
    },
    {
        "id": "echocardiography",
        "name": "Echocardiography (ECHO) Structural Module",
        "status": "awaiting_dataset",
        "attributes": ["LVEF (%)", "LVEDD / LVESD (mm)", "Septal/posterior wall thickness", "Valvular regurgitation/stenosis grade", "Regional wall-motion abnormality"],
        "dataset": "Awaiting EchoNet-Dynamic / institutional ECHO cohort",
        "notes": "Separate modality pipeline planned; not combined with incompatible CAD screening targets.",
    },
    {
        "id": "tmt_holter",
        "name": "TMT Exercise Protocol & Holter Monitoring",
        "status": "experimental_schema",
        "attributes": ["Bruce stage duration", "Duke Treadmill Score", "Chronotropic index", "24h PVC burden", "Arrhythmia episodes"],
        "dataset": "Awaiting longitudinal exercise/ambulatory ECG dataset",
        "notes": "Schema defined for future multimodal fusion.",
    },
    {
        "id": "biomarkers_imaging",
        "name": "Blood Biomarkers, Cardiac MRI & Coronary CT Angiography",
        "status": "awaiting_dataset",
        "attributes": ["Serial hs-Troponin", "CRP", "HbA1c", "Creatinine / eGFR", "CAC Agatston score", "CCTA stenosis %", "LGE on Cardiac MRI"],
        "dataset": "Awaiting MIMIC-IV / clinical biomarker repository access",
        "notes": "Serial troponin trends require acute clinical interpretation and cannot be inferred from UCI baseline labs.",
    },
]


def assess_acute_symptoms(payload: dict) -> dict:
    """Safety-first triage support for acute cardiac symptoms.

    CRITICAL SAFETY INVARIANTS:
    1. Never diagnoses a panic attack by excluding myocardial infarction / ACS.
    2. Never invokes the chronic UCI CAD classifier to rule out an acute emergency.
    3. Prioritizes urgent emergency medical evaluation for red-flag presentations.
    """
    chest_discomfort = bool(payload.get("chest_discomfort", False))
    breathlessness = bool(payload.get("breathlessness", False))
    sweating = bool(payload.get("sweating", False))
    dizziness = bool(payload.get("dizziness", False))
    palpitations = bool(payload.get("palpitations", False))
    fainting = bool(payload.get("fainting", False))
    onset_minutes = payload.get("onset_minutes")
    ecg_interpreted = bool(payload.get("ecg_interpreted", False))
    troponin_interpreted = bool(payload.get("troponin_interpreted", False))

    red_flags = []
    if chest_discomfort:
        red_flags.append("Active chest discomfort/pressure")
    if breathlessness:
        red_flags.append("Shortness of breath / dyspnea")
    if sweating:
        red_flags.append("Diaphoresis (unexplained sweating)")
    if fainting:
        red_flags.append("Syncope / fainting episode")
    if dizziness and (chest_discomfort or palpitations or breathlessness):
        red_flags.append("Dizziness paired with cardiopulmonary symptoms")

    any_symptom = any([chest_discomfort, breathlessness, sweating, dizziness, palpitations, fainting])

    if not any_symptom:
        triage_level = "no_acute_symptoms_reported"
        headline = "No acute symptoms reported in screening form"
        guidance = (
            "No acute red-flag symptoms were checked. Note that absence of entered symptoms in a research form "
            "does not clinically exclude cardiovascular disease."
        )
    elif len(red_flags) > 0:
        triage_level = "urgent_emergency_guidance"
        headline = "Urgent Medical Evaluation Recommended"
        guidance = (
            "One or more acute cardiopulmonary red-flag symptoms are present. Seek immediate emergency medical "
            "evaluation (emergency services / urgent ED assessment). Do NOT rely on this software or a chronic risk "
            "score to rule out acute coronary syndrome, and never assume symptoms represent a panic attack."
        )
    else:
        triage_level = "clinical_evaluation_advised"
        headline = "Prompt Clinical Assessment Advised"
        guidance = (
            "Non-specific symptoms (e.g., isolated palpitations or mild dizziness) still warrant timely evaluation by "
            "a healthcare professional. Automated tools cannot rule out arrhythmia or ischemia without clinical exam."
        )

    pending_clinical = []
    if not ecg_interpreted:
        pending_clinical.append("12-lead ECG requires clinician interpretation.")
    if not troponin_interpreted:
        pending_clinical.append("Serial cardiac troponin testing requires laboratory & clinician interpretation.")

    return {
        "module": "Acute Symptom Safety Assessment (Non-Diagnostic Support)",
        "triage_level": triage_level,
        "headline": headline,
        "guidance": guidance,
        "red_flags_detected": red_flags,
        "onset_minutes": onset_minutes,
        "pending_clinical_checks": pending_clinical,
        "safety_invariants": [
            "Chronic UCI ML risk models are NOT used to evaluate or rule out acute heart attack.",
            "System never diagnoses anxiety/panic attack by exclusion.",
            "ECG and serial troponin require licensed clinician interpretation.",
        ],
    }
