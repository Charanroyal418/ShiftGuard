import type { EvidencePassage, PredictionResponse, ReliabilityEvaluateResponse } from "../types/api";

export const TASK_PLAIN_INFO: Record<
  string,
  { title: string; summary: string; positiveLabel: string; negativeLabel: string }
> = {
  heart_disease_cleveland: {
    title: "Heart Disease Risk (Cleveland)",
    summary: "Evaluates coronary artery disease likelihood using 13 standard patient exam and stress-test measures.",
    positiveLabel: "Higher likelihood of coronary artery disease",
    negativeLabel: "Lower likelihood of coronary artery disease",
  },
  heart_disease_multisite: {
    title: "Multi-Hospital Heart Disease Risk",
    summary: "Evaluates heart disease patterns trained across four different hospital populations.",
    positiveLabel: "Higher likelihood of coronary artery disease",
    negativeLabel: "Lower likelihood of coronary artery disease",
  },
  heart_disease_harmonized_external: {
    title: "Cross-Hospital Heart Disease Risk",
    summary: "Uses 5 shared everyday clinical measures designed for transfer across hospitals.",
    positiveLabel: "Higher likelihood of coronary artery disease",
    negativeLabel: "Lower likelihood of coronary artery disease",
  },
  z_alizadeh_sani_cad: {
    title: "Coronary Artery Disease (Detailed Exam & Lab)",
    summary: "Combines symptoms, blood test labs, ECG findings, and ultrasound heart measurements.",
    positiveLabel: "Higher likelihood of coronary artery disease",
    negativeLabel: "Lower likelihood of coronary artery disease",
  },
  ecg_abnormality_ptbxl: {
    title: "12-Lead ECG Screening",
    summary: "Screens structured 12-lead ECG measurements for abnormal heart electrical patterns (not a CAD diagnosis).",
    positiveLabel: "Abnormal 12-lead ECG pattern detected",
    negativeLabel: "Normal resting ECG pattern",
  },
  echo_post_mi_survival_baseline: {
    title: "Post-Heart-Attack 1-Year Survival (Exploratory)",
    summary: "Exploratory research benchmark using baseline ultrasound heart measurements from 74 records.",
    positiveLabel: "Higher 1-year survival likelihood",
    negativeLabel: "Lower 1-year survival likelihood",
  },
};

export function getTaskFriendlyTitle(taskId: string): string {
  return TASK_PLAIN_INFO[taskId]?.title ?? taskId;
}

export function getTaskFriendlySummary(taskId: string): string {
  return TASK_PLAIN_INFO[taskId]?.summary ?? "Cardiovascular research assessment.";
}

export function getModelFriendlyName(modelName: string | null | undefined): string {
  if (!modelName) return "Research model";
  const map: Record<string, string> = {
    random_forest: "Decision Forest Model",
    logistic_regression: "Statistical Risk Model",
    gradient_boosting: "Boosted Risk Model",
    xgboost: "Gradient Boosted ECG Model",
    soft_voting_ensemble: "Combined Ensemble Model",
    decision_tree: "Decision Tree Benchmark",
  };
  return map[modelName] ?? modelName;
}

export function getCalibrationFriendlyLabel(method: string | null | undefined): string {
  if (!method || method === "uncalibrated") return "Direct model output (no adjustment needed)";
  const map: Record<string, string> = {
    isotonic: "Adjusted for better probability accuracy",
    platt_sigmoid: "Smoothed probability adjustment",
    temperature_scaling: "Confidence-scaled probability adjustment",
  };
  return map[method] ?? "Adjusted probability estimate";
}

export function getUncertaintySummary(entropyNorm: number | null | undefined): {
  level: "Low" | "Moderate" | "High" | "Unavailable";
  description: string;
} {
  if (entropyNorm === null || entropyNorm === undefined) {
    return { level: "Unavailable", description: "Uncertainty could not be calculated for this entry." };
  }
  if (entropyNorm < 0.35) {
    return { level: "Low", description: "The model's confidence is clear and consistent." };
  }
  if (entropyNorm < 0.7) {
    return { level: "Moderate", description: "There is moderate uncertainty; interpret alongside additional context." };
  }
  return { level: "High", description: "The input sits near the model's decision boundary." };
}

export function getFriendlyRejectionExplanation(
  result: PredictionResponse,
  reliability?: ReliabilityEvaluateResponse | null,
): string {
  const reasons = result.abstention_reasons ?? [];
  const missingPct = Math.round((result.input_quality.missing_fraction ?? 0) * 100);
  const maxPct = Math.round((result.input_quality.max_missing_fraction_allowed ?? 0.35) * 100);

  if (reasons.includes("MISSING_REQUIRED_FEATURES")) {
    return `Too much patient information is missing (${missingPct}% missing, above the ${maxPct}% safety limit). Fill in the missing measurements and try again.`;
  }
  if (reasons.includes("INVALID_INPUT")) {
    return "One or more entered numbers fall outside realistic medical ranges. Check your numbers and submit again.";
  }
  if (reasons.includes("HIGH_UNCERTAINTY") && (reasons.includes("OOD_DETECTED") || reasons.includes("OUT_OF_DISTRIBUTION"))) {
    return "The entered values differ from the patients used to train this model and the model is too uncertain to give a reliable result.";
  }
  if (reasons.includes("OOD_DETECTED") || reasons.includes("OUT_OF_DISTRIBUTION")) {
    return "The entered values differ noticeably from the data used to train this model, so a result was withheld for safety.";
  }
  if (reasons.includes("HIGH_UNCERTAINTY")) {
    return "The model is too uncertain about this combination of measurements to give a reliable result.";
  }
  if (reasons.includes("LOW_SIGNAL_QUALITY")) {
    return "Too many ECG quality noise flags are present to provide a dependable reading.";
  }
  const backendMsg = reliability?.reliability_explanation?.next_steps?.[0];
  return (
    backendMsg ??
    "Some information is missing or the entered values differ significantly from the data used to train the model."
  );
}

export function dedupeEvidenceByDocument(passages: EvidencePassage[]): EvidencePassage[] {
  const seen = new Set<string>();
  const out: EvidencePassage[] = [];
  for (const p of passages) {
    if (seen.has(p.document_id)) continue;
    seen.add(p.document_id);
    out.push(p);
  }
  return out;
}

const FEATURE_FRIENDLY_NAMES: Record<string, string> = {
  age: "Patient Age",
  Age: "Patient Age",
  age_at_heart_attack: "Age at Heart Attack",
  sex: "Biological Sex",
  Sex: "Biological Sex",
  cp: "Chest Pain Type",
  trestbps: "Resting Blood Pressure",
  BP: "Resting Blood Pressure",
  chol: "Serum Cholesterol",
  fbs: "Fasting Blood Sugar (> 120 mg/dL)",
  fbs_gt_120: "Fasting Blood Sugar (> 120 mg/dL)",
  restecg: "Resting ECG Result",
  thalach: "Maximum Heart Rate (Exercise)",
  exang: "Exercise-Induced Chest Pain",
  exertional_or_exercise_angina: "Exercise-Induced Chest Pain",
  oldpeak: "ST Depression (Exercise)",
  slope: "Exercise ST Segment Slope",
  ca: "Major Vessels (Fluoroscopy)",
  thal: "Thalassemia Stress Test",
  pct_predicted_max_hr: "Achieved % of Max Heart Rate",
  st_depression_hr_ratio: "ST Depression per Heartbeat Ratio",
  rate_pressure_proxy: "Heart Workload Estimate",
  EF_TTE: "Heart Pumping Strength (EF)",
  "EF-TTE": "Heart Pumping Strength (EF)",
  "Region RWMA": "Wall Motion Abnormality",
  "Typical Chest Pain": "Typical Chest Pain",
  fractional_shortening: "Heart Muscle Contraction",
  epss: "Mitral Valve Opening Separation",
  lvdd: "Heart Chamber Size (LVDD)",
  wall_motion_index: "Wall Motion Index",
  pericardial_effusion: "Fluid Around the Heart",
};

export function getFeatureFriendlyName(rawFeature: string): string {
  return FEATURE_FRIENDLY_NAMES[rawFeature] ?? rawFeature.replace(/_/g, " ");
}
