export type PredictionStatus = "ACCEPTED" | "ABSTAINED" | "INVALID_INPUT" | "UNSUPPORTED_TASK" | "ERROR";

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  timestamp_utc: string;
  components: {
    loaded_models?: number;
    xai_ready_tasks?: number;
    retrieval_index_ready?: boolean;
  };
}

export interface ModuleStatus {
  name: string;
  phase: number;
  status: string;
  note: string;
}

export interface SystemStatusResponse {
  app_name: string;
  version: string;
  research_notice: string;
  database_url_scheme: string;
  loaded_models_count: number;
  retrieval_index_status: {
    ready?: boolean;
    chunk_count?: number;
    document_count?: number;
    index_version?: string | null;
    semantic_backend?: string | null;
  };
  generation_service_status: {
    external_llm_enabled?: boolean;
    provider?: string;
    model?: string | null;
    patient_data_never_sent_externally?: boolean;
  };
  modules: ModuleStatus[];
}

export interface TaskSummary {
  task_id: string;
  task_name: string;
  clinical_objective: string;
  dataset_source: string;
  input_modality: string;
  classification_type: string;
  status: string;
  external_validation_available: boolean;
  model_loaded: boolean;
  selected_model: string | null;
  limitations: string[];
  blocker_details: string | null;
}

export interface ModelSummary {
  task_id: string;
  model_name: string;
  model_version: string;
  selection_status: string;
  score_kind: string;
  raw_input_feature_count: number;
  transformed_feature_count: number;
  reliability_ready: boolean;
  explainability_ready: boolean;
}

export interface ModelDetailResponse {
  task_id: string;
  model_name: string;
  model_version: string;
  dataset_fingerprint: string;
  selection_status: string;
  score_kind: string;
  selected_threshold: number;
  label_mapping: Record<string, string>;
  raw_input_columns: string[];
  transformed_feature_count: number;
  calibration_method: string | null;
  policy_version: string | null;
  explainer_method: string | null;
  limitations: string[];
  research_use_only: boolean;
}

export interface SchemaFieldOption {
  value: number | string;
  label: string;
}

export interface SchemaFieldDef {
  name: string;
  label: string;
  group: string;
  data_type: "float" | "integer" | "categorical";
  unit: string;
  description: string;
  required_for_low_missingness: boolean;
  allow_null: boolean;
  min_value: number | null;
  max_value: number | null;
  options: SchemaFieldOption[] | null;
}

export interface ModelSchemaResponse {
  task_id: string;
  model_name: string;
  model_version: string;
  max_missing_fraction_allowed: number;
  field_count: number;
  fields: SchemaFieldDef[];
  synthetic_example_case: {
    label: string;
    features: Record<string, number | string | null>;
  };
}

export interface FeatureContributionItem {
  feature: string;
  contribution: number;
  abs_contribution?: number;
  direction?: string;
  raw_value?: unknown;
  unit?: string;
  description?: string;
  is_engineered?: boolean;
  transformed_components?: Array<{
    transformed_feature: string;
    contribution: number;
    component_type: string;
  }>;
  components?: Array<{
    transformed_feature: string;
    contribution: number;
    component_type: string;
  }>;
}

export interface ReliabilityDetailItem {
  reason_code: string;
  measured_score: number | string | null;
  threshold: number | string | null;
  comparison: string;
  explanation: string;
}

export interface ReliabilityExplanation {
  prediction_status: PredictionStatus;
  policy_version?: string | null;
  reason_codes: string[];
  details: ReliabilityDetailItem[];
  next_steps: string[];
  uncertainty_and_calibration_glossary?: Record<
    string,
    {
      value: unknown;
      available: boolean;
      definition: string;
      range: string;
      direction: string;
      limitations: string;
      note?: string;
    }
  >;
}

export interface ExplainResponse {
  request_id?: string;
  task_id: string;
  model_version: string | null;
  explainer_version?: string;
  prediction_status: PredictionStatus;
  predicted_class: number | null;
  predicted_label: string | null;
  raw_model_output?: number | null;
  calibrated_probability?: number | null;
  baseline_output?: number | null;
  explanation_method: string;
  explained_output: string;
  output_scale: string | null;
  additivity_max_abs_error?: number | null;
  additivity_mean_abs_error?: number | null;
  feature_contributions: FeatureContributionItem[];
  top_positive_features?: FeatureContributionItem[];
  top_negative_features?: FeatureContributionItem[];
  grouped_conservation_diff?: number;
  reliability_explanation?: ReliabilityExplanation;
  modality_status?: string;
  limitations: string[];
  plain_language_summary?: string;
  status?: string;
  reason?: string;
  research_use_only: boolean;
}

export interface EvidencePassage {
  document_id: string;
  chunk_id: string;
  source_title: string;
  source_url: string;
  publication_date: string | null;
  publisher_or_journal: string | null;
  doi: string | null;
  pmid: string | null;
  pmcid: string | null;
  license_or_reuse_conditions: string | null;
  relevant_section: string;
  retrieved_passage: string;
  retrieval_score: number;
  retrieval_method: string;
  source_limitations: string | null;
}

export interface PredictionRequest {
  task_id: string;
  model_version?: string | null;
  features: Record<string, unknown>;
  include_explanation?: boolean;
  include_evidence?: boolean;
  top_k_features?: number;
  evidence_top_k?: number;
}

export interface PredictionResponse {
  request_id: string;
  task_id: string;
  prediction_timestamp_utc?: string | null;
  model_name?: string | null;
  model_version: string | null;
  prediction_status: PredictionStatus;
  predicted_class: number | null;
  predicted_label: string | null;
  model_score: number | null;
  calibrated_probability: number | null;
  calibration?: {
    method?: string | null;
    status?: string | null;
  };
  uncertainty: {
    entropy_norm?: number | null;
    entropy_threshold_norm?: number | null;
    ensemble_std?: number | null;
    ensemble_disagreement_rate?: number | null;
    conformal_set?: number[] | null;
  };
  ood_assessment: {
    mahalanobis_distance?: number | null;
    mahalanobis_threshold?: number | null;
    isolation_forest_score?: number | null;
    isolation_forest_threshold?: number | null;
    is_ood_mahalanobis?: boolean;
    is_ood_isolation_forest?: boolean;
    is_ood_severe_mahalanobis?: boolean;
    is_ood_combined?: boolean;
    is_ood_flagged?: boolean;
  };
  input_quality: {
    status?: string | null;
    missing_fraction?: number | null;
    missing_count?: number | null;
    expected_feature_count?: number | null;
    missing_features?: string[];
    max_missing_fraction_allowed?: number | null;
    warnings?: string[];
  };
  thresholds?: Record<string, number>;
  abstention_reasons: string[];
  explanation: ExplainResponse | null;
  evidence: EvidencePassage[];
  limitations: string[];
  research_use_only: boolean;
}

export interface ReliabilityEvaluateResponse {
  request_id: string;
  task_id: string;
  model_name?: string | null;
  model_version: string | null;
  prediction_status: PredictionStatus;
  predicted_class: number | null;
  predicted_label: string | null;
  raw_score: number | null;
  calibrated_probability: number | null;
  calibration_method?: string | null;
  uncertainty_score: number | null;
  ensemble_std?: number | null;
  ensemble_disagreement_rate?: number | null;
  ood_score: number | null;
  isolation_forest_score?: number | null;
  ood_details?: {
    mahalanobis_distance?: number | null;
    mahalanobis_threshold?: number | null;
    isolation_forest_score?: number | null;
    isolation_forest_threshold?: number | null;
    is_ood_mahalanobis?: boolean;
    is_ood_isolation_forest?: boolean;
    is_ood_severe_mahalanobis?: boolean;
    is_ood_combined?: boolean;
  };
  missing_fraction: number | null;
  missing_count?: number | null;
  expected_feature_count?: number | null;
  missing_features?: string[];
  thresholds?: Record<string, number>;
  input_quality_status: string | null;
  conformal_prediction_set: number[] | null;
  abstention_reasons: string[];
  warnings: string[];
  policy_version?: string | null;
  disclaimer?: string;
  reliability_explanation: ReliabilityExplanation;
}

export interface EvidenceSearchResponse {
  request_id: string;
  query: string;
  retrieval_method_used: string;
  index_version: string | null;
  semantic_backend: string | null;
  latency_ms: number;
  passages: EvidencePassage[];
  retrieval_score_note: string;
  research_use_only: boolean;
}

export interface CitationRecord {
  citation_id: string;
  document_id: string;
  chunk_id: string;
  source_title: string;
  source_url: string;
  publication_date: string | null;
  relevant_section: string | null;
  supporting_excerpt: string;
}

export interface RagQueryResponse {
  request_id: string;
  status: string;
  answer: string;
  citations: CitationRecord[];
  evidence_sufficiency: string;
  retrieval_method: string;
  index_version: string | null;
  generation_model: string | null;
  emergency_safety_notice: string | null;
  claim_verification_summary: {
    citation_validity_rate?: number;
    supported_claims?: number;
    insufficiently_supported_claims?: number;
    unsupported_claim_rate?: number;
    hallucinated_citations_removed?: string[];
  };
  limitations: string[];
  research_use_only: boolean;
}

export interface EvidenceSourcesResponse {
  manifest_status: string;
  source_count: number;
  index_metadata: Record<string, unknown>;
  sources: Array<{
    source_id: string;
    title: string;
    authors?: string[];
    publication_date?: string;
    publisher_or_journal?: string;
    doi?: string | null;
    pmid?: string | null;
    pmcid?: string | null;
    source_url: string;
    license_or_reuse_conditions?: string;
    text_coverage?: string;
    topic_tags?: string[];
  }>;
}

export interface ConfusionMatrixData {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface SplitMetricBlock {
  n_samples: number;
  positive_support?: number;
  negative_support?: number;
  accuracy: number;
  balanced_accuracy?: number;
  precision: number;
  recall_sensitivity: number;
  specificity: number;
  f1: number;
  roc_auc: number | null;
  pr_auc: number | null;
  mcc?: number;
  confusion_matrix?: ConfusionMatrixData;
}

export interface CalibrationBin {
  bin_low: number;
  bin_high: number;
  count: number;
  mean_pred_prob: number;
  empirical_positive_rate: number;
}

export interface ModelPerformanceResponse {
  task_id: string;
  model_name: string | null;
  model_version: string | null;
  mode: string | null;
  split_counts: Record<string, number> | null;
  selected_threshold: number | null;
  threshold_selection?: {
    selected_threshold?: number;
    default_threshold?: number;
    selection_rationale?: string;
  };
  cv_roc_auc_mean: number | null;
  validation_metrics: SplitMetricBlock | null;
  test_metrics_at_selected_threshold: SplitMetricBlock | null;
  test_metrics_at_default_threshold: SplitMetricBlock | null;
  test_bootstrap_ci: Record<string, { lower: number; upper: number }> | null;
  external_validation: Record<string, unknown> | null;
  model_comparisons: Array<{
    experiment_id: string;
    model_name: string;
    selection_status: string;
    cv_roc_auc_mean: number | null;
    validation_metrics: SplitMetricBlock | null;
    test_metrics: SplitMetricBlock | null;
    train_duration_sec: number | null;
  }>;
  reliability_summary: {
    calibration?: {
      selected_method?: string;
      validation_comparison?: Record<string, { brier_score: number; log_loss: number; ece_positive_class?: number; reliability_bins?: CalibrationBin[] }>;
      test_before_uncalibrated?: { brier_score: number; log_loss: number; ece_positive_class?: number; reliability_bins?: CalibrationBin[] };
      test_after_selected?: { brier_score: number; log_loss: number; ece_positive_class?: number; reliability_bins?: CalibrationBin[] };
    };
    ood_detection?: Record<string, unknown>;
    conformal_prediction?: Record<string, unknown>;
    policy_ablation_test?: Record<string, Record<string, number | null>>;
    robustness_test?: Record<string, unknown>;
  } | null;
  research_use_only: boolean;
}

export interface GlobalExplanationResponse {
  task_id: string;
  model_name: string | null;
  model_version: string | null;
  global_explanation: {
    n_eval_samples: number;
    explainer_method: string;
    output_scale: string;
    agreement_metrics: {
      shap_vs_permutation_spearman: number | null;
      shap_vs_permutation_top5_jaccard: number | null;
      shap_vs_native_spearman: number | null;
    };
    top_grouped_original_features: Array<{
      feature: string;
      mean_abs_shap: number;
      permutation_importance_sum: number;
    }>;
    top_transformed_features: Array<{
      transformed_feature: string;
      original_feature: string;
      mean_abs_shap: number;
      permutation_importance: number;
      native_importance: number;
    }>;
    limitations: string[];
  };
  quality_and_faithfulness: {
    additivity_max_abs_error?: number;
    grouped_conservation_max_diff?: number;
    perturbation_stability_mean_spearman?: number | null;
    faithfulness_top3_pos_mask_mean_prob_drop?: number;
    faithfulness_bottom3_control_abs_prob_shift?: number;
    runtime_ms_per_sample?: number;
  } | null;
  research_use_only: boolean;
}

export interface RagEvaluationReport {
  eval_id?: string;
  timestamp_utc?: string;
  mode?: string;
  index_metadata?: Record<string, unknown>;
  retrieval_comparison?: Record<string, Record<string, number | null>>;
  rag_answer_evaluation?: {
    n_eval_questions: number;
    n_dev_questions_kept_separate: number;
    citation_validity_rate: number;
    citation_support_rate: number;
    unsupported_claim_rate: number;
    appropriate_abstention_accuracy: number;
    emergency_safety_notice_accuracy: number | null;
    answer_completeness_keyword_rate: number;
  };
  status?: string;
  message?: string;
}

export interface SessionAssessmentRecord {
  id: string;
  timestampIso: string;
  taskId: string;
  taskName?: string;
  modelName?: string | null;
  featureLabels?: Record<string, string>;
  featureUnits?: Record<string, string>;
  submittedFeatures: Record<string, unknown>;
  prediction: PredictionResponse;
  reliability: ReliabilityEvaluateResponse | null;
}

export interface AmiPanicDatasetCatalogItem {
  dataset_id: string;
  name: string;
  source_platform: string;
  official_url: string;
  doi: string | null;
  license_name: string;
  access_type: string;
  automated_download_allowed: boolean;
  target_subdir: string;
  clinical_setting: string;
  sampling_unit: string;
  expected_cohort_summary: string;
  ami_label_support: string;
  panic_label_support: string;
  manual_access_steps: string[];
}

export interface AmiPanicCompatibility {
  cross_dataset_pooling_allowed: boolean;
  cross_dataset_incompatibility_reasons: string[];
  modeling_eligible: boolean;
  eligible_dataset_id: string | null;
  min_patients_per_class_threshold: number;
  eligibility_verdict: string;
}

export interface AmiPanicOverviewResponse {
  pipeline_status: string;
  generated_utc: string | null;
  research_use_only: boolean;
  clinical_safety_notice: string | null;
  catalog: AmiPanicDatasetCatalogItem[];
  audited_datasets: Record<string, Record<string, unknown>>;
  compatibility: AmiPanicCompatibility;
  model_evaluation: {
    dataset_id: string;
    selected_model: string;
    split_counts: Record<string, number>;
    model_comparisons: Array<{
      model_name: string;
      selected_threshold: number;
      validation_roc_auc: number | null;
      test_metrics: Record<string, unknown>;
    }>;
  } | null;
}

export interface AmiPanicFeatureInventoryResponse {
  research_use_only: boolean;
  feature_count: number;
  features: Array<{
    feature_name: string;
    display_name: string;
    unit: string;
    mimic_iv_ed: string;
    impending_panic_zenodo: string;
    mendeley_erbil: string;
    comparability_note: string;
  }>;
}
