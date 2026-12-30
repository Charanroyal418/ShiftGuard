import { QueryClient } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ShiftGuardRouterApp } from "../App";

function jsonResponse(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const FIXTURE_TASKS = [
  {
    task_id: "heart_disease_cleveland",
    task_name: "Chronic CAD (Cleveland)",
    clinical_objective: "Classify angiographic narrowing.",
    dataset_source: "UCI Cleveland",
    input_modality: "tabular_clinical",
    classification_type: "binary",
    status: "supported",
    external_validation_available: true,
    model_loaded: true,
    selected_model: "random_forest",
    limitations: ["Research only."],
    blocker_details: null,
  },
  {
    task_id: "acute_mi_vs_panic_attack",
    task_name: "AMI vs Panic Attack",
    clinical_objective: "Blocked acute differential.",
    dataset_source: "None",
    input_modality: "multimodal_ed_acute",
    classification_type: "blocked",
    status: "blocked_clinical_data_required",
    external_validation_available: false,
    model_loaded: false,
    selected_model: null,
    limitations: ["No paired adjudicated AMI and panic attack labels."],
    blocker_details: "BLOCKED — CLINICAL DATA REQUIRED.",
  },
];

const FIXTURE_SCHEMA = {
  task_id: "heart_disease_cleveland",
  model_name: "random_forest",
  model_version: "p8-test-v1",
  max_missing_fraction_allowed: 0.35,
  field_count: 3,
  fields: [
    {
      name: "age",
      label: "Patient Age",
      group: "demographics",
      data_type: "float",
      unit: "years",
      description: "Age in years",
      required_for_low_missingness: true,
      allow_null: true,
      min_value: 18,
      max_value: 110,
      options: null,
    },
    {
      name: "trestbps",
      label: "Resting Blood Pressure",
      group: "clinical_measurements",
      data_type: "float",
      unit: "mmHg",
      description: "Manually entered resting systolic blood pressure (not a live sensor reading)",
      required_for_low_missingness: true,
      allow_null: true,
      min_value: 50,
      max_value: 260,
      options: null,
    },
    {
      name: "sex",
      label: "Biological Sex",
      group: "demographics",
      data_type: "categorical",
      unit: "1=male;0=female",
      description: "Biological sex",
      required_for_low_missingness: true,
      allow_null: true,
      min_value: null,
      max_value: null,
      options: [
        { value: 1, label: "1 — Male" },
        { value: 0, label: "0 — Female" },
      ],
    },
  ],
  synthetic_example_case: {
    label: "Synthetic Fixture",
    features: { age: 58, trestbps: 140, sex: 1 },
  },
};

function installStandardMockFetch(overrides?: Record<string, (init?: RequestInit) => Promise<Response>>) {
  const fetchSpy = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const path = url.replace(/^https?:\/\/[^/]+/, "");

    if (overrides && overrides[path]) {
      return overrides[path](init);
    }
    if (path === "/api/v1/health") {
      return jsonResponse({
        status: "ok",
        app_name: "ShiftGuard",
        version: "0.2.0",
        environment: "test",
        timestamp_utc: "2026-12-21T00:00:00Z",
        components: { loaded_models: 1, xai_ready_tasks: 1, retrieval_index_ready: true },
      });
    }
    if (path === "/api/v1/system/status") {
      return jsonResponse({
        app_name: "ShiftGuard",
        version: "0.2.0",
        research_notice: "Academic research prototype only.",
        database_url_scheme: "sqlite",
        loaded_models_count: 1,
        retrieval_index_status: { ready: true, document_count: 19, chunk_count: 152, semantic_backend: "sentence_transformers" },
        generation_service_status: { external_llm_enabled: false, provider: "local_retrieval_only_extractive" },
        modules: [{ name: "foundation_api", phase: 1, status: "ready", note: "OK" }],
      });
    }
    if (path === "/api/v1/tasks") return jsonResponse(FIXTURE_TASKS);
    if (path === "/api/v1/models") {
      return jsonResponse([
        {
          task_id: "heart_disease_cleveland",
          model_name: "random_forest",
          model_version: "p8-test-v1",
          selection_status: "selected",
          score_kind: "probability",
          raw_input_feature_count: 2,
          transformed_feature_count: 4,
          reliability_ready: true,
          explainability_ready: true,
        },
      ]);
    }
    if (path.endsWith("/schema")) return jsonResponse(FIXTURE_SCHEMA);
    if (path.endsWith("/performance")) {
      return jsonResponse({
        task_id: "heart_disease_cleveland",
        model_name: "random_forest",
        model_version: "p8-test-v1",
        split_counts: { train: 212, val: 45, test: 46, total: 303 },
        selected_threshold: 0.536,
        cv_roc_auc_mean: 0.899,
        validation_metrics: { n_samples: 45, accuracy: 0.91, precision: 0.94, recall_sensitivity: 0.86, specificity: 0.96, f1: 0.9, roc_auc: 0.962, pr_auc: 0.968 },
        test_metrics_at_selected_threshold: {
          n_samples: 46,
          accuracy: 0.87,
          precision: 0.89,
          recall_sensitivity: 0.81,
          specificity: 0.92,
          f1: 0.85,
          roc_auc: 0.907,
          pr_auc: 0.908,
          confusion_matrix: { tn: 23, fp: 2, fn: 4, tp: 17 },
        },
        model_comparisons: [],
        reliability_summary: null,
        research_use_only: true,
      });
    }
    if (path.endsWith("/global-explanation")) {
      return jsonResponse({
        task_id: "heart_disease_cleveland",
        global_explanation: {
          n_eval_samples: 45,
          explainer_method: "shap_tree_explainer",
          output_scale: "probability",
          agreement_metrics: { shap_vs_permutation_spearman: 0.504, shap_vs_permutation_top5_jaccard: 0.43, shap_vs_native_spearman: 0.97 },
          top_grouped_original_features: [{ feature: "age", mean_abs_shap: 0.12, permutation_importance_sum: 0.04 }],
          top_transformed_features: [],
          limitations: [],
        },
        quality_and_faithfulness: { additivity_max_abs_error: 0.0, faithfulness_top3_pos_mask_mean_prob_drop: 0.112 },
      });
    }
    if (path === "/api/v1/evidence/sources") {
      return jsonResponse({ manifest_status: "ok", source_count: 1, index_metadata: {}, sources: [] });
    }
    if (path === "/api/v1/evaluation/rag") {
      return jsonResponse({
        eval_id: "RAG-TEST",
        rag_answer_evaluation: {
          n_eval_questions: 8,
          n_dev_questions_kept_separate: 2,
          citation_validity_rate: 1.0,
          citation_support_rate: 1.0,
          unsupported_claim_rate: 0.0,
          appropriate_abstention_accuracy: 1.0,
          emergency_safety_notice_accuracy: 1.0,
          answer_completeness_keyword_rate: 0.8,
        },
      });
    }
    if (path === "/api/v1/evidence/search") {
      return jsonResponse({
        request_id: "ev-1",
        query: "chest pain",
        retrieval_method_used: "hybrid",
        latency_ms: 5.2,
        passages: [
          {
            document_id: "PMC123",
            chunk_id: "PMC123__c001",
            source_title: "Acute Differential Study",
            source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/",
            publication_date: "2025-01-01",
            relevant_section: "Abstract",
            retrieved_passage: "Panic attack symptoms overlap with cardiac ischemia <script>alert(1)</script>.",
            retrieval_score: 0.82,
            retrieval_method: "hybrid",
            source_limitations: "Research use only.",
          },
        ],
        retrieval_score_note: "Similarity metric only.",
        research_use_only: true,
      });
    }
    if (path === "/api/v1/ami-panic/overview") {
      return jsonResponse({
        pipeline_status: "pending_local_run",
        generated_utc: null,
        research_use_only: true,
        clinical_safety_notice: "Academic research prototype only.",
        catalog: [
          {
            dataset_id: "mimic_iv_ed_demo",
            name: "MIMIC-IV-ED Demo v2.2",
            source_platform: "PhysioNet",
            official_url: "https://physionet.org/content/mimic-iv-ed-demo/2.2/",
            doi: "10.13026/jzz5-vs76",
            license_name: "ODbL-1.0",
            access_type: "public_open",
            automated_download_allowed: true,
            target_subdir: "mimic_iv_ed_demo",
            clinical_setting: "Emergency Department",
            sampling_unit: "ED stay",
            expected_cohort_summary: "100 patients (~222 ED stays).",
            ami_label_support: "ICD-9 410* / ICD-10 I21*",
            panic_label_support: "ICD-10 F41.0 / ICD-9 300.01",
            manual_access_steps: [],
          },
        ],
        audited_datasets: {},
        compatibility: {
          cross_dataset_pooling_allowed: false,
          cross_dataset_incompatibility_reasons: ["Outpatient longitudinal wearables vs. acute ED triage."],
          modeling_eligible: false,
          eligible_dataset_id: null,
          min_patients_per_class_threshold: 20,
          eligibility_verdict: "Research and compatibility audit mode.",
        },
        model_evaluation: null,
      });
    }
    if (path === "/api/v1/ami-panic/features") {
      return jsonResponse({
        research_use_only: true,
        feature_count: 1,
        features: [
          {
            feature_name: "heartrate",
            display_name: "Heart Rate (Triage & Serial)",
            unit: "bpm",
            mimic_iv_ed: "Available",
            impending_panic_zenodo: "Wearable HR",
            mendeley_erbil: "HR snapshot",
            comparability_note: "Both AMI and panic raise heart rate.",
          },
        ],
      });
    }
    return jsonResponse({}, 404);
  });
  vi.stubGlobal("fetch", fetchSpy);
  return fetchSpy;
}

function renderAt(route: string) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <MemoryRouter initialEntries={[route]}>
      <ShiftGuardRouterApp queryClient={qc} />
    </MemoryRouter>,
  );
}

describe("ShiftGuard Phase 8 Frontend", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders Overview with single footer disclaimer, friendly assessment list, and backend status", async () => {
    installStandardMockFetch();
    renderAt("/");
    expect(
      screen.getByText(/Academic research prototype\. Not intended for medical diagnosis\./i),
    ).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.getAllByText("Heart Disease Risk (Cleveland)").length).toBeGreaterThanOrEqual(1),
    );
    expect(screen.getByText("Service Ready")).toBeInTheDocument();
    expect(screen.getByText("87%")).toBeInTheDocument();
  });

  it("validates bounds, enforces review step, submits synthetic assessment, renders ABSTAINED/OOD safely, and supports PDF export", async () => {
    const fetchSpy = installStandardMockFetch({
      "/api/v1/predict": async (init) => {
        const body = JSON.parse(String(init?.body ?? "{}"));
        if (body.features.age === null) {
          return jsonResponse({
            request_id: "pred-abs-1",
            task_id: "heart_disease_cleveland",
            prediction_timestamp_utc: "2026-12-28 00:00:00 UTC",
            model_name: "random_forest",
            model_version: "p8-test-v1",
            prediction_status: "ABSTAINED",
            predicted_class: null,
            predicted_label: null,
            model_score: null,
            calibrated_probability: null,
            calibration: { method: "isotonic", status: "calibrated" },
            uncertainty: { entropy_norm: 0.99, entropy_threshold_norm: 0.72 },
            ood_assessment: { mahalanobis_distance: 42.0, mahalanobis_threshold: 7.36, isolation_forest_score: 0.65, isolation_forest_threshold: 0.58, is_ood_combined: true, is_ood_flagged: true },
            input_quality: { status: "INVALID", missing_fraction: 1.0, missing_count: 3, expected_feature_count: 3, missing_features: ["age", "trestbps", "sex"], max_missing_fraction_allowed: 0.35 },
            abstention_reasons: ["OUT_OF_DISTRIBUTION", "MISSING_REQUIRED_FEATURES"],
            explanation: { status: "unavailable", reason: "Withheld", prediction_status: "ABSTAINED", feature_contributions: [], limitations: [], explanation_method: "none_withheld", explained_output: "none", output_scale: null, research_use_only: true },
            evidence: [],
            limitations: ["Not clinically validated."],
            research_use_only: true,
          });
        }
        return jsonResponse({
          request_id: "pred-acc-1",
          task_id: "heart_disease_cleveland",
          prediction_timestamp_utc: "2026-12-28 00:00:00 UTC",
          model_name: "random_forest",
          model_version: "p8-test-v1",
          prediction_status: "ACCEPTED",
          predicted_class: 1,
          predicted_label: "CAD Present",
          model_score: 0.81,
          calibrated_probability: 0.79,
          calibration: { method: "isotonic", status: "calibrated" },
          uncertainty: { entropy_norm: 0.41, entropy_threshold_norm: 0.72, conformal_set: [1] },
          ood_assessment: { mahalanobis_distance: 2.1, mahalanobis_threshold: 7.36, isolation_forest_score: 0.42, isolation_forest_threshold: 0.58, is_ood_combined: false, is_ood_flagged: false },
          input_quality: { status: "PASS", missing_fraction: 0.0, missing_count: 0, expected_feature_count: 3, missing_features: [], max_missing_fraction_allowed: 0.35 },
          abstention_reasons: [],
          explanation: {
            task_id: "heart_disease_cleveland",
            model_version: "p8-test-v1",
            prediction_status: "ACCEPTED",
            predicted_class: 1,
            predicted_label: "CAD Present",
            explanation_method: "shap_tree_explainer",
            explained_output: "positive_class_1",
            output_scale: "probability",
            feature_contributions: [{ feature: "age", contribution: 0.14, raw_value: 58, unit: "years" }],
            limitations: [],
            plain_language_summary: "Statistical contribution toward class 1.",
            research_use_only: true,
          },
          evidence: [],
          limitations: ["Not clinically validated."],
          research_use_only: true,
        });
      },
      "/api/v1/reliability/evaluate": async () =>
        jsonResponse({
          request_id: "rel-1",
          task_id: "heart_disease_cleveland",
          model_version: "p8-test-v1",
          prediction_status: "ABSTAINED",
          predicted_class: null,
          predicted_label: null,
          raw_score: null,
          calibrated_probability: null,
          uncertainty_score: 0.99,
          ood_score: 42.0,
          missing_fraction: 1.0,
          input_quality_status: "INVALID",
          conformal_prediction_set: null,
          abstention_reasons: ["OUT_OF_DISTRIBUTION"],
          warnings: [],
          reliability_explanation: { prediction_status: "ABSTAINED", reason_codes: ["OUT_OF_DISTRIBUTION"], details: [], next_steps: [] },
        }),
      "/api/v1/reports/assessment/pdf": async () =>
        new Response(new Uint8Array([37, 80, 68, 70]), {
          status: 200,
          headers: { "Content-Type": "application/pdf" },
        }),
    });

    renderAt("/assess");
    await waitFor(() => expect(screen.getByLabelText(/Patient Age/i)).toBeInTheDocument());
    expect(screen.getByLabelText(/Resting Blood Pressure/i)).toBeInTheDocument();
    // Unsupported blocked task must NOT be exposed in the Clinical Assessment task selector
    const taskSelect = screen.getByLabelText(/Assessment:/i) as HTMLSelectElement;
    expect(Array.from(taskSelect.options).some((o) => o.value === "acute_mi_vs_panic_attack")).toBe(false);

    // Client-side validation catches out-of-range age before review/API call
    const ageInput = screen.getByLabelText(/Patient Age/i);
    fireEvent.change(ageInput, { target: { value: "5" } });
    fireEvent.blur(ageInput);
    fireEvent.click(screen.getByRole("button", { name: /Review Information/i }));
    await waitFor(() => expect(screen.getByText(/Please enter 18 or higher/i)).toBeInTheDocument());

    // Blank submission converts to null, shows Step 3 Review, and triggers ABSTAINED with "Not issued"
    fireEvent.change(ageInput, { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: /Review Information/i }));
    await waitFor(() => expect(screen.getByText(/Step 3 — Review Information/i)).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Get Assessment Result/i }));
    await waitFor(() =>
      expect(screen.getByText(/No result could be provided/i)).toBeInTheDocument(),
    );
    expect(screen.getByText("Not issued")).toBeInTheDocument();

    // Verify submitted payload converted blank fields to null (no arbitrary 0 substitution)
    const predictCall = fetchSpy.mock.calls.find((c) => String(c[0]).includes("/api/v1/predict"));
    expect(JSON.parse(String(predictCall?.[1]?.body)).features).toEqual({ age: null, trestbps: null, sex: null });

    // Edit Information -> Load Sample Patient -> Review Information -> Get Assessment Result (ACCEPTED + PDF)
    fireEvent.click(screen.getByRole("button", { name: /Edit Information/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Load Sample Patient/i })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Load Sample Patient/i }));
    fireEvent.click(screen.getByRole("button", { name: /Review Information/i }));
    await waitFor(() => expect(screen.getByText(/Step 3 — Review Information/i)).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Get Assessment Result/i }));
    await waitFor(() => expect(screen.getByText("CAD Present")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /Download Report \(PDF\)/i })).toBeInTheDocument();
  });

  it("renders Differential Research as an active literature research module with mandatory chest-pain warning", async () => {
    installStandardMockFetch({
      "/api/v1/rag/query": async () =>
        jsonResponse({
          request_id: "rag-diff-1",
          status: "ok",
          answer: "Troponin testing and 12-lead ECG evaluate acute myocardial infarction [C1].",
          citations: [
            {
              citation_id: "C1",
              document_id: "PMC123",
              chunk_id: "PMC123__c001",
              source_title: "Acute Differential Study",
              source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/",
              publication_date: "2025-01-01",
              relevant_section: "Abstract",
              supporting_excerpt: "Serial troponins differentiate acute MI from panic episodes.",
            },
          ],
          evidence_sufficiency: "sufficient_with_caution",
          retrieval_method: "hybrid (retrieval_only_extractive)",
          index_version: "shiftguard-index-v1.0",
          generation_model: null,
          emergency_safety_notice: null,
          claim_verification_summary: {},
          limitations: [],
          research_use_only: true,
        }),
    });
    renderAt("/differential");
    expect(
      screen.getByText(/Heart attack and panic attack symptoms often overlap/i),
    ).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.getByText("Literature Guide")).toBeInTheDocument(),
    );
    await waitFor(() =>
      expect(screen.getByText("MIMIC-IV-ED Demo v2.2")).toBeInTheDocument(),
    );
    fireEvent.click(screen.getByRole("button", { name: /Search Studies/i }));
    await waitFor(() =>
      expect(screen.getByText(/Key Excerpts from Matched Studies/i)).toBeInTheDocument(),
    );
  });

  it("renders retrieved evidence safely without executing HTML/scripts and handles RAG citations", async () => {
    installStandardMockFetch({
      "/api/v1/rag/query": async () =>
        jsonResponse({
          request_id: "rag-1",
          status: "ok",
          answer: "Calibration improves reliability [C1].",
          citations: [
            {
              citation_id: "C1",
              document_id: "PMC123",
              chunk_id: "PMC123__c001",
              source_title: "Calibration in Clinical AI",
              source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/",
              publication_date: "2024-05-01",
              relevant_section: "Methods",
              supporting_excerpt: "<img src=x onerror=alert(1)> Calibration lowers Brier score.",
            },
          ],
          evidence_sufficiency: "sufficient_with_caution",
          retrieval_method: "hybrid (retrieval_only_extractive)",
          index_version: "shiftguard-index-v1.0",
          generation_model: null,
          emergency_safety_notice: null,
          claim_verification_summary: {},
          limitations: [],
          research_use_only: true,
        }),
    });

    const { container } = renderAt("/evidence");
    fireEvent.click(screen.getByRole("button", { name: /Search Research/i }));
    await waitFor(() => expect(screen.getByText(/Calibration improves reliability/i)).toBeInTheDocument());
    expect(screen.getByText("Calibration in Clinical AI")).toBeInTheDocument();
    // Script/img HTML tags must render harmlessly as literal text, never as <img> elements
    expect(container.querySelector("img")).toBeNull();
  });

  it("displays explicit error state when backend is unavailable or times out", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("Failed to fetch");
      }),
    );
    renderAt("/system");
    await waitFor(() => expect(screen.getByText(/Backend Service Unreachable/i)).toBeInTheDocument());
  });

  it("handles 422 backend validation errors and responsive mobile drawer toggling", async () => {
    installStandardMockFetch({
      "/api/v1/predict": async () =>
        jsonResponse(
          {
            request_id: "err-422",
            error: { code: "validation_error", message: "Request payload failed schema validation." },
          },
          422,
        ),
    });

    renderAt("/assess");
    await waitFor(() => expect(screen.getByLabelText(/Patient Age/i)).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Review Information/i }));
    await waitFor(() => expect(screen.getByText(/Step 3 — Review Information/i)).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Get Assessment Result/i }));
    await waitFor(() =>
      expect(screen.getByText(/Request payload failed schema validation/i)).toBeInTheDocument(),
    );

    const openMenu = screen.getByRole("button", { name: /Open navigation menu/i });
    fireEvent.click(openMenu);
    expect(
      screen.getAllByRole("button", { name: /Close navigation menu/i }).length,
    ).toBeGreaterThanOrEqual(2);
  });

  it("displays explicit direct-quote notice in Medical Research and non-causal notice in Explainability", async () => {
    installStandardMockFetch();
    renderAt("/evidence");
    expect(screen.getByText(/ShiftGuard does not generate new AI medical advice/i)).toBeInTheDocument();

    renderAt("/explainability");
    expect(
      screen.getByText(/they do not prove medical cause and effect/i),
    ).toBeInTheDocument();
  });

  it("displays explicit error message when API requests time out with AbortError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new DOMException("Aborted", "AbortError");
      }),
    );
    renderAt("/system");
    await waitFor(() => expect(screen.getByText(/timed out/i)).toBeInTheDocument());
  });
});
