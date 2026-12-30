// Types mirror the real FastAPI responses (backend/routes/*.py, backend/schemas/models.py).
export type SplitName = "validation" | "test";
export type ModelId = "baseline" | "oversampling" | "smotenc" | "class_weighting" | "threshold" | "chosen";
export const MODEL_IDS: ModelId[] = ["chosen", "baseline", "oversampling", "smotenc", "class_weighting", "threshold"];
export type Nullable<T> = T | null;

export interface Overall {
  n?: number; positives: number; negatives: number; tn: number; fp: number; fn: number; tp: number;
  accuracy: Nullable<number>; balanced_accuracy: Nullable<number>; precision: Nullable<number>; recall: Nullable<number>;
  f1: Nullable<number>; f2: Nullable<number>; specificity: Nullable<number>; fpr: Nullable<number>; fnr: Nullable<number>;
  selection_rate: Nullable<number>; roc_auc: Nullable<number>; pr_auc: Nullable<number>;
}
export interface GroupMetrics extends Omit<Overall, "f2"> {
  n: number; reliable_tpr: boolean; reliable_fpr: boolean; reliable_rate: boolean;
  recall_ci: Nullable<[number, number]>; fpr_ci: Nullable<[number, number]>; precision_ci: Nullable<[number, number]>; note: string;
}
export interface Gaps {
  groups_used_tpr: string[]; groups_excluded_tpr: string[]; recall_gap: Nullable<number>; equal_opportunity_diff: Nullable<number>;
  fnr_gap: Nullable<number>; fpr_gap: Nullable<number>; equalized_odds_diff: Nullable<number>; demographic_parity_diff: Nullable<number>;
  disparate_impact: Nullable<number>; min_group_recall: Nullable<number>; meets_recall_gap_target: boolean;
}
export interface FairnessBlock { groups: Record<string, GroupMetrics>; gaps: Gaps }
export type FairnessAttr = "gender" | "age_group_alt" | "age_group";
export interface Evaluation { overall: Overall; fairness: Record<FairnessAttr, FairnessBlock>; threshold?: number }
export interface Headline {
  gender_recall_gap: Nullable<number>; age_recall_gap: Nullable<number>; age4_recall_gap: Nullable<number>;
  eq_odds_gender: Nullable<number>; eq_odds_age: Nullable<number>; dp_diff_gender: Nullable<number>; dp_diff_age: Nullable<number>;
  disp_impact_gender: Nullable<number>; disp_impact_age: Nullable<number>; min_group_recall_gender: Nullable<number>;
  min_group_recall_age: Nullable<number>; meets_target_gender: boolean; meets_target_age: boolean;
}
export interface Policy {
  kind?: string; attribute?: Nullable<string>; default?: number; threshold?: number; thresholds?: Record<string, number>; status?: string;
  fallback_rule?: string; meta?: Record<string, unknown>;
}
export interface Health { status: string; models_loaded: string[]; default_model: string; frozen_decisions_verified: boolean; research_prototype: boolean; disclaimers: string[] }
export interface ModelInfo { id: ModelId; display_name: string; description: string; is_default: boolean; model_file: string; policy: Policy }
export interface ModelsList { default: string; alias: Record<string, string>; models: ModelInfo[]; disclaimers: string[] }
export interface ComparisonRow {
  model_id: ModelId; display_name: string; dataset_split: SplitName; tp: number; fn: number; fp: number; tn: number;
  recall: Nullable<number>; precision: Nullable<number>; fpr: Nullable<number>; f2: Nullable<number>; accuracy: Nullable<number>; balanced_accuracy: Nullable<number>;
  gender_recall_gap: Nullable<number>; age_recall_gap: Nullable<number>; meets_gender_requirement: boolean; meets_age_requirement: boolean;
}
export interface Transparency {
  model: string; age_recall_gap_validation_pp: number; age_recall_gap_test_pp: number; improvement_held_on_test: boolean; statement: string; selection: string;
}
export interface Verdict { winner: string; full_success: boolean; unmet_requirements: string[]; statement: string }
export interface Comparison {
  dataset_split: SplitName; rows: ComparisonRow[]; verdict: Verdict; transparency: Transparency; limitations: string[] | null; metric_docs: string;
  validation_vs_test: Record<string, number | string | boolean>[] | null; disclaimers: string[];
}
export interface ModelMetrics { model_id: ModelId; display_name: string; dataset_split: SplitName; model_file: string; policy: Policy; n: number; positives: number; overall: Overall; headline: Headline }
export interface ModelFairness {
  model_id: ModelId; display_name: string; dataset_split: SplitName; model_file: string; policy: Policy;
  fairness: Record<FairnessAttr, FairnessBlock>; headline: Headline; transparency: Transparency | null; notes: string[];
}
export interface Confusion { model_id: ModelId; dataset_split: SplitName; tp: number; fn: number; fp: number; tn: number; matrix: number[][]; labels: { rows: string[]; cols: string[] } }
export interface Curves {
  model_id: ModelId; dataset_split: SplitName; available: boolean; reason?: string; roc?: { fpr: number; tpr: number }[]; pr?: { recall: number; precision: number }[];
  operating_point?: { fpr: Nullable<number>; recall: Nullable<number>; precision: Nullable<number> }; roc_auc?: Nullable<number>; pr_auc?: Nullable<number>; positive_rate?: number; note?: string;
}
export interface TrainDist { model_id: ModelId; dataset_split: "train"; rows: { setting: string; positives: number; negatives: number; total: number; "positive_share_%"?: number; positive_share_pct?: number; ratio?: number }[]; mechanism: string; class_weights?: Record<string, number>; selected_ratio?: number }
export interface FairnessCI { model_id: ModelId; dataset_split: SplitName; gender_recall_diff_female_minus_male: Nullable<{ diff: number; ci_low: number; ci_high: number; method: string; verified: boolean }> }
export interface PatientInput {
  age: number; gender: "Female" | "Male" | "Other"; hypertension: 0 | 1; heart_disease: 0 | 1; ever_married: "Yes" | "No";
  work_type: "Private" | "Self-employed" | "Govt_job" | "children" | "Never_worked"; Residence_type: "Urban" | "Rural"; avg_glucose_level: number; bmi: number | null;
  smoking_status: "formerly smoked" | "never smoked" | "smokes" | "Unknown";
}
export type PredictModelId = ModelId | "final";
export interface PredictResult { model_id: PredictModelId; display_name: string; is_default: boolean; score: number; threshold_used: number; age_group: Nullable<string>; flagged: boolean; result: string; notes: string[]; disclaimers: string[] }
export interface ExplainComponent { name: string; category: Nullable<string>; processed_value: number; coefficient: number; contribution: number }
export interface ExplainRow {
  feature: string; kind: "numeric" | "binary" | "categorical"; input_value: Nullable<string | number>; contribution: number; direction: "up" | "down" | "neutral";
  components: ExplainComponent[]; active_category?: Nullable<string>; is_reference_category?: boolean;
}
export interface ExplainDecision {
  score: number; threshold_used: number; flagged: boolean; age_group: Nullable<string>; kind: "group_thresholds" | "single_threshold"; separate_from_feature_contributions: boolean;
  group_thresholds?: Record<string, number>; default_threshold?: number; flagged_at_threshold_0_5?: boolean; note?: string;
}
export interface ExplainResult {
  model_id: PredictModelId; display_name: string; intercept: number; logit: number; score: number; contributions: ExplainRow[]; decision: ExplainDecision;
  reconstruction: { sum_of_contributions: number; intercept: number; logit_from_sum: number; logit_from_model: number; abs_error_logit: number; score_from_logistic: number; score_from_model: number; abs_error_score: number };
  method: string; notes: string[]; disclaimers: string[];
}
export interface CompareResult { results: PredictResult[]; n_models: number; n_flagged: number; agreement: string; note: string; disclaimers: string[] }
export interface ExperimentRequest { model_id: ModelId; kind: "global" | "gender" | "age"; threshold?: number; default_threshold?: number; group_thresholds?: Record<string, number> }
export interface ExperimentResult {
  dataset_split: "validation"; score_source_model: string; policy: Policy; n: number; positives: number; overall: Overall; headline: Headline;
  fairness: Record<FairnessAttr, FairnessBlock>; n_flagged: number; note: string; disclaimers: string[];
}
export interface SweepPoint { threshold: number; tp: number; fn: number; fp: number; tn: number; recall: Nullable<number>; precision: Nullable<number>; fpr: Nullable<number>; fnr: Nullable<number>; f2: Nullable<number>; gender_recall_gap: Nullable<number>; age_recall_gap: Nullable<number> }
export interface GroupRow { group: string; n: number; positives: number; negatives: number; rate_pct: number; expected_test_positives: number; status: "OK" | "INSUFFICIENT" }
export interface DatasetSummary {
  source: string; n_rows: number; n_columns: number; positives: number; negatives: number; positive_rate: number; imbalance_ratio: number;
  missing: string[]; duplicates: number; split: Record<string, unknown>; notes: string[];
}
export interface Distributions {
  target: Record<string, number>; gender: Record<string, number>; age_group: Record<string, number>;
  stroke_rate_by_age_group_pct: Record<string, number>; stroke_rate_by_gender_pct: Record<string, number>;
  stroke_rate_by_feature: { feature: string; value: string | number; n: number; positives: number; "rate_%": number }[];
  intersectional: { age_group: string; gender: string; n: number; positives: number; "rate_%": number }[];
}
export interface Schema { source_url: string; columns: { name: string; label_he: string; role: string; note: string; dtype: string; missing: number; unique: number }[] }
export interface Correlation { labels: string[]; matrix: Nullable<number>[][]; method: string }
export interface Groups { age_group_4: GroupRow[]; age_group_3: GroupRow[]; gender: GroupRow[]; rule: string }
export interface Missing {
  missing_by_column: Record<string, number>;
  bmi: { missing: number; missing_pct: number; stroke_rate_when_missing_pct: number; stroke_rate_when_present_pct: number; p_value: number; treatment: string };
  smoking_unknown: { n: number; pct: number; stroke_rate_pct: number; pct_by_age_group: Record<string, number>; note: string };
}
export interface CiCoverageEntry { min_coverage: number; max_coverage: number; n_cases: number; verified_all: boolean }
export interface ResearchSummary {
  verdict: Verdict; ranking: { rank: number; name: string; admissible: boolean; stable: boolean; worst_recall_gap: number; f2: number; fpr: number; unmet_requirements: string[] }[];
  transparency: Transparency; sensitive_attributes: string[]; n_approaches: number;
  requirements: { recall_gap_target_pp: number; min_group_recall: number; min_positives_per_group: number; min_group_size: number; gates: { min_recall: number; max_fpr: number; min_precision: number }; origin: string };
  ci_coverage: Record<string, CiCoverageEntry>; ci_coverage_bar: number; limitations: string[] | null; pipeline: string[];
  crossfit: Record<string, { mean: Record<string, number>; std: Record<string, number> }>;
  split_summary: Record<string, unknown>;
}
export interface ApiErrorBody { error: { code: string; message: string; details: { field: string; problem: string }[] | null } }


// ---- lecturer-update final model: GET /api/final/summary
export interface ChosenEval { split: string; accuracy: number; recall: number; precision: number; f1: number; f2: number; fpr: number; fnr: number; tp: number; fn: number; fp: number; tn: number; gender_gap: number; di_gender: number; dp_diff_gender: number | null; age_gap: number; meets: { accuracy: boolean; recall: boolean; gender_gap: boolean; di_gender: boolean; age_gap: boolean } }
export interface ChosenThresholdRow { threshold: number; accuracy: number; precision: number; recall: number; f1: number; f2: number; fpr: number; fnr: number; tp: number; fn: number; fp: number; tn: number; gender_gap: number; di_gender: number; age_gap: number; meets: ChosenEval["meets"]; meets_selection_rule: boolean; selected: boolean }
export interface ChosenSummary {
  display_name: string; model: string; method: string; threshold: number; model_file: string; model_sha256: string;
  requirements: { id: string; label: string; threshold: number; source: string; set: string }[];
  validation: ChosenEval; test: ChosenEval; test_gender_recall: Record<string, { n: number; pos: number; recall: number }>;
  threshold_table: { dataset_split: string; n: number; positives: number; selection_rule: string; rows: ChosenThresholdRow[] };
  selection: { n_configs: number; n_meeting: number; rule: string; test_used_for_selection: boolean };
  timeline: string[]; limitations: string[]; disclaimers: string[];
}
export interface FinalMeets { accuracy: boolean; recall: boolean; gender_gap: boolean; gender_min: boolean }
export interface FinalAssess { model_id: string; display_name: string; evaluation: "validation" | "test" | "nested_cv"; accuracy: number; recall: number; gender_gap: number; min_gender_recall: number; age_gap: number; meets: FinalMeets; meets_all: boolean }
export interface FinalGridRow { label: string; accuracy: number; balanced_accuracy: number; precision: number; recall: number; f1: number; f2: number; fpr: number; fnr: number; roc_auc: number; pr_auc: number; gender_recall_gap: number; age_recall_gap: number; accuracy_ge_85: boolean }
export interface FinalRatioRow extends Omit<FinalGridRow, "label"> { ratio: number }
export interface FinalCandidate { id: string; weight: string; rule: "global" | "gender" | "age"; accuracy: number; recall: number; precision: number; f2: number; fpr: number; gender_gap: number; min_gender_recall: number; age_gap: number; passes_all_repeats: boolean; winner: boolean }
export interface FinalSummary {
  requirements: Record<string, number>; requirements_text: { id: string; label: string; source: string }[]; assessment: FinalAssess[];
  class_weighting_grid: { dataset_split: string; threshold: number; positives: number; n: number; rows: FinalGridRow[] };
  resampling_grid: { dataset_split: string; threshold: number; positives: number; n: number; methods: Record<"oversampling" | "smotenc", FinalRatioRow[]> };
  nested_cv: { n: number; positives: number; n_splits: number; n_repeats: number; candidates: FinalCandidate[]; winner: string; n_eligible: number };
  final_model: { display_name: string; class_weight: Record<string, number>; thresholds: { Female: number; Male: number }; trained_on: string; mean: Record<string, number>; per_repeat: Record<string, number>[]; passes_requirements_each_repeat: boolean[] };
  selection_protocol: string[]; limitations: string[]; disclaimers: string[];
}
