// Kiểu dữ liệu trả về từ backend (xem backend/app/services.py và api/*.py).

export type Role = "patient" | "doctor" | "admin";

export interface User {
  id: number;
  email: string;
  full_name: string;
  role: Role;
  status: string;
  created_at: string;
  last_login_at: string | null;
  avatar_url: string | null;
  settings?: { notify_cases: boolean; notify_account: boolean; must_change_password: boolean };
  demo_mode?: boolean;
  patient_profile?: {
    date_of_birth: string | null;
    sex: string | null;
    phone: string | null;
    medical_history: string | null;
    is_fake: boolean;
    age: number | null;
  } | null;
  doctor_profile?: {
    license_no: string | null;
    specialty: string | null;
    workplace: string | null;
    reviewed_at: string | null;
    reject_reason: string | null;
  } | null;
}

export interface Report {
  final_diagnosis: string | null;
  final_diagnosis_vi: string | null;
  other_diagnosis: string | null;
  description: string | null;
  recommendation: string | null;
  follow_up_date: string | null;
  status: "draft" | "signed";
  signed_at: string | null;
  updated_at: string | null;
  doctor_name: string | null;
  // chỉ bác sĩ / quản trị
  ai_prediction_initial?: string | null;
  ai_prediction_after?: string | null;
  verified_snapshot?: Record<string, string> | null;
  disagrees_with_ai?: boolean;
}

export interface CaseImage {
  id: number;
  image_type: "dermoscopy" | "clinical";
  width: number;
  height: number;
  original_name: string | null;
  created_at: string;
  uploaded_by_role: "patient" | "doctor";
}

export interface CaseItem {
  id: number;
  code: string;
  status: string;
  lesion_location: string | null;
  duration_text: string | null;
  symptoms: string[];
  patient_note: string | null;
  is_demo: boolean;
  created_at: string;
  assigned_at: string | null;
  finalized_at: string | null;
  updated_at: string;
  patient: { id: number; full_name: string; age: number | null; sex: string | null; medical_history?: string | null };
  doctor: { id: number; full_name: string } | null;
  ai_suggestion?: string | null; // không có với bệnh nhân
  verified_count?: number;
  report: Report | null;
  images?: CaseImage[];
}

export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  counts?: Record<string, number | null>;
}

export interface ConceptResult {
  prediction: string;
  verified: boolean;
  scores: Record<string, number>;
}

export interface ModelResult {
  model: string;
  probabilities: Record<string, number>;
  prediction: string;
  prediction_vi: string;
  concepts: Record<string, ConceptResult> | null;
  image_weight_w_k?: number;
  optimizer_steps?: number;
  elapsed_ms?: number;
  analyze_ms?: number;
}

export type Results = Record<string, ModelResult>;

export interface ExplainTerm {
  name: string;
  value: number;
  verified?: boolean;
  state?: string | null;
}

export interface Explanation {
  target: string;
  rival: string;
  log_odds: number;
  image_weight_w_k: number;
  terms: ExplainTerm[];
}

export interface ReviewEntry {
  id: number;
  group: string;
  ai_state: string;
  from: string | null;
  to: string | null;
  action: "confirm" | "correct" | "unset";
  doctor: string | null;
  created_at: string;
}

export interface AIState {
  ai_result_id: number;
  image_id: number;
  model_version: string;
  created_at: string;
  device: string | null;
  initial_results: Results;
  current_verified: Record<string, string>;
  results: Results;
  explanation: Explanation;
  history: ReviewEntry[];
  ground_truth: { label: string; diagnosis: string; concepts: Record<string, string> } | null;
  case_status: string;
  editable: boolean;
}

export interface SweepResult {
  order: string[];
  target: string;
  source: string;
  steps: { k: number; verified: Record<string, string>; models: Record<string, { prediction: string; probabilities: Record<string, number>; p_target?: number }> }[];
}

export interface Notification {
  id: number;
  type: string;
  title: string;
  body: string | null;
  case_id: number | null;
  is_read: boolean;
  created_at: string;
}

export type Pair = [number, number];
export interface ThesisSummary {
  source: string;
  main: { model: string; accuracy: Pair; f1_macro: Pair; roc_auc: Pair; concept_accuracy: Pair | null; concept_f1: Pair | null }[];
  intervention: { model: string; accuracy_1_3: Pair; help: Pair; harm: Pair; delta: Pair; accuracy_7: Pair }[];
  by_k: { k: number[]; accuracy: Record<string, number[]>; harm: Record<string, (number | null)[]> };
  reading: string;
  limitations: string[];
  gate_w?: number[] | null;
}
