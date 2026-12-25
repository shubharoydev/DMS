export type SafetyCode = 'GREEN' | 'YELLOW' | 'RED' | 'GREY';

export interface HeadPose {
  valid: boolean;
  pitch: number | null;
  yaw: number | null;
  roll: number | null;
}

export interface LiveDetection {
  class_name: string;
  confidence: number;
}

export interface MonitorTelemetry {
  monitoring: boolean;
  status_code: SafetyCode;
  status_label: string;
  alerts: string[];
  detections: LiveDetection[];
  detection_counts: Record<string, number>;
  fps: number;
  conf: number;
  muted: boolean;
  pose: HeadPose;
  head_down_duration: number;
  head_down_seconds: number;
  head_down_pitch: number;
  closed_eye_duration: number;
  drowsy_seconds: number;
  error: string | null;
  timestamp: number;
}

export interface ImageDetection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number];
}

export interface ImageAnalysisResponse {
  width: number;
  height: number;
  conf_threshold: number;
  inference_ms: number;
  total_detections: number;
  class_counts: Record<string, number>;
  detections: ImageDetection[];
  annotated_image_base64: string;
}

export interface ModelAnalyticsResponse {
  metrics: {
    precision: number | null;
    recall: number | null;
    mAP50: number | null;
    mAP50_95: number | null;
  };
  model_info: {
    file_name: string;
    file_size_mb: number | null;
    architecture: string;
    run_name: string;
    input_size: number;
    epochs: number;
    patience: number;
    batch_size: number;
    optimizer: string;
    lr0: number;
    classes: string[];
    separate_yawn_model: boolean;
  };
  training_curves_available: boolean;
  training_curves: Record<string, string>[] | null;
  confusion_matrix_available: boolean;
  confusion_matrix_url: string | null;
}

export interface DatasetAnalyticsResponse {
  integrity: {
    total_images: number;
    total_boxes: number;
    image_errors: number;
    label_errors: number;
    clean_images_retained: number;
    top_resolutions: { resolution: string; count: number }[];
  };
  class_distribution: {
    class_name: string;
    count: number;
    percentage: number;
    avg_area_pct: number;
  }[];
  split_distribution: {
    split: string;
    images: number;
    image_pct: number;
    boxes: number;
  }[];
  duplicates: {
    total_groups: number;
    annotation_conflicts: number;
    same_annotation: number;
  };
  quarantine: {
    total_quarantined: number;
    by_split: { split: string; count: number }[];
    reasons: Record<string, number>;
  };
}

export type PageId =
  | 'overview'
  | 'live'
  | 'image'
  | 'analytics'
  | 'dataset'
  | 'about';
