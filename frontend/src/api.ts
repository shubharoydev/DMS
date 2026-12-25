import type {
  DatasetAnalyticsResponse,
  ImageAnalysisResponse,
  ModelAnalyticsResponse,
  MonitorTelemetry,
} from './types';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () =>
    jsonFetch<{ status: string; model_loaded: boolean; classes: string[]; monitoring: boolean }>(
      '/api/health'
    ),

  getMetrics: () => jsonFetch<ModelAnalyticsResponse>('/api/metrics'),

  getDataset: () => jsonFetch<DatasetAnalyticsResponse>('/api/dataset'),

  getMonitorStatus: () => jsonFetch<MonitorTelemetry>('/api/monitor/status'),

  startMonitor: (cameraIndex = 0) =>
    jsonFetch<{ started: boolean; already_running: boolean }>('/api/monitor/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ camera_index: cameraIndex }),
    }),

  stopMonitor: () =>
    jsonFetch<{ stopped: boolean }>('/api/monitor/stop', { method: 'POST' }),

  setMute: (muted: boolean) =>
    jsonFetch<{ muted: boolean }>('/api/monitor/mute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ muted }),
    }),

  updateConfig: (cfg: {
    conf?: number;
    head_down_pitch?: number;
    head_down_seconds?: number;
    drowsy_seconds?: number;
  }) =>
    jsonFetch('/api/monitor/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    }),

  analyzeImage: async (file: File, conf: number): Promise<ImageAnalysisResponse> => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('conf', String(conf));
    const res = await fetch('/api/analyze/image', { method: 'POST', body: fd });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(text || `Inference failed (HTTP ${res.status})`);
    }
    return res.json() as Promise<ImageAnalysisResponse>;
  },
};
