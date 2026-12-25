import { useEffect, useState } from 'react';
import { api } from '../api';
import type { MonitorTelemetry } from '../types';

const INITIAL_TELEMETRY: MonitorTelemetry = {
  monitoring: false,
  status_code: 'GREY',
  status_label: 'MONITORING STOPPED',
  alerts: [],
  detections: [],
  detection_counts: {},
  fps: 0,
  conf: 0.35,
  muted: false,
  pose: { valid: false, pitch: null, yaw: null, roll: null },
  head_down_duration: 0,
  head_down_seconds: 1.5,
  head_down_pitch: -15,
  closed_eye_duration: 0,
  drowsy_seconds: 1.5,
  error: null,
  timestamp: 0,
};

export function useMonitorStream() {
  const [telemetry, setTelemetry] = useState<MonitorTelemetry>(INITIAL_TELEMETRY);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let closed = false;

    const connect = () => {
      if (closed) return;
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${proto}//${window.location.host}/ws/monitor`;
      ws = new WebSocket(wsUrl);

      ws.onopen = () => setConnected(true);
      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data) as MonitorTelemetry;
          setTelemetry(data);
        } catch {
          // ignore malformed frames
        }
      };
      ws.onerror = () => {
        ws?.close();
      };
      ws.onclose = () => {
        setConnected(false);
        if (!closed) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };
    };

    // Initial REST fetch so UI populates immediately even before WS opens
    api.getMonitorStatus().then(setTelemetry).catch(() => {});
    connect();

    return () => {
      closed = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  return { telemetry, connected };
}
