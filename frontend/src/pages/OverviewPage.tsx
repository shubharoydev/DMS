import {
  Activity,
  AlertTriangle,
  Camera,
  Eye,
  Gauge,
  Play,
  ShieldCheck,
  Square,
} from 'lucide-react';
import { api } from '../api';
import { StatusBadge } from '../components/StatusBadge';
import type { ModelAnalyticsResponse, MonitorTelemetry, PageId } from '../types';

interface Props {
  telemetry: MonitorTelemetry;
  wsConnected: boolean;
  metrics: ModelAnalyticsResponse | null;
  onNavigate: (page: PageId) => void;
}

export function OverviewPage({ telemetry, wsConnected, metrics, onNavigate }: Props) {
  const activeAlerts = telemetry.alerts.filter((a) => !a.toLowerCase().includes('seatbelt'));
  const totalDetections = telemetry.detections.length;

  const toggleMonitor = async () => {
    if (telemetry.monitoring) {
      await api.stopMonitor();
    } else {
      await api.startMonitor(0);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <p className="text-xs font-mono uppercase tracking-[0.2em] text-lime-400">
            Cockpit Telemetry Overview
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-white mt-1">
            Driver Monitoring System
          </h1>
        </div>
        <div className="flex items-center gap-3">
          <StatusBadge code={telemetry.status_code} label={telemetry.status_label} />
          <button
            onClick={toggleMonitor}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
              telemetry.monitoring
                ? 'bg-red-500/15 text-red-400 border border-red-500/40 hover:bg-red-500/25'
                : 'bg-lime-400 text-zinc-950 hover:bg-lime-300'
            }`}
          >
            {telemetry.monitoring ? <Square className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            {telemetry.monitoring ? 'Stop Feed' : 'Start Live Feed'}
          </button>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="panel-card p-5">
          <div className="flex items-center justify-between text-zinc-400 text-xs uppercase tracking-wider">
            <span>System Link</span>
            <Activity className="w-4 h-4 text-lime-400" />
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-2xl font-semibold text-white">
              {wsConnected ? 'ONLINE' : 'OFFLINE'}
            </span>
            <span className="text-xs font-mono text-zinc-400">
              {telemetry.monitoring ? 'Camera Active' : 'Standby'}
            </span>
          </div>
          <p className="mt-2 text-xs text-zinc-500">
            YOLOv8n + MediaPipe FaceLandmarker
          </p>
        </div>

        <div className="panel-card p-5">
          <div className="flex items-center justify-between text-zinc-400 text-xs uppercase tracking-wider">
            <span>Live Throughput</span>
            <Gauge className="w-4 h-4 text-lime-400" />
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold text-white tabular-nums">
              {telemetry.monitoring ? telemetry.fps.toFixed(1) : '0.0'}
            </span>
            <span className="text-xs font-mono text-zinc-400">FPS</span>
          </div>
          <p className="mt-2 text-xs text-zinc-500">
            Conf threshold: <span className="font-mono text-zinc-300">{telemetry.conf.toFixed(2)}</span>
          </p>
        </div>

        <div className="panel-card p-5">
          <div className="flex items-center justify-between text-zinc-400 text-xs uppercase tracking-wider">
            <span>Active Alerts</span>
            <AlertTriangle
              className={`w-4 h-4 ${
                telemetry.status_code === 'RED'
                  ? 'text-red-500'
                  : telemetry.status_code === 'YELLOW'
                    ? 'text-amber-400'
                    : 'text-zinc-500'
              }`}
            />
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold text-white tabular-nums">
              {activeAlerts.length}
            </span>
            <span className="text-xs text-zinc-400">
              {activeAlerts.length === 0 ? 'All Clear' : 'Attention Required'}
            </span>
          </div>
          <p className="mt-2 text-xs text-zinc-500 truncate">
            {activeAlerts[0] || 'No active safety warnings'}
          </p>
        </div>

        <div className="panel-card p-5">
          <div className="flex items-center justify-between text-zinc-400 text-xs uppercase tracking-wider">
            <span>Model mAP@50</span>
            <ShieldCheck className="w-4 h-4 text-lime-400" />
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold text-white tabular-nums">
              {metrics?.metrics.mAP50 != null
                ? `${(metrics.metrics.mAP50 * 100).toFixed(2)}%`
                : '—'}
            </span>
            <span className="text-xs font-mono text-lime-400">Test Split</span>
          </div>
          <p className="mt-2 text-xs text-zinc-500">
            5 detection classes · 640px input
          </p>
        </div>
      </div>

      {/* Main Split: Live Preview + Detection Summary / Alerts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 panel-card overflow-hidden flex flex-col">
          <div className="px-5 py-3.5 border-b border-[#222B36] flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Camera className="w-4 h-4 text-lime-400" />
              <h2 className="text-sm font-medium text-white">Live Monitoring Preview</h2>
            </div>
            <button
              onClick={() => onNavigate('live')}
              className="text-xs font-mono text-lime-400 hover:text-lime-300 transition-colors"
            >
              Open Full Console →
            </button>
          </div>
          <div className="relative bg-[#080A0D] aspect-video flex items-center justify-center">
            {telemetry.monitoring ? (
              <img
                src="/api/monitor/stream"
                alt="Live DMS stream"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-center px-6 py-10">
                <div className="w-12 h-12 rounded-full bg-[#151B24] border border-[#232D3B] flex items-center justify-center mx-auto mb-3">
                  <Camera className="w-5 h-5 text-zinc-500" />
                </div>
                <p className="text-sm font-medium text-zinc-300">Camera Standby</p>
                <p className="text-xs text-zinc-500 mt-1 max-w-xs mx-auto">
                  Start the live feed to run real-time YOLOv8 object detection and MediaPipe head-pose tracking.
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="space-y-6">
          {/* Active Alerts Card */}
          <div className="panel-card p-5">
            <h2 className="text-sm font-medium text-white mb-3 flex items-center justify-between">
              <span>Safety Alerts</span>
              <span className="text-xs font-mono text-zinc-500">LIVE</span>
            </h2>
            {telemetry.alerts.length === 0 ? (
              <p className="text-xs text-zinc-500 py-4 text-center border border-dashed border-[#232D3B] rounded-lg">
                {telemetry.monitoring
                  ? 'No active risk indicators detected.'
                  : 'Start monitoring to receive live safety alerts.'}
              </p>
            ) : (
              <ul className="space-y-2">
                {telemetry.alerts.map((alert, i) => {
                  const isCrit = alert.includes('CRITICAL');
                  const isWarn =
                    alert.includes('ALERT') ||
                    alert.includes('WARNING') ||
                    alert.includes('closing') ||
                    alert.includes('tilting');
                  return (
                    <li
                      key={i}
                      className={`px-3 py-2 rounded-lg text-xs font-medium border ${
                        isCrit
                          ? 'bg-red-500/15 border-red-500/40 text-red-300'
                          : isWarn
                            ? 'bg-amber-500/10 border-amber-500/35 text-amber-200'
                            : 'bg-[#171D26] border-[#253040] text-zinc-300'
                      }`}
                    >
                      {alert}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          {/* Detection Summary Card */}
          <div className="panel-card p-5">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-sm font-medium text-white flex items-center gap-2">
                <Eye className="w-4 h-4 text-lime-400" />
                Detection Summary
              </h2>
              <span className="text-xs font-mono text-zinc-400 tabular-nums">
                {totalDetections} active
              </span>
            </div>
            <div className="space-y-2">
              {['Open Eye', 'Closed Eye', 'Phone', 'Cigarette', 'Seatbelt'].map((cls) => {
                const count = telemetry.detection_counts[cls] || 0;
                return (
                  <div
                    key={cls}
                    className="flex items-center justify-between py-1.5 border-b border-[#1D242E] last:border-0 text-xs"
                  >
                    <span className="text-zinc-300">{cls}</span>
                    <span
                      className={`font-mono px-2 py-0.5 rounded tabular-nums ${
                        count > 0
                          ? cls === 'Closed Eye' || cls === 'Phone' || cls === 'Cigarette'
                            ? 'bg-red-500/15 text-red-400'
                            : 'bg-lime-500/15 text-lime-400'
                          : 'bg-[#181F29] text-zinc-500'
                      }`}
                    >
                      {count}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
