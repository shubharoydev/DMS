import { useState } from 'react';
import {
  AlertOctagon,
  Camera,
  Cigarette,
  Compass,
  EyeOff,
  Play,
  Sliders,
  Smartphone,
  Square,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { api } from '../api';
import { StatusBadge } from '../components/StatusBadge';
import type { MonitorTelemetry } from '../types';

export function LiveMonitoringPage({ telemetry }: { telemetry: MonitorTelemetry }) {
  const [busy, setBusy] = useState(false);

  const handleStartStop = async () => {
    setBusy(true);
    try {
      if (telemetry.monitoring) {
        await api.stopMonitor();
      } else {
        await api.startMonitor(0);
      }
    } finally {
      setBusy(false);
    }
  };

  const handleMuteToggle = async () => {
    await api.setMute(!telemetry.muted);
  };

  const handleConfChange = async (val: number) => {
    await api.updateConfig({ conf: val });
  };

  const handlePitchChange = async (val: number) => {
    await api.updateConfig({ head_down_pitch: val });
  };

  const headDownPct = Math.min(
    100,
    Math.round((telemetry.head_down_duration / Math.max(telemetry.head_down_seconds, 0.1)) * 100)
  );
  const drowsyPct = Math.min(
    100,
    Math.round((telemetry.closed_eye_duration / Math.max(telemetry.drowsy_seconds, 0.1)) * 100)
  );
  const hasPhone = (telemetry.detection_counts['Phone'] || 0) > 0;
  const hasCigarette = (telemetry.detection_counts['Cigarette'] || 0) > 0;

  return (
    <div className="space-y-6">
      {/* Header + Primary Controls */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <p className="text-xs font-mono uppercase tracking-[0.2em] text-lime-400">
            Real-Time ADAS Stream
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-white mt-1">
            Live Driver Monitoring
          </h1>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <StatusBadge code={telemetry.status_code} label={telemetry.status_label} />
          <button
            onClick={handleMuteToggle}
            className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium border transition-colors ${
              telemetry.muted
                ? 'bg-zinc-800 border-zinc-700 text-zinc-300'
                : 'bg-[#161C25] border-[#263140] text-zinc-200 hover:border-lime-400/50'
            }`}
          >
            {telemetry.muted ? <VolumeX className="w-4 h-4 text-zinc-400" /> : <Volume2 className="w-4 h-4 text-lime-400" />}
            {telemetry.muted ? 'Alarm Muted' : 'Alarm Active'}
          </button>
          <button
            disabled={busy}
            onClick={handleStartStop}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors disabled:opacity-60 ${
              telemetry.monitoring
                ? 'bg-red-500/15 text-red-400 border border-red-500/40 hover:bg-red-500/25'
                : 'bg-lime-400 text-zinc-950 hover:bg-lime-300'
            }`}
          >
            {telemetry.monitoring ? <Square className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            {telemetry.monitoring ? 'Stop Monitoring' : 'Start Monitoring'}
          </button>
        </div>
      </div>

      {telemetry.error && (
        <div className="px-4 py-3 rounded-xl bg-red-500/15 border border-red-500/40 text-sm text-red-300 flex items-center gap-2">
          <AlertOctagon className="w-4 h-4 shrink-0" />
          <span>{telemetry.error}</span>
        </div>
      )}

      {/* Main Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Video Viewport */}
        <div className="xl:col-span-2 panel-card overflow-hidden">
          <div className="px-5 py-3 border-b border-[#222B36] flex items-center justify-between text-xs font-mono text-zinc-400">
            <span className="flex items-center gap-2">
              <span
                className={`w-2 h-2 rounded-full ${
                  telemetry.monitoring ? 'bg-lime-400 animate-pulse' : 'bg-zinc-600'
                }`}
              />
              CAMERA 0 // YOLOv8n + HEAD-POSE
            </span>
            <span className="tabular-nums">
              {telemetry.fps.toFixed(1)} FPS · CONF {telemetry.conf.toFixed(2)}
            </span>
          </div>
          <div className="relative bg-[#07090C] aspect-video flex items-center justify-center">
            {telemetry.monitoring ? (
              <img
                src="/api/monitor/stream"
                alt="Live annotated webcam stream"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-center p-8">
                <Camera className="w-10 h-10 text-zinc-600 mx-auto mb-3" />
                <p className="text-sm font-medium text-zinc-300">Monitoring Stopped</p>
                <p className="text-xs text-zinc-500 mt-1">
                  Click &ldquo;Start Monitoring&rdquo; to activate your laptop camera (single-instance safe).
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Right Telemetry Stack */}
        <div className="space-y-4">
          {/* Head Pose Card */}
          <div className="panel-card p-5">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-sm font-medium text-white flex items-center gap-2">
                <Compass className="w-4 h-4 text-lime-400" />
                Head Pose Telemetry
              </h2>
              <span
                className={`text-[11px] font-mono px-2 py-0.5 rounded ${
                  telemetry.pose.valid
                    ? 'bg-lime-500/15 text-lime-400'
                    : 'bg-zinc-700/60 text-zinc-400'
                }`}
              >
                {telemetry.pose.valid ? 'LOCKED' : 'UNKNOWN'}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2.5 text-center">
              {[
                { label: 'Pitch', val: telemetry.pose.pitch },
                { label: 'Yaw', val: telemetry.pose.yaw },
                { label: 'Roll', val: telemetry.pose.roll },
              ].map((axis) => (
                <div
                  key={axis.label}
                  className="bg-[#0D1117] border border-[#1E2632] rounded-lg py-3 px-2"
                >
                  <div className="text-[11px] uppercase tracking-wider text-zinc-500">
                    {axis.label}
                  </div>
                  <div className="mt-1 text-base font-mono font-semibold text-white tabular-nums">
                    {axis.val != null ? `${axis.val > 0 ? '+' : ''}${axis.val.toFixed(1)}°` : 'N/A'}
                  </div>
                </div>
              ))}
            </div>

            {/* Head-Down Timer Bar */}
            <div className="mt-4">
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-zinc-400">Head-Down Timer (≤ {telemetry.head_down_pitch}°)</span>
                <span className="font-mono text-zinc-200 tabular-nums">
                  {telemetry.head_down_duration.toFixed(1)}s / {telemetry.head_down_seconds.toFixed(1)}s
                </span>
              </div>
              <div className="h-2 rounded-full bg-[#1A212C] overflow-hidden">
                <div
                  className={`h-full transition-all duration-150 ${
                    headDownPct >= 100 ? 'bg-red-500' : headDownPct > 0 ? 'bg-amber-400' : 'bg-lime-400'
                  }`}
                  style={{ width: `${headDownPct}%` }}
                />
              </div>
            </div>

            {/* Drowsiness Timer Bar */}
            <div className="mt-4">
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-zinc-400 flex items-center gap-1.5">
                  <EyeOff className="w-3.5 h-3.5 text-zinc-500" />
                  Drowsiness (Closed Eye)
                </span>
                <span className="font-mono text-zinc-200 tabular-nums">
                  {telemetry.closed_eye_duration.toFixed(1)}s / {telemetry.drowsy_seconds.toFixed(1)}s
                </span>
              </div>
              <div className="h-2 rounded-full bg-[#1A212C] overflow-hidden">
                <div
                  className={`h-full transition-all duration-150 ${
                    drowsyPct >= 100 ? 'bg-red-500' : drowsyPct > 0 ? 'bg-amber-400' : 'bg-lime-400'
                  }`}
                  style={{ width: `${drowsyPct}%` }}
                />
              </div>
            </div>
          </div>

          {/* Distraction Indicators */}
          <div className="grid grid-cols-2 gap-3">
            <div
              className={`panel-card p-4 border ${
                hasPhone ? 'border-red-500/60 bg-red-500/10' : ''
              }`}
            >
              <div className="flex items-center justify-between">
                <Smartphone className={`w-4 h-4 ${hasPhone ? 'text-red-400' : 'text-zinc-500'}`} />
                <span
                  className={`text-[11px] font-mono ${
                    hasPhone ? 'text-red-400 font-semibold' : 'text-zinc-500'
                  }`}
                >
                  {hasPhone ? 'DETECTED' : 'CLEAR'}
                </span>
              </div>
              <p className="mt-2 text-xs font-medium text-zinc-200">Phone Distraction</p>
            </div>

            <div
              className={`panel-card p-4 border ${
                hasCigarette ? 'border-amber-400/60 bg-amber-500/10' : ''
              }`}
            >
              <div className="flex items-center justify-between">
                <Cigarette className={`w-4 h-4 ${hasCigarette ? 'text-amber-300' : 'text-zinc-500'}`} />
                <span
                  className={`text-[11px] font-mono ${
                    hasCigarette ? 'text-amber-300 font-semibold' : 'text-zinc-500'
                  }`}
                >
                  {hasCigarette ? 'DETECTED' : 'CLEAR'}
                </span>
              </div>
              <p className="mt-2 text-xs font-medium text-zinc-200">Cigarette Alert</p>
            </div>
          </div>

          {/* Live Threshold Controls */}
          <div className="panel-card p-5 space-y-4">
            <h2 className="text-sm font-medium text-white flex items-center gap-2">
              <Sliders className="w-4 h-4 text-lime-400" />
              Runtime Thresholds
            </h2>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-zinc-400">YOLO Confidence</span>
                <span className="font-mono text-lime-400">{telemetry.conf.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.85}
                step={0.05}
                value={telemetry.conf}
                onChange={(e) => handleConfChange(parseFloat(e.target.value))}
                className="w-full accent-lime-400"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-zinc-400">Head-Down Pitch Threshold</span>
                <span className="font-mono text-lime-400">{telemetry.head_down_pitch}°</span>
              </div>
              <input
                type="range"
                min={-35}
                max={-8}
                step={1}
                value={telemetry.head_down_pitch}
                onChange={(e) => handlePitchChange(parseFloat(e.target.value))}
                className="w-full accent-lime-400"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
