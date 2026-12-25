import { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Camera,
  Database,
  Image as ImageIcon,
  Info,
  Shield,
} from 'lucide-react';
import { api } from './api';
import { useMonitorStream } from './hooks/useMonitorStream';
import { AboutPage } from './pages/AboutPage';
import { DatasetAnalysisPage } from './pages/DatasetAnalysisPage';
import { ImageAnalysisPage } from './pages/ImageAnalysisPage';
import { LiveMonitoringPage } from './pages/LiveMonitoringPage';
import { ModelAnalyticsPage } from './pages/ModelAnalyticsPage';
import { OverviewPage } from './pages/OverviewPage';
import type { DatasetAnalyticsResponse, ModelAnalyticsResponse, PageId } from './types';

const NAV_ITEMS: { id: PageId; label: string; icon: typeof Activity }[] = [
  { id: 'overview', label: 'Overview', icon: Activity },
  { id: 'live', label: 'Live Monitoring', icon: Camera },
  { id: 'image', label: 'Image Analysis', icon: ImageIcon },
  { id: 'analytics', label: 'Model Analytics', icon: BarChart3 },
  { id: 'dataset', label: 'Dataset Analysis', icon: Database },
  { id: 'about', label: 'About', icon: Info },
];

export default function App() {
  const [page, setPage] = useState<PageId>('overview');
  const { telemetry, connected } = useMonitorStream();
  const [metrics, setMetrics] = useState<ModelAnalyticsResponse | null>(null);
  const [dataset, setDataset] = useState<DatasetAnalyticsResponse | null>(null);

  useEffect(() => {
    api.getMetrics().then(setMetrics).catch(() => {});
    api.getDataset().then(setDataset).catch(() => {});
  }, []);

  return (
    <div className="min-h-screen bg-[#090B0E] text-zinc-100 flex flex-col lg:flex-row">
      {/* Sidebar */}
      <aside className="w-full lg:w-64 shrink-0 bg-[#0D1015] border-b lg:border-b-0 lg:border-r border-[#1E2631] flex flex-col">
        <div className="px-5 py-5 border-b border-[#1E2631] flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-lime-400/15 border border-lime-400/40 flex items-center justify-center">
            <Shield className="w-5 h-5 text-lime-400" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-white">DMS Console</div>
            <div className="text-[11px] font-mono text-zinc-500">YOLOv8n · ADAS AI</div>
          </div>
        </div>

        <nav className="p-3 flex lg:flex-col gap-1 overflow-x-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = page === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setPage(item.id)}
                className={`flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium whitespace-nowrap transition-colors ${
                  active
                    ? 'bg-lime-400/12 text-lime-400 border border-lime-400/30'
                    : 'text-zinc-400 hover:text-zinc-100 hover:bg-[#151A22] border border-transparent'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="hidden lg:block mt-auto p-4 border-t border-[#1E2631]">
          <div className="p-3 rounded-lg bg-[#12161D] border border-[#222B36] text-xs space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-zinc-400">Backend API</span>
              <span
                className={`inline-flex items-center gap-1.5 font-mono ${
                  connected ? 'text-lime-400' : 'text-red-400'
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    connected ? 'bg-lime-400' : 'bg-red-500'
                  }`}
                />
                {connected ? 'LIVE' : 'OFFLINE'}
              </span>
            </div>
            <div className="flex items-center justify-between text-zinc-500">
              <span>Camera</span>
              <span className="font-mono text-zinc-300">
                {telemetry.monitoring ? `${telemetry.fps.toFixed(1)} FPS` : 'IDLE'}
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 p-5 sm:p-8 max-w-[1440px] w-full mx-auto">
        {page === 'overview' && (
          <OverviewPage
            telemetry={telemetry}
            wsConnected={connected}
            metrics={metrics}
            onNavigate={setPage}
          />
        )}
        {page === 'live' && <LiveMonitoringPage telemetry={telemetry} />}
        {page === 'image' && <ImageAnalysisPage />}
        {page === 'analytics' && <ModelAnalyticsPage data={metrics} />}
        {page === 'dataset' && <DatasetAnalysisPage data={dataset} />}
        {page === 'about' && <AboutPage />}
      </main>
    </div>
  );
}
