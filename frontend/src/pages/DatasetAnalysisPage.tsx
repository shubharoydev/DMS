import { Database, ShieldAlert, ShieldCheck, Layers } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { DatasetAnalyticsResponse } from '../types';

const CLASS_BAR_COLORS = ['#A3E635', '#38BDF8', '#F59E0B', '#EF4444', '#A855F7'];
const SPLIT_PIE_COLORS = ['#A3E635', '#38BDF8', '#94A3B8'];

export function DatasetAnalysisPage({ data }: { data: DatasetAnalyticsResponse | null }) {
  if (!data) {
    return (
      <div className="panel-card p-10 text-center text-sm text-zinc-400">
        Loading real dataset audit statistics from CSV artifacts...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <p className="text-xs font-mono uppercase tracking-[0.2em] text-lime-400">
          Reproducible Data Audit &amp; Hygiene
        </p>
        <h1 className="text-2xl font-semibold tracking-tight text-white mt-1">
          Dataset Analysis
        </h1>
      </div>

      {/* Integrity & Hygiene KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="panel-card p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-zinc-400">
            <span>Audited Images</span>
            <Database className="w-4 h-4 text-lime-400" />
          </div>
          <div className="mt-3 text-2xl font-mono font-semibold text-white tabular-nums">
            {data.integrity.total_images.toLocaleString()}
          </div>
          <p className="mt-2 text-xs text-zinc-500">
            Retained after quarantine: <span className="font-mono text-zinc-300">{data.integrity.clean_images_retained.toLocaleString()}</span>
          </p>
        </div>

        <div className="panel-card p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-zinc-400">
            <span>Bounding Boxes</span>
            <Layers className="w-4 h-4 text-lime-400" />
          </div>
          <div className="mt-3 text-2xl font-mono font-semibold text-white tabular-nums">
            {data.integrity.total_boxes.toLocaleString()}
          </div>
          <p className="mt-2 text-xs text-zinc-500">
            Across 5 annotated DMS classes
          </p>
        </div>

        <div className="panel-card p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-zinc-400">
            <span>Integrity Errors</span>
            <ShieldCheck className="w-4 h-4 text-lime-400" />
          </div>
          <div className="mt-3 text-2xl font-mono font-semibold text-lime-400 tabular-nums">
            {data.integrity.image_errors + data.integrity.label_errors}
          </div>
          <p className="mt-2 text-xs text-zinc-500">
            Image errors: {data.integrity.image_errors} · Label errors: {data.integrity.label_errors}
          </p>
        </div>

        <div className="panel-card p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-zinc-400">
            <span>Quarantined Images</span>
            <ShieldAlert className="w-4 h-4 text-amber-400" />
          </div>
          <div className="mt-3 text-2xl font-mono font-semibold text-amber-300 tabular-nums">
            {data.quarantine.total_quarantined.toLocaleString()}
          </div>
          <p className="mt-2 text-xs text-zinc-500">
            {data.duplicates.total_groups} SHA-256 duplicate groups ({data.duplicates.annotation_conflicts} conflicts)
          </p>
        </div>
      </div>

      {/* Class Distribution + Split Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 panel-card p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-sm font-medium text-white">Class Distribution (Bounding Boxes)</h2>
            <span className="text-xs font-mono text-zinc-500">dms_bbox_features.csv</span>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data.class_distribution}
                margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1E2632" />
                <XAxis dataKey="class_name" stroke="#9CA3AF" fontSize={12} />
                <YAxis stroke="#9CA3AF" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#12161D',
                    borderColor: '#27313F',
                    borderRadius: 8,
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={56}>
                  {data.class_distribution.map((_entry, idx) => (
                    <Cell key={idx} fill={CLASS_BAR_COLORS[idx % CLASS_BAR_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-sm font-medium text-white">Dataset Split Distribution</h2>
            <span className="text-xs font-mono text-zinc-500">Images</span>
          </div>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={data.split_distribution}
                  dataKey="images"
                  nameKey="split"
                  cx="50%"
                  cy="50%"
                  innerRadius={48}
                  outerRadius={78}
                  paddingAngle={3}
                >
                  {data.split_distribution.map((_entry, idx) => (
                    <Cell key={idx} fill={SPLIT_PIE_COLORS[idx % SPLIT_PIE_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#12161D',
                    borderColor: '#27313F',
                    borderRadius: 8,
                    fontSize: 12,
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="space-y-2 mt-2">
            {data.split_distribution.map((sp, idx) => (
              <div key={sp.split} className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-2 capitalize text-zinc-300">
                  <span
                    className="w-2.5 h-2.5 rounded-sm"
                    style={{ backgroundColor: SPLIT_PIE_COLORS[idx % SPLIT_PIE_COLORS.length] }}
                  />
                  {sp.split}
                </span>
                <span className="font-mono text-zinc-300 tabular-nums">
                  {sp.images.toLocaleString()} ({sp.image_pct}%)
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Duplicate & Quarantine Detail Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="panel-card p-5">
          <h2 className="text-sm font-medium text-white mb-4">Class Statistics Table</h2>
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-zinc-500 border-b border-[#222B36]">
                <th className="pb-2 font-medium">Class</th>
                <th className="pb-2 font-medium text-right">Boxes</th>
                <th className="pb-2 font-medium text-right">Share</th>
                <th className="pb-2 font-medium text-right">Avg Box Area</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1A212B]">
              {data.class_distribution.map((row) => (
                <tr key={row.class_name}>
                  <td className="py-2.5 text-zinc-200 font-medium">{row.class_name}</td>
                  <td className="py-2.5 text-right font-mono text-zinc-300 tabular-nums">
                    {row.count.toLocaleString()}
                  </td>
                  <td className="py-2.5 text-right font-mono text-lime-400 tabular-nums">
                    {row.percentage}%
                  </td>
                  <td className="py-2.5 text-right font-mono text-zinc-400 tabular-nums">
                    {row.avg_area_pct}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="panel-card p-5">
          <h2 className="text-sm font-medium text-white mb-4">
            Duplicate &amp; Quarantine Breakdown
          </h2>
          <div className="grid grid-cols-2 gap-3 mb-4">
            <div className="p-3 rounded-lg bg-[#0D1117] border border-[#1E2632]">
              <div className="text-[11px] text-zinc-500 uppercase">Annotation Conflicts</div>
              <div className="mt-1 text-xl font-mono font-semibold text-amber-300 tabular-nums">
                {data.duplicates.annotation_conflicts}
              </div>
            </div>
            <div className="p-3 rounded-lg bg-[#0D1117] border border-[#1E2632]">
              <div className="text-[11px] text-zinc-500 uppercase">Identical Duplicates</div>
              <div className="mt-1 text-xl font-mono font-semibold text-zinc-200 tabular-nums">
                {data.duplicates.same_annotation}
              </div>
            </div>
          </div>
          <p className="text-xs text-zinc-400 mb-3">Quarantined images by split:</p>
          <div className="grid grid-cols-3 gap-2.5 text-center">
            {data.quarantine.by_split.map((q) => (
              <div key={q.split} className="p-2.5 rounded-lg bg-[#0D1117] border border-[#1E2632]">
                <div className="text-[11px] uppercase text-zinc-500">{q.split}</div>
                <div className="mt-1 text-base font-mono font-semibold text-white tabular-nums">
                  {q.count}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
