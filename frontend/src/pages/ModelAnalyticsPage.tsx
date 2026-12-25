import { BarChart3, Cpu, Info } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ModelAnalyticsResponse } from '../types';

export function ModelAnalyticsPage({ data }: { data: ModelAnalyticsResponse | null }) {
  if (!data) {
    return (
      <div className="panel-card p-10 text-center text-sm text-zinc-400">
        Loading real model metrics from <span className="font-mono">test_metrics.json</span>...
      </div>
    );
  }

  const m = data.metrics;
  const kpis = [
    { label: 'Precision', value: m.precision, desc: 'Correctness of positive detections' },
    { label: 'Recall', value: m.recall, desc: 'Coverage of ground-truth objects' },
    { label: 'mAP@50', value: m.mAP50, desc: 'Mean AP at IoU threshold 0.50' },
    { label: 'mAP@50-95', value: m.mAP50_95, desc: 'Strict COCO-style AP (0.50–0.95)' },
  ];

  const chartData = kpis.map((k) => ({
    name: k.label,
    score: k.value != null ? Number((k.value * 100).toFixed(2)) : 0,
  }));

  const barColors = ['#A3E635', '#84CC16', '#A3E635', '#65A30D'];

  return (
    <div className="space-y-6">
      <div>
        <p className="text-xs font-mono uppercase tracking-[0.2em] text-lime-400">
          Verified Test-Split Evaluation
        </p>
        <h1 className="text-2xl font-semibold tracking-tight text-white mt-1">
          Model Analytics
        </h1>
      </div>

      {/* Metric KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {kpis.map((k) => (
          <div key={k.label} className="panel-card p-5">
            <div className="text-xs font-mono uppercase tracking-wider text-zinc-400">
              {k.label}
            </div>
            <div className="mt-3 text-3xl font-mono font-semibold text-white tabular-nums">
              {k.value != null ? `${(k.value * 100).toFixed(2)}%` : 'N/A'}
            </div>
            <p className="mt-2 text-xs text-zinc-500">{k.desc}</p>
          </div>
        ))}
      </div>

      {/* Bar Chart + Model Specs */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 panel-card p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-sm font-medium text-white flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-lime-400" />
              Test Evaluation Metric Breakdown (%)
            </h2>
            <span className="text-xs font-mono text-zinc-500">Source: test_metrics.json</span>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E2632" />
                <XAxis dataKey="name" stroke="#9CA3AF" fontSize={12} />
                <YAxis domain={[0, 100]} stroke="#9CA3AF" fontSize={12} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#12161D',
                    borderColor: '#27313F',
                    borderRadius: 8,
                    fontSize: 12,
                  }}
                  formatter={(v: number) => [`${v}%`, 'Score']}
                />
                <Bar dataKey="score" radius={[6, 6, 0, 0]} maxBarSize={64}>
                  {chartData.map((_entry, idx) => (
                    <Cell key={idx} fill={barColors[idx % barColors.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card p-5">
          <h2 className="text-sm font-medium text-white flex items-center gap-2 mb-4">
            <Cpu className="w-4 h-4 text-lime-400" />
            Trained Checkpoint Metadata
          </h2>
          <dl className="space-y-2.5 text-xs">
            {[
              ['Weights File', data.model_info.file_name],
              ['Checkpoint Size', data.model_info.file_size_mb ? `${data.model_info.file_size_mb} MB` : 'N/A'],
              ['Architecture', data.model_info.architecture],
              ['Run Name', data.model_info.run_name],
              ['Input Resolution', `${data.model_info.input_size} × ${data.model_info.input_size}`],
              ['Fine-Tune Epochs', `${data.model_info.epochs} (patience ${data.model_info.patience})`],
              ['Batch Size', String(data.model_info.batch_size)],
              ['Optimizer / LR0', `${data.model_info.optimizer} / ${data.model_info.lr0}`],
              ['Classes', String(data.model_info.classes.length)],
            ].map(([k, v]) => (
              <div
                key={k}
                className="flex items-center justify-between py-1.5 border-b border-[#1D242E] last:border-0"
              >
                <dt className="text-zinc-400">{k}</dt>
                <dd className="font-mono text-zinc-200 text-right">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>

      {/* Confusion Matrix & Training Curves (Rendered only if real files exist) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="panel-card p-5">
          <h2 className="text-sm font-medium text-white mb-3">Confusion Matrix</h2>
          {data.confusion_matrix_available && data.confusion_matrix_url ? (
            <img
              src={data.confusion_matrix_url}
              alt="YOLOv8 Confusion Matrix"
              className="w-full rounded-lg border border-[#222B36]"
            />
          ) : (
            <div className="p-6 rounded-lg bg-[#0D1117] border border-dashed border-[#273242] text-xs text-zinc-400 space-y-2">
              <div className="flex items-center gap-2 text-zinc-200 font-medium">
                <Info className="w-4 h-4 text-lime-400" />
                Artifact Not Included in Export Bundle
              </div>
              <p>
                No <span className="font-mono text-zinc-300">confusion_matrix.png</span> was exported from the Colab run. To maintain strict scientific integrity, this dashboard never fabricates matrix values.
              </p>
              <p className="text-zinc-500">
                To populate this panel automatically, place <span className="font-mono">confusion_matrix.png</span> in <span className="font-mono">outputs/</span> or run <span className="font-mono">src/pipeline/03_evaluate_and_export.py</span> with your local test split.
              </p>
            </div>
          )}
        </div>

        <div className="panel-card p-5">
          <h2 className="text-sm font-medium text-white mb-3">Training Curves</h2>
          {data.training_curves_available && data.training_curves ? (
            <p className="text-xs text-lime-400">
              Loaded {data.training_curves.length} epochs from results.csv.
            </p>
          ) : (
            <div className="p-6 rounded-lg bg-[#0D1117] border border-dashed border-[#273242] text-xs text-zinc-400 space-y-2">
              <div className="flex items-center gap-2 text-zinc-200 font-medium">
                <Info className="w-4 h-4 text-lime-400" />
                Per-Epoch Log (results.csv) Not Exported
              </div>
              <p>
                Only the final held-out test metrics (<span className="font-mono text-zinc-300">test_metrics.json</span>) and weights (<span className="font-mono text-zinc-300">best_dms_yolov8.pt</span>) are present in the workspace.
              </p>
              <p className="text-zinc-500">
                Placing Ultralytics <span className="font-mono">results.csv</span> in <span className="font-mono">outputs/</span> or <span className="font-mono">runs/</span> will automatically enable training curve inspection.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
