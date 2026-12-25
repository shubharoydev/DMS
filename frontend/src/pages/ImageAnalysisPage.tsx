import { useRef, useState } from 'react';
import { Image as ImageIcon, Loader2, ScanSearch, Upload } from 'lucide-react';
import { api } from '../api';
import type { ImageAnalysisResponse } from '../types';

export function ImageAnalysisPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [conf, setConf] = useState(0.35);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ImageAnalysisResponse | null>(null);

  const runInference = async (file: File, threshold: number) => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.analyzeImage(file, threshold);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference failed');
    } finally {
      setLoading(false);
    }
  };

  const handleFileChange = (file: File | undefined) => {
    if (!file) return;
    setSelectedFile(file);
    runInference(file, conf);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <p className="text-xs font-mono uppercase tracking-[0.2em] text-lime-400">
            Single-Frame YOLOv8 Inference
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-white mt-1">
            Image Analysis
          </h1>
        </div>
        <div className="flex items-center gap-4 panel-card px-4 py-2.5">
          <span className="text-xs text-zinc-400">Confidence</span>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
            value={conf}
            onChange={(e) => setConf(parseFloat(e.target.value))}
            className="w-28 accent-lime-400"
          />
          <span className="text-xs font-mono text-lime-400 w-9 text-right">{conf.toFixed(2)}</span>
          {selectedFile && (
            <button
              onClick={() => runInference(selectedFile, conf)}
              disabled={loading}
              className="text-xs px-3 py-1.5 rounded-md bg-lime-400 text-zinc-950 font-medium hover:bg-lime-300 disabled:opacity-50"
            >
              Re-run
            </button>
          )}
        </div>
      </div>

      {/* Upload Dropzone */}
      <div
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          handleFileChange(e.dataTransfer.files?.[0]);
        }}
        className="panel-card border-dashed border-2 border-[#2A3544] hover:border-lime-400/60 transition-colors cursor-pointer p-8 text-center"
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => handleFileChange(e.target.files?.[0])}
        />
        <Upload className="w-7 h-7 text-lime-400 mx-auto mb-2.5" />
        <p className="text-sm font-medium text-zinc-200">
          {selectedFile ? `Selected: ${selectedFile.name}` : 'Drop a driver image here or click to upload'}
        </p>
        <p className="text-xs text-zinc-500 mt-1">
          Runs live inference through <span className="font-mono text-zinc-400">best_dms_yolov8.pt</span> (JPG, PNG, WEBP)
        </p>
      </div>

      {error && (
        <div className="px-4 py-3 rounded-xl bg-red-500/15 border border-red-500/40 text-sm text-red-300">
          {error}
        </div>
      )}

      {loading && (
        <div className="panel-card p-10 flex items-center justify-center gap-3 text-sm text-zinc-300">
          <Loader2 className="w-5 h-5 animate-spin text-lime-400" />
          Running YOLOv8n inference...
        </div>
      )}

      {result && !loading && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Annotated Image */}
          <div className="lg:col-span-2 panel-card overflow-hidden">
            <div className="px-5 py-3 border-b border-[#222B36] flex items-center justify-between text-xs font-mono text-zinc-400">
              <span className="flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-lime-400" />
                ANNOTATED OUTPUT ({result.width}×{result.height})
              </span>
              <span>{result.inference_ms.toFixed(1)} ms</span>
            </div>
            <div className="bg-[#080A0D] p-3 flex items-center justify-center">
              <img
                src={result.annotated_image_base64}
                alt="YOLOv8 annotated detection result"
                className="max-h-[520px] w-auto object-contain rounded"
              />
            </div>
          </div>

          {/* Detections List */}
          <div className="panel-card p-5 flex flex-col">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-sm font-medium text-white flex items-center gap-2">
                <ScanSearch className="w-4 h-4 text-lime-400" />
                Detections
              </h2>
              <span className="text-xs font-mono px-2.5 py-0.5 rounded bg-lime-500/15 text-lime-400 tabular-nums">
                {result.total_detections} total
              </span>
            </div>

            {result.detections.length === 0 ? (
              <p className="text-xs text-zinc-500 py-8 text-center">
                No objects detected above confidence {result.conf_threshold.toFixed(2)}. Try lowering the threshold.
              </p>
            ) : (
              <div className="space-y-3 overflow-y-auto max-h-[440px] pr-1">
                {result.detections.map((det, idx) => (
                  <div
                    key={idx}
                    className="p-3 rounded-lg bg-[#0D1117] border border-[#1E2632] space-y-1.5"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-zinc-100">{det.class_name}</span>
                      <span className="font-mono text-lime-400 tabular-nums">
                        {(det.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 rounded-full bg-[#1A212C] overflow-hidden">
                      <div
                        className="h-full bg-lime-400"
                        style={{ width: `${Math.round(det.confidence * 100)}%` }}
                      />
                    </div>
                    <div className="text-[11px] font-mono text-zinc-500">
                      box: [{det.bbox.join(', ')}]
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
