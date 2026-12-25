import { AlertTriangle, Cpu, Layers, ShieldCheck, Workflow } from 'lucide-react';

export function AboutPage() {
  return (
    <div className="space-y-6">
      <div>
        <p className="text-xs font-mono uppercase tracking-[0.2em] text-lime-400">
          Project Documentation
        </p>
        <h1 className="text-2xl font-semibold tracking-tight text-white mt-1">
          About Driver Monitoring System (DMS)
        </h1>
      </div>

      {/* Overview */}
      <div className="panel-card p-6 space-y-3">
        <h2 className="text-base font-medium text-white flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-lime-400" />
          Project Overview
        </h2>
        <p className="text-sm text-zinc-300 leading-relaxed">
          This Driver Monitoring System (DMS) is a real-time machine learning application designed
          to identify visual indicators of driver fatigue, distraction, and cabin safety. Instead of
          single-label image classification, it combines a fine-tuned{' '}
          <span className="font-mono text-lime-400">YOLOv8n</span> object detector (predicting
          class, bounding box, and confidence across 5 classes: Open Eye, Closed Eye, Cigarette,
          Phone, and Seatbelt) with{' '}
          <span className="font-mono text-lime-400">MediaPipe FaceLandmarker</span> 3D head-pose
          estimation to detect sustained head-down posture.
        </p>
      </div>

      {/* Architecture + Tech Stack */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="panel-card p-6 space-y-4">
          <h2 className="text-base font-medium text-white flex items-center gap-2">
            <Workflow className="w-4 h-4 text-lime-400" />
            System Architecture
          </h2>
          <ol className="space-y-3 text-xs text-zinc-300">
            {[
              ['1. Data Audit & Cleaning', 'SHA-256 deduplication, conflict quarantine (304 images removed), and bounding-box feature profiling across 9,884 images.'],
              ['2. YOLOv8n Object Detection', 'Fine-tuned 5-class detector (best_dms_yolov8.pt) trained at 640px with AdamW, achieving 89.69% mAP@50 on the held-out test set.'],
              ['3. 3D Head-Pose Tracking', 'MediaPipe FaceLandmarker computes smoothed Pitch/Yaw/Roll independently of eye-closure detection, reporting UNKNOWN (GREY) if landmarks are lost.'],
              ['4. Temporal Safety & Alarm Engine', 'Sustained timers (>= 1.5s) distinguish brief blinks/glances from critical drowsiness or head-down events and drive a single-thread Windows winsound alarm.'],
              ['5. FastAPI + React Web Dashboard', 'Single-instance camera manager streams MJPEG video and 10 Hz WebSocket telemetry to a dark automotive UI alongside on-demand image inference.'],
            ].map(([title, desc]) => (
              <li key={title} className="p-3 rounded-lg bg-[#0D1117] border border-[#1E2632]">
                <div className="font-medium text-white">{title}</div>
                <p className="text-zinc-400 mt-1">{desc}</p>
              </li>
            ))}
          </ol>
        </div>

        <div className="space-y-6">
          <div className="panel-card p-6 space-y-3">
            <h2 className="text-base font-medium text-white flex items-center gap-2">
              <Cpu className="w-4 h-4 text-lime-400" />
              Technologies Used
            </h2>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              {[
                ['Detection Model', 'Ultralytics YOLOv8n (PyTorch)'],
                ['Head-Pose AI', 'MediaPipe FaceLandmarker'],
                ['Computer Vision', 'OpenCV (Python)'],
                ['Backend API', 'FastAPI + Uvicorn + WebSockets'],
                ['Frontend UI', 'React 18 + Vite + TypeScript'],
                ['Styling & Charts', 'Tailwind CSS + Recharts'],
              ].map(([k, v]) => (
                <div key={k} className="p-3 rounded-lg bg-[#0D1117] border border-[#1E2632]">
                  <div className="text-zinc-500 text-[11px] uppercase">{k}</div>
                  <div className="text-zinc-200 font-medium mt-1">{v}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="panel-card p-6 space-y-3">
            <h2 className="text-base font-medium text-white flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-400" />
              Known Limitations &amp; Scope
            </h2>
            <ul className="space-y-2 text-xs text-zinc-400 list-disc pl-4">
              <li>
                <span className="text-zinc-200">Seatbelt detection</span> checks visual presence of
                a seatbelt object and does not verify proper buckling or tension.
              </li>
              <li>
                <span className="text-zinc-200">Yawning classification</span> is trained as a
                separate Keras classifier (<span className="font-mono">yawn_classifier.keras</span>)
                and is not fused into the 5-class YOLO detector.
              </li>
              <li>
                <span className="text-zinc-200">Lighting &amp; occlusion:</span> Severe low-light
                conditions, dark sunglasses, or extreme camera angles can degrade both eye detection
                and facial landmark tracking (handled safely via GREY/UNKNOWN status).
              </li>
              <li>
                <span className="text-zinc-200">Research prototype:</span> Designed for academic
                demonstration and reproducible ML evaluation, not certified automotive safety hardware.
              </li>
            </ul>
          </div>
        </div>
      </div>

      <div className="panel-card p-5 flex items-center gap-3 text-xs text-zinc-400">
        <Layers className="w-4 h-4 text-lime-400 shrink-0" />
        <span>
          Reproducible local pipeline scripts are located under{' '}
          <span className="font-mono text-zinc-200">src/pipeline/</span> (dataset inspection &amp;
          quarantine, YOLOv8 fine-tuning, and test evaluation / ONNX export).
        </span>
      </div>
    </div>
  );
}
