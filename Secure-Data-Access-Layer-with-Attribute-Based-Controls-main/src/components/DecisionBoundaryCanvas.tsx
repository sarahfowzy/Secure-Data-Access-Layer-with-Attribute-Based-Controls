import React, { useEffect, useRef, useState } from 'react';
import { predictSingle } from '../ml/neuralNet';
import { PreparedDataset, TrainedExperiment } from '../ml/types';

interface DecisionBoundaryCanvasProps {
  dataset: PreparedDataset;
  experiments: TrainedExperiment[];
  leftModelId: string;
  rightModelId: string;
  onChangeLeftModel: (id: string) => void;
  onChangeRightModel: (id: string) => void;
}

type SplitOverlay = 'all' | 'train' | 'val' | 'test';

function drawSingleModelCanvas(
  canvas: HTMLCanvasElement,
  dataset: PreparedDataset,
  experiment: TrainedExperiment | undefined,
  splitOverlay: SplitOverlay
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  const { xMin, xMax, yMin, yMax } = dataset.plotBounds;
  const toCanvasX = (x: number) => ((x - xMin) / (xMax - xMin)) * width;
  const toCanvasY = (y: number) => height - ((y - yMin) / (yMax - yMin)) * height;

  const is2D = dataset.featureNames.length >= 2;
  const snapshot = experiment?.weightsSnapshot ?? null;

  // 1. Background prediction field
  if (dataset.taskType === 'classification' && is2D && snapshot) {
    const gridRes = 56;
    const cellW = width / gridRes;
    const cellH = height / gridRes;
    const extraDefaults = new Array(Math.max(0, dataset.featureNames.length - 2)).fill(0);

    for (let gx = 0; gx < gridRes; gx++) {
      const fx = xMin + ((gx + 0.5) / gridRes) * (xMax - xMin);
      for (let gy = 0; gy < gridRes; gy++) {
        const fy = yMax - ((gy + 0.5) / gridRes) * (yMax - yMin);
        const prob = predictSingle(snapshot, [fx, fy, ...extraDefaults]);
        // Soft clinical blue vs warm amber probability surface
        if (prob >= 0.5) {
          const alpha = 0.06 + (prob - 0.5) * 0.42;
          ctx.fillStyle = `rgba(37, 99, 235, ${alpha.toFixed(3)})`;
        } else {
          const alpha = 0.06 + (0.5 - prob) * 0.42;
          ctx.fillStyle = `rgba(217, 119, 6, ${alpha.toFixed(3)})`;
        }
        ctx.fillRect(gx * cellW, gy * cellH, cellW + 0.8, cellH + 0.8);
      }
    }

    // Subtle contour line at p = 0.5
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.25)';
    ctx.lineWidth = 1;
  } else {
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(0, 0, width, height);
  }

  // Coordinate crosshair grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
  ctx.lineWidth = 1;
  if (xMin < 0 && xMax > 0) {
    const zx = toCanvasX(0);
    ctx.beginPath();
    ctx.moveTo(zx, 0);
    ctx.lineTo(zx, height);
    ctx.stroke();
  }
  if (yMin < 0 && yMax > 0) {
    const zy = toCanvasY(0);
    ctx.beginPath();
    ctx.moveTo(0, zy);
    ctx.lineTo(width, zy);
    ctx.stroke();
  }

  // 2. Regression learned curve
  if (dataset.taskType === 'regression' && snapshot) {
    ctx.beginPath();
    const steps = 160;
    const extraDefaults = new Array(Math.max(0, dataset.featureNames.length - 1)).fill(0);
    for (let i = 0; i <= steps; i++) {
      const fx = xMin + (i / steps) * (xMax - xMin);
      const predY = predictSingle(snapshot, [fx, ...extraDefaults]);
      const cx = toCanvasX(fx);
      const cy = toCanvasY(predY);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    }
    ctx.strokeStyle = experiment?.config.color || '#2563EB';
    ctx.lineWidth = 2.6;
    ctx.stroke();
  }

  // 3. Plot data points
  const drawPoints = (
    samples: PreparedDataset['train'],
    shape: 'circle' | 'square' | 'triangle',
    alpha: number
  ) => {
    for (const s of samples) {
      const px = toCanvasX(s.features[0]);
      const py = toCanvasY(is2D ? s.features[1] : s.target);

      const fill =
        dataset.taskType === 'classification'
          ? s.target === 1
            ? `rgba(37, 99, 235, ${alpha})`
            : `rgba(217, 119, 6, ${alpha})`
          : `rgba(15, 23, 42, ${alpha})`;

      ctx.fillStyle = fill;
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.1;

      if (shape === 'circle') {
        ctx.beginPath();
        ctx.arc(px, py, 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else if (shape === 'square') {
        ctx.fillRect(px - 3.2, py - 3.2, 6.4, 6.4);
        ctx.strokeRect(px - 3.2, py - 3.2, 6.4, 6.4);
      } else {
        ctx.beginPath();
        ctx.moveTo(px, py - 4.2);
        ctx.lineTo(px + 3.8, py + 3.2);
        ctx.lineTo(px - 3.8, py + 3.2);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }
  };

  if (splitOverlay === 'all' || splitOverlay === 'train') {
    drawPoints(dataset.train, 'circle', 0.85);
  }
  if (splitOverlay === 'all' || splitOverlay === 'val') {
    drawPoints(dataset.val, 'square', 0.9);
  }
  if (splitOverlay === 'all' || splitOverlay === 'test') {
    drawPoints(dataset.test, 'triangle', 0.95);
  }
}

export const DecisionBoundaryCanvas: React.FC<DecisionBoundaryCanvasProps> = ({
  dataset,
  experiments,
  leftModelId,
  rightModelId,
  onChangeLeftModel,
  onChangeRightModel,
}) => {
  const [splitOverlay, setSplitOverlay] = useState<SplitOverlay>('all');
  const leftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rightCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const leftModel = experiments.find((e) => e.config.id === leftModelId);
  const rightModel = experiments.find((e) => e.config.id === rightModelId);

  useEffect(() => {
    if (leftCanvasRef.current) {
      drawSingleModelCanvas(leftCanvasRef.current, dataset, leftModel, splitOverlay);
    }
    if (rightCanvasRef.current) {
      drawSingleModelCanvas(rightCanvasRef.current, dataset, rightModel, splitOverlay);
    }
  }, [dataset, leftModel, rightModel, splitOverlay]);

  const isMultiDimNotice = dataset.featureNames.length > 2;

  return (
    <div className="bg-white border border-slate-200 rounded-md p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            {dataset.taskType === 'classification'
              ? 'Side-by-Side Decision Surface Comparison'
              : 'Side-by-Side Regression Fit Comparison'}
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            {isMultiDimNotice
              ? `2D slice across ${dataset.featureNames[0]} × ${dataset.featureNames[1]} (remaining features held at training mean)`
              : `Inspect how unregularized models carve jagged pockets around noise while regularized boundaries stay smooth`}
          </p>
        </div>

        <div className="flex items-center p-0.5 bg-slate-100 rounded border border-slate-200">
          {(['all', 'train', 'val', 'test'] as SplitOverlay[]).map((mode) => (
            <button
              key={mode}
              type="button"
              onClick={() => setSplitOverlay(mode)}
              className={`px-2.5 py-1 text-xs font-medium rounded-xs capitalize transition-colors whitespace-nowrap shrink-0 ${
                splitOverlay === mode
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {mode === 'all' ? 'All Splits' : `${mode} Set`}
            </button>
          ))}
        </div>
      </div>

      {/* Legend strip */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 py-2.5 text-xs text-slate-600 border-b border-slate-100">
        <span>● Train ({dataset.train.length})</span>
        <span>■ Validation ({dataset.val.length})</span>
        <span>▲ Test ({dataset.test.length})</span>
        {dataset.taskType === 'classification' && (
          <>
            <span className="text-slate-300">|</span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 bg-amber-600 inline-block rounded-xs" /> Class 0
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 bg-blue-600 inline-block rounded-xs" /> Class 1
            </span>
          </>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5 mt-4">
        {/* Left Panel */}
        <div>
          <div className="flex items-center justify-between gap-2 mb-2">
            <select
              value={leftModelId}
              onChange={(e) => onChangeLeftModel(e.target.value)}
              aria-label="Select left comparison model"
              className="text-xs font-medium text-slate-900 bg-slate-50 border border-slate-300 rounded px-2.5 py-1.5 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {experiments.map((exp) => (
                <option key={exp.config.id} value={exp.config.id}>
                  {exp.config.name}
                </option>
              ))}
            </select>
            {leftModel?.testEval && (
              <span className="text-xs font-mono tabular-nums text-slate-600">
                Test Loss: <strong className="text-slate-900">{leftModel.testEval.testLoss.toFixed(3)}</strong>
              </span>
            )}
          </div>
          <div className="border border-slate-200 rounded overflow-hidden bg-slate-50">
            <canvas ref={leftCanvasRef} width={420} height={300} className="w-full h-auto block" />
          </div>
        </div>

        {/* Right Panel */}
        <div>
          <div className="flex items-center justify-between gap-2 mb-2">
            <select
              value={rightModelId}
              onChange={(e) => onChangeRightModel(e.target.value)}
              aria-label="Select right comparison model"
              className="text-xs font-medium text-slate-900 bg-slate-50 border border-slate-300 rounded px-2.5 py-1.5 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {experiments.map((exp) => (
                <option key={exp.config.id} value={exp.config.id}>
                  {exp.config.name}
                </option>
              ))}
            </select>
            {rightModel?.testEval && (
              <span className="text-xs font-mono tabular-nums text-slate-600">
                Test Loss: <strong className="text-slate-900">{rightModel.testEval.testLoss.toFixed(3)}</strong>
              </span>
            )}
          </div>
          <div className="border border-slate-200 rounded overflow-hidden bg-slate-50">
            <canvas ref={rightCanvasRef} width={420} height={300} className="w-full h-auto block" />
          </div>
        </div>
      </div>
    </div>
  );
};
