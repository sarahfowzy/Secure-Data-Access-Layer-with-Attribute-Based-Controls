import React, { useMemo, useState } from 'react';
import { TaskType, TrainedExperiment } from '../ml/types';

interface LearningCurvesChartProps {
  experiments: TrainedExperiment[];
  taskType: TaskType;
  visibleIds: Set<string>;
  onToggleVisible: (id: string) => void;
}

type CurveViewMode = 'loss' | 'metric' | 'gap';

export const LearningCurvesChart: React.FC<LearningCurvesChartProps> = ({
  experiments,
  taskType,
  visibleIds,
  onToggleVisible,
}) => {
  const [viewMode, setViewMode] = useState<CurveViewMode>('loss');
  const [showTrainCurves, setShowTrainCurves] = useState<boolean>(true);
  const [logScale, setLogScale] = useState<boolean>(false);
  const [hoverEpoch, setHoverEpoch] = useState<number | null>(null);

  const visibleExperiments = useMemo(
    () => experiments.filter((e) => visibleIds.has(e.config.id) && e.history.length > 0),
    [experiments, visibleIds]
  );

  const width = 820;
  const height = 360;
  const margin = { top: 20, right: 24, bottom: 42, left: 60 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;

  const { maxEpoch, yMin, yMax, yTicks, xTicks } = useMemo(() => {
    let maxEp = 10;
    let minV = Infinity;
    let maxV = -Infinity;

    for (const exp of visibleExperiments) {
      for (const pt of exp.history) {
        if (pt.epoch > maxEp) maxEp = pt.epoch;
        const vals: number[] = [];
        if (viewMode === 'loss') {
          vals.push(pt.valLoss);
          if (showTrainCurves) vals.push(pt.trainLoss);
        } else if (viewMode === 'metric') {
          vals.push(pt.valMetric);
          if (showTrainCurves) vals.push(pt.trainMetric);
        } else {
          vals.push(pt.generalizationGap);
        }
        for (const v of vals) {
          if (Number.isFinite(v)) {
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
          }
        }
      }
    }

    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
      minV = 0;
      maxV = 1;
    }

    if (viewMode === 'loss' && logScale) {
      minV = Math.max(0.005, minV);
      maxV = Math.max(minV * 2, maxV * 1.12);
    } else if (viewMode === 'metric') {
      minV = Math.max(-0.2, Math.min(minV - 0.05, taskType === 'classification' ? 0.45 : 0));
      maxV = Math.min(1.02, Math.max(1.0, maxV + 0.03));
    } else if (viewMode === 'gap') {
      minV = Math.min(-0.05, minV * 1.1);
      maxV = Math.max(0.08, maxV * 1.15);
    } else {
      minV = Math.max(0, minV * 0.9);
      maxV = Math.max(0.1, maxV * 1.12);
    }

    if (Math.abs(maxV - minV) < 1e-5) {
      maxV = minV + 0.1;
    }

    const yTickCount = 5;
    const yt: number[] = [];
    for (let i = 0; i <= yTickCount; i++) {
      if (viewMode === 'loss' && logScale) {
        const logMin = Math.log10(minV);
        const logMax = Math.log10(maxV);
        yt.push(Math.pow(10, logMin + ((logMax - logMin) * i) / yTickCount));
      } else {
        yt.push(minV + ((maxV - minV) * i) / yTickCount);
      }
    }

    const xTickCount = 6;
    const xt: number[] = [];
    for (let i = 0; i <= xTickCount; i++) {
      xt.push(Math.max(1, Math.round(1 + ((maxEp - 1) * i) / xTickCount)));
    }

    return { maxEpoch: maxEp, yMin: minV, yMax: maxV, yTicks: yt, xTicks: xt };
  }, [visibleExperiments, viewMode, showTrainCurves, logScale, taskType]);

  const scaleX = (epoch: number) => {
    if (maxEpoch <= 1) return margin.left;
    return margin.left + ((epoch - 1) / (maxEpoch - 1)) * plotW;
  };

  const scaleY = (val: number) => {
    if (viewMode === 'loss' && logScale) {
      const safe = Math.max(yMin, Math.min(yMax, val));
      const logMin = Math.log10(yMin);
      const logMax = Math.log10(yMax);
      const t = (Math.log10(safe) - logMin) / Math.max(1e-6, logMax - logMin);
      return margin.top + plotH * (1 - t);
    }
    const clamped = Math.max(yMin, Math.min(yMax, val));
    const t = (clamped - yMin) / Math.max(1e-6, yMax - yMin);
    return margin.top + plotH * (1 - t);
  };

  const buildPath = (exp: TrainedExperiment, accessor: (pt: TrainedExperiment['history'][0]) => number) => {
    if (exp.history.length === 0) return '';
    return exp.history
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${scaleX(pt.epoch).toFixed(1)},${scaleY(accessor(pt)).toFixed(1)}`)
      .join(' ');
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    if (relX < margin.left || relX > width - margin.right) {
      setHoverEpoch(null);
      return;
    }
    const norm = (relX - margin.left) / plotW;
    const ep = Math.max(1, Math.min(maxEpoch, Math.round(1 + norm * (maxEpoch - 1))));
    setHoverEpoch(ep);
  };

  const metricName = taskType === 'classification' ? 'Accuracy' : 'R² Score';

  return (
    <div className="bg-white border border-slate-200 rounded-md p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Learning Curves & Overfitting Diagnostics
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Solid curves track validation generalization · Dashed curves track training fit · Diamonds mark optimal validation checkpoints
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center p-0.5 bg-slate-100 rounded border border-slate-200">
            <button
              type="button"
              onClick={() => setViewMode('loss')}
              className={`px-3 py-1.5 text-xs font-medium rounded-xs transition-colors whitespace-nowrap shrink-0 ${
                viewMode === 'loss'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Loss Curves
            </button>
            <button
              type="button"
              onClick={() => setViewMode('metric')}
              className={`px-3 py-1.5 text-xs font-medium rounded-xs transition-colors whitespace-nowrap shrink-0 ${
                viewMode === 'metric'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {metricName}
            </button>
            <button
              type="button"
              onClick={() => setViewMode('gap')}
              className={`px-3 py-1.5 text-xs font-medium rounded-xs transition-colors whitespace-nowrap shrink-0 ${
                viewMode === 'gap'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Val − Train Gap
            </button>
          </div>

          {viewMode !== 'gap' && (
            <button
              type="button"
              onClick={() => setShowTrainCurves((prev) => !prev)}
              className={`px-3 py-1.5 text-xs font-medium border rounded transition-colors whitespace-nowrap shrink-0 ${
                showTrainCurves
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-600 border-slate-300 hover:text-slate-900'
              }`}
            >
              {showTrainCurves ? 'Train Curves: Shown' : 'Train Curves: Hidden'}
            </button>
          )}

          {viewMode === 'loss' && (
            <button
              type="button"
              onClick={() => setLogScale((prev) => !prev)}
              className={`px-3 py-1.5 text-xs font-medium border rounded transition-colors whitespace-nowrap shrink-0 ${
                logScale
                  ? 'bg-blue-600 text-white border-blue-600'
                  : 'bg-white text-slate-600 border-slate-300 hover:text-slate-900'
              }`}
            >
              {logScale ? 'Scale: Log₁₀' : 'Scale: Linear'}
            </button>
          )}
        </div>
      </div>

      {/* Model toggle legend bar */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 py-3 border-b border-slate-100 text-xs">
        {experiments.map((exp) => {
          const active = visibleIds.has(exp.config.id);
          const hasData = exp.history.length > 0;
          const last = exp.history[exp.history.length - 1];
          return (
            <button
              key={exp.config.id}
              type="button"
              onClick={() => onToggleVisible(exp.config.id)}
              className={`flex items-center gap-2 py-1 px-1.5 rounded transition-opacity whitespace-nowrap shrink-0 ${
                active ? 'opacity-100 text-slate-900' : 'opacity-40 text-slate-500 hover:opacity-75'
              }`}
            >
              <span
                className="w-3 h-1 inline-block rounded-xs"
                style={{ backgroundColor: exp.config.color }}
              />
              <span className="font-medium">{exp.config.name}</span>
              {hasData && (
                <span className="font-mono tabular-nums text-slate-500">
                  ({last.valLoss.toFixed(3)})
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* SVG Plot */}
      <div className="relative mt-3">
        {visibleExperiments.length === 0 ? (
          <div className="h-[340px] flex items-center justify-center border border-dashed border-slate-200 rounded bg-slate-50 text-sm text-slate-500">
            Select at least one model variant or run the validation suite to plot learning curves.
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-auto cursor-crosshair select-none"
            onPointerMove={handlePointerMove}
            onPointerLeave={() => setHoverEpoch(null)}
          >
            {/* Horizontal gridlines */}
            {yTicks.map((tick, idx) => {
              const y = scaleY(tick);
              return (
                <g key={idx}>
                  <line
                    x1={margin.left}
                    y1={y}
                    x2={width - margin.right}
                    y2={y}
                    stroke="#E2E8F0"
                    strokeWidth={1}
                  />
                  <text
                    x={margin.left - 8}
                    y={y + 4}
                    textAnchor="end"
                    className="fill-slate-500 font-mono text-[11px] tabular-nums"
                  >
                    {viewMode === 'metric'
                      ? `${(tick * 100).toFixed(0)}%`
                      : tick.toFixed(tick >= 1 ? 2 : 3)}
                  </text>
                </g>
              );
            })}

            {/* Zero reference line for Gap mode */}
            {viewMode === 'gap' && yMin < 0 && yMax > 0 && (
              <line
                x1={margin.left}
                y1={scaleY(0)}
                x2={width - margin.right}
                y2={scaleY(0)}
                stroke="#94A3B8"
                strokeDasharray="4 4"
                strokeWidth={1}
              />
            )}

            {/* Vertical gridlines */}
            {xTicks.map((ep, idx) => {
              const x = scaleX(ep);
              return (
                <g key={idx}>
                  <line
                    x1={x}
                    y1={margin.top}
                    x2={x}
                    y2={height - margin.bottom}
                    stroke="#F1F5F9"
                    strokeWidth={1}
                  />
                  <text
                    x={x}
                    y={height - margin.bottom + 18}
                    textAnchor="middle"
                    className="fill-slate-500 font-mono text-[11px] tabular-nums"
                  >
                    Ep {ep}
                  </text>
                </g>
              );
            })}

            {/* Axis Borders */}
            <line
              x1={margin.left}
              y1={margin.top}
              x2={margin.left}
              y2={height - margin.bottom}
              stroke="#CBD5E1"
              strokeWidth={1}
            />
            <line
              x1={margin.left}
              y1={height - margin.bottom}
              x2={width - margin.right}
              y2={height - margin.bottom}
              stroke="#CBD5E1"
              strokeWidth={1}
            />

            {/* Axis Titles */}
            <text
              x={margin.left + plotW / 2}
              y={height - 6}
              textAnchor="middle"
              className="fill-slate-500 text-[11px] font-medium"
            >
              Training Epoch
            </text>
            <text
              x={14}
              y={margin.top + plotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${margin.top + plotH / 2})`}
              className="fill-slate-500 text-[11px] font-medium"
            >
              {viewMode === 'loss'
                ? taskType === 'classification'
                  ? 'Binary Cross-Entropy Loss'
                  : 'Mean Squared Error'
                : viewMode === 'metric'
                ? metricName
                : 'Generalization Gap (Val − Train)'}
            </text>

            {/* Curves */}
            {visibleExperiments.map((exp) => {
              const color = exp.config.color;
              if (viewMode === 'gap') {
                return (
                  <path
                    key={`${exp.config.id}-gap`}
                    d={buildPath(exp, (p) => p.generalizationGap)}
                    fill="none"
                    stroke={color}
                    strokeWidth={2.2}
                  />
                );
              }

              const trainAccessor =
                viewMode === 'loss'
                  ? (p: TrainedExperiment['history'][0]) => p.trainLoss
                  : (p: TrainedExperiment['history'][0]) => p.trainMetric;
              const valAccessor =
                viewMode === 'loss'
                  ? (p: TrainedExperiment['history'][0]) => p.valLoss
                  : (p: TrainedExperiment['history'][0]) => p.valMetric;

              const bestPt = exp.history.find((p) => p.epoch === exp.bestEpoch);

              return (
                <g key={exp.config.id}>
                  {showTrainCurves && (
                    <path
                      d={buildPath(exp, trainAccessor)}
                      fill="none"
                      stroke={color}
                      strokeWidth={1.6}
                      strokeDasharray="5 4"
                      opacity={0.55}
                    />
                  )}
                  <path
                    d={buildPath(exp, valAccessor)}
                    fill="none"
                    stroke={color}
                    strokeWidth={2.4}
                  />
                  {bestPt && viewMode === 'loss' && (
                    <polygon
                      points={`${scaleX(bestPt.epoch)},${scaleY(bestPt.valLoss) - 5} ${
                        scaleX(bestPt.epoch) + 5
                      },${scaleY(bestPt.valLoss)} ${scaleX(bestPt.epoch)},${
                        scaleY(bestPt.valLoss) + 5
                      } ${scaleX(bestPt.epoch) - 5},${scaleY(bestPt.valLoss)}`}
                      fill={color}
                      stroke="#FFFFFF"
                      strokeWidth={1.2}
                    />
                  )}
                </g>
              );
            })}

            {/* Interactive Crosshair */}
            {hoverEpoch !== null && (
              <g>
                <line
                  x1={scaleX(hoverEpoch)}
                  y1={margin.top}
                  x2={scaleX(hoverEpoch)}
                  y2={height - margin.bottom}
                  stroke="#0F172A"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  opacity={0.45}
                />
                {visibleExperiments.map((exp) => {
                  const pt = exp.history.find((p) => p.epoch === hoverEpoch);
                  if (!pt) return null;
                  const yVal =
                    viewMode === 'loss'
                      ? pt.valLoss
                      : viewMode === 'metric'
                      ? pt.valMetric
                      : pt.generalizationGap;
                  return (
                    <circle
                      key={`dot-${exp.config.id}`}
                      cx={scaleX(pt.epoch)}
                      cy={scaleY(yVal)}
                      r={4}
                      fill={exp.config.color}
                      stroke="#FFFFFF"
                      strokeWidth={1.5}
                    />
                  );
                })}
              </g>
            )}
          </svg>
        )}

        {/* Crosshair HUD readout */}
        {hoverEpoch !== null && visibleExperiments.length > 0 && (
          <div className="mt-2 px-3 py-2 bg-slate-50 border border-slate-200 rounded flex flex-wrap items-center gap-x-6 gap-y-1 text-xs font-mono tabular-nums">
            <span className="font-semibold text-slate-900">Epoch {hoverEpoch}</span>
            {visibleExperiments.map((exp) => {
              const pt = exp.history.find((p) => p.epoch === hoverEpoch);
              if (!pt) return null;
              return (
                <span key={exp.config.id} className="flex items-center gap-1.5 text-slate-700">
                  <span
                    className="w-2 h-2 inline-block rounded-xs"
                    style={{ backgroundColor: exp.config.color }}
                  />
                  <span className="font-sans font-medium text-slate-800">{exp.config.name}:</span>
                  {viewMode === 'loss' && (
                    <span>
                      Train {pt.trainLoss.toFixed(3)} / Val {pt.valLoss.toFixed(3)}
                    </span>
                  )}
                  {viewMode === 'metric' && (
                    <span>
                      Train {(pt.trainMetric * 100).toFixed(1)}% / Val {(pt.valMetric * 100).toFixed(1)}%
                    </span>
                  )}
                  {viewMode === 'gap' && (
                    <span>
                      Gap {pt.generalizationGap >= 0 ? '+' : ''}
                      {pt.generalizationGap.toFixed(3)}
                    </span>
                  )}
                </span>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
