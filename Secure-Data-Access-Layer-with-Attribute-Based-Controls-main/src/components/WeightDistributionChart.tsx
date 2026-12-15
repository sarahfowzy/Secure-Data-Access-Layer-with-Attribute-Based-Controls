import React, { useState } from 'react';
import { TrainedExperiment } from '../ml/types';

interface WeightDistributionChartProps {
  experiments: TrainedExperiment[];
}

export const WeightDistributionChart: React.FC<WeightDistributionChartProps> = ({
  experiments,
}) => {
  const completed = experiments.filter((e) => e.status === 'completed' && e.testEval);
  const [selectedId, setSelectedId] = useState<string>('l2');

  const active =
    completed.find((e) => e.config.id === selectedId) || completed[0] || null;
  const baseline = completed.find((e) => e.config.strategy === 'baseline') || null;

  const maxNorm = Math.max(
    1,
    ...completed.map((e) => e.testEval?.weightL2Norm ?? 0)
  );

  return (
    <div className="bg-white border border-slate-200 rounded-md p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Parameter Magnitude & Weight Decay Inspection
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Compare total L2 weight norms and parameter histograms across regularized runs
          </p>
        </div>

        {completed.length > 0 && (
          <select
            value={active?.config.id ?? ''}
            onChange={(e) => setSelectedId(e.target.value)}
            aria-label="Inspect weight histogram for model"
            className="text-xs font-medium text-slate-900 bg-slate-50 border border-slate-300 rounded px-2.5 py-1.5 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {completed.map((exp) => (
              <option key={exp.config.id} value={exp.config.id}>
                {exp.config.name}
              </option>
            ))}
          </select>
        )}
      </div>

      {completed.length === 0 ? (
        <div className="h-56 flex items-center justify-center text-sm text-slate-500">
          Complete at least one training run to inspect parameter norm distributions.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-4">
          {/* Left: L2 Norm Bar Comparison */}
          <div>
            <div className="text-xs font-medium text-slate-700 mb-3">
              Total Network Weight Norm (‖W‖₂)
            </div>
            <div className="space-y-2.5">
              {completed.map((exp) => {
                const norm = exp.testEval?.weightL2Norm ?? 0;
                const widthPct = Math.min(100, (norm / maxNorm) * 100);
                return (
                  <div key={exp.config.id}>
                    <div className="flex items-center justify-between text-xs mb-1">
                      <span className="font-medium text-slate-800 truncate pr-2">
                        {exp.config.name}
                      </span>
                      <span className="font-mono tabular-nums text-slate-600">
                        {norm.toFixed(2)}
                      </span>
                    </div>
                    <div className="w-full h-2.5 bg-slate-100 rounded-xs overflow-hidden">
                      <div
                        className="h-full transition-all duration-200"
                        style={{
                          width: `${widthPct}%`,
                          backgroundColor: exp.config.color,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right: Selected Model Weight Histogram vs Baseline */}
          {active && (
            <div>
              <div className="flex items-center justify-between text-xs mb-3">
                <span className="font-medium text-slate-700">
                  Weight Distribution: {active.config.name}
                </span>
                {baseline && baseline.config.id !== active.config.id && (
                  <span className="text-slate-500 font-mono">
                    Outline: Baseline
                  </span>
                )}
              </div>

              {(() => {
                const maxCount = Math.max(
                  1,
                  ...active.weightHistogram.map((b) => b.count),
                  ...(baseline ? baseline.weightHistogram.map((b) => b.count) : [0])
                );
                const svgW = 420;
                const svgH = 165;
                const padL = 32;
                const padB = 24;
                const padT = 10;
                const plotW = svgW - padL - 10;
                const plotH = svgH - padB - padT;
                const barW = plotW / active.weightHistogram.length;

                return (
                  <svg viewBox={`0 0 ${svgW} ${svgH}`} className="w-full h-auto">
                    <line
                      x1={padL}
                      y1={padT + plotH}
                      x2={svgW - 10}
                      y2={padT + plotH}
                      stroke="#CBD5E1"
                      strokeWidth={1}
                    />
                    {active.weightHistogram.map((bin, i) => {
                      const h = (bin.count / maxCount) * plotH;
                      const x = padL + i * barW + 2;
                      const y = padT + plotH - h;
                      const baseBin = baseline?.weightHistogram[i];
                      const baseH = baseBin ? (baseBin.count / maxCount) * plotH : 0;

                      return (
                        <g key={i}>
                          <rect
                            x={x}
                            y={y}
                            width={Math.max(2, barW - 4)}
                            height={h}
                            fill={active.config.color}
                            opacity={0.78}
                          />
                          {baseline && baseline.config.id !== active.config.id && (
                            <rect
                              x={x}
                              y={padT + plotH - baseH}
                              width={Math.max(2, barW - 4)}
                              height={baseH}
                              fill="none"
                              stroke="#64748B"
                              strokeWidth={1}
                              strokeDasharray="2 2"
                            />
                          )}
                          {i % 3 === 0 && (
                            <text
                              x={x + (barW - 4) / 2}
                              y={svgH - 6}
                              textAnchor="middle"
                              className="fill-slate-500 font-mono text-[9px] tabular-nums"
                            >
                              {bin.binLabel}
                            </text>
                          )}
                        </g>
                      );
                    })}
                    <text
                      x={padL - 4}
                      y={padT + 8}
                      textAnchor="end"
                      className="fill-slate-400 font-mono text-[9px] tabular-nums"
                    >
                      {maxCount}
                    </text>
                    <text
                      x={padL - 4}
                      y={padT + plotH}
                      textAnchor="end"
                      className="fill-slate-400 font-mono text-[9px] tabular-nums"
                    >
                      0
                    </text>
                  </svg>
                );
              })()}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
