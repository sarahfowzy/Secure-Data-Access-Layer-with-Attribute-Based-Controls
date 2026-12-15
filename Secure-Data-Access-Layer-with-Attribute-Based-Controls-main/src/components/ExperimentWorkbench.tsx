import React, { useState } from 'react';
import { Play, RotateCcw, Square } from 'lucide-react';
import { ActivationType, ModelConfig, TrainedExperiment } from '../ml/types';

interface SharedArchitectureConfig {
  hiddenLayers: number[];
  activation: ActivationType;
  learningRate: number;
  epochs: number;
  batchSize: number;
}

interface CustomRegConfig {
  dropoutRate: number;
  l2Lambda: number;
  earlyStopping: boolean;
  patience: number;
}

interface ExperimentWorkbenchProps {
  sharedArch: SharedArchitectureConfig;
  customReg: CustomRegConfig;
  experiments: TrainedExperiment[];
  isTraining: boolean;
  activeTrainingId: string | null;
  onUpdateArch: (next: Partial<SharedArchitectureConfig>) => void;
  onUpdateCustomReg: (next: Partial<CustomRegConfig>) => void;
  onRunAllSuite: () => void;
  onRunSingleModel: (config: ModelConfig) => void;
  onRunCustomVariant: () => void;
  onAbortTraining: () => void;
  onResetExperiments: () => void;
}

const ARCH_PRESETS: { label: string; layers: number[] }[] = [
  { label: 'Compact [24, 16]', layers: [24, 16] },
  { label: 'Standard [48, 48, 24]', layers: [48, 48, 24] },
  { label: 'High-Capacity [64, 64, 32]', layers: [64, 64, 32] },
];

export const ExperimentWorkbench: React.FC<ExperimentWorkbenchProps> = ({
  sharedArch,
  customReg,
  experiments,
  isTraining,
  activeTrainingId,
  onUpdateArch,
  onUpdateCustomReg,
  onRunAllSuite,
  onRunSingleModel,
  onRunCustomVariant,
  onAbortTraining,
  onResetExperiments,
}) => {
  const [archOpen, setArchOpen] = useState(true);
  const [customOpen, setCustomOpen] = useState(true);

  const archKey = JSON.stringify(sharedArch.hiddenLayers);

  return (
    <aside className="bg-white border border-slate-200 rounded-md p-5 flex flex-col gap-5">
      <div className="pb-3 border-b border-slate-200">
        <h2 className="text-base font-semibold text-slate-900">
          02. Experiment Controls
        </h2>
        <p className="text-xs text-slate-500 mt-0.5">
          Configure shared MLP backbone & run regularization comparisons
        </p>
      </div>

      {/* Primary Execution Bar */}
      <div className="flex items-center gap-2">
        {isTraining ? (
          <button
            type="button"
            onClick={onAbortTraining}
            className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-rose-600 rounded hover:bg-rose-700 transition-colors whitespace-nowrap shrink-0"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
            Stop Training
          </button>
        ) : (
          <button
            type="button"
            onClick={onRunAllSuite}
            className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-blue-600 rounded hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            Run All 5 Experiments
          </button>
        )}

        <button
          type="button"
          disabled={isTraining}
          onClick={onResetExperiments}
          title="Clear experiment history"
          aria-label="Reset experiments"
          className="p-2.5 text-slate-600 bg-slate-50 border border-slate-300 rounded hover:bg-slate-100 disabled:opacity-40 transition-colors shrink-0"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Section A: Shared Neural Network Architecture */}
      <div className="border-t border-slate-100 pt-4">
        <button
          type="button"
          onClick={() => setArchOpen((o) => !o)}
          className="w-full flex items-center justify-between text-xs font-semibold text-slate-800 mb-3"
        >
          <span>Shared Network Architecture</span>
          <span className="font-mono text-slate-400">{archOpen ? '−' : '+'}</span>
        </button>

        {archOpen && (
          <div className="space-y-3">
            <div>
              <label htmlFor="arch-select" className="block text-xs font-medium text-slate-700 mb-1">
                Hidden Layer Topology
              </label>
              <select
                id="arch-select"
                disabled={isTraining}
                value={archKey}
                onChange={(e) => onUpdateArch({ hiddenLayers: JSON.parse(e.target.value) })}
                className="w-full text-xs font-mono text-slate-900 bg-slate-50 border border-slate-300 rounded px-2.5 py-1.5"
              >
                {ARCH_PRESETS.map((p) => (
                  <option key={p.label} value={JSON.stringify(p.layers)}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label htmlFor="act-select" className="block text-xs font-medium text-slate-700 mb-1">
                  Activation
                </label>
                <select
                  id="act-select"
                  disabled={isTraining}
                  value={sharedArch.activation}
                  onChange={(e) => onUpdateArch({ activation: e.target.value as ActivationType })}
                  className="w-full text-xs font-mono text-slate-900 bg-slate-50 border border-slate-300 rounded px-2 py-1.5"
                >
                  <option value="relu">ReLU</option>
                  <option value="leaky_relu">Leaky ReLU</option>
                  <option value="tanh">Tanh</option>
                </select>
              </div>

              <div>
                <label htmlFor="batch-select" className="block text-xs font-medium text-slate-700 mb-1">
                  Batch Size
                </label>
                <select
                  id="batch-select"
                  disabled={isTraining}
                  value={sharedArch.batchSize}
                  onChange={(e) => onUpdateArch({ batchSize: Number(e.target.value) })}
                  className="w-full text-xs font-mono tabular-nums text-slate-900 bg-slate-50 border border-slate-300 rounded px-2 py-1.5"
                >
                  <option value={16}>16</option>
                  <option value={32}>32</option>
                  <option value={64}>64</option>
                </select>
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="lr-slider" className="font-medium text-slate-700">
                  Adam Learning Rate (η)
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {sharedArch.learningRate.toFixed(3)}
                </span>
              </div>
              <input
                id="lr-slider"
                type="range"
                min={0.002}
                max={0.03}
                step={0.002}
                disabled={isTraining}
                value={sharedArch.learningRate}
                onChange={(e) => onUpdateArch({ learningRate: Number(e.target.value) })}
                className="w-full lab-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="epochs-slider" className="font-medium text-slate-700">
                  Max Training Epochs
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {sharedArch.epochs} ep
                </span>
              </div>
              <input
                id="epochs-slider"
                type="range"
                min={60}
                max={240}
                step={20}
                disabled={isTraining}
                value={sharedArch.epochs}
                onChange={(e) => onUpdateArch({ epochs: Number(e.target.value) })}
                className="w-full lab-slider"
              />
            </div>
          </div>
        )}
      </div>

      {/* Section B: Custom Regularization Sandbox */}
      <div className="border-t border-slate-100 pt-4">
        <button
          type="button"
          onClick={() => setCustomOpen((o) => !o)}
          className="w-full flex items-center justify-between text-xs font-semibold text-slate-800 mb-3"
        >
          <span>Custom Regularized Variant</span>
          <span className="font-mono text-slate-400">{customOpen ? '−' : '+'}</span>
        </button>

        {customOpen && (
          <div className="space-y-3">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="dropout-slider" className="font-medium text-slate-700">
                  Dropout Probability (p)
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {customReg.dropoutRate.toFixed(2)}
                </span>
              </div>
              <input
                id="dropout-slider"
                type="range"
                min={0}
                max={0.6}
                step={0.05}
                disabled={isTraining}
                value={customReg.dropoutRate}
                onChange={(e) => onUpdateCustomReg({ dropoutRate: Number(e.target.value) })}
                className="w-full lab-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="l2-slider" className="font-medium text-slate-700">
                  L2 Weight Decay (λ)
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {customReg.l2Lambda.toFixed(4)}
                </span>
              </div>
              <input
                id="l2-slider"
                type="range"
                min={0}
                max={0.01}
                step={0.0005}
                disabled={isTraining}
                value={customReg.l2Lambda}
                onChange={(e) => onUpdateCustomReg({ l2Lambda: Number(e.target.value) })}
                className="w-full lab-slider"
              />
            </div>

            <div className="flex items-center justify-between pt-1">
              <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  disabled={isTraining}
                  checked={customReg.earlyStopping}
                  onChange={(e) => onUpdateCustomReg({ earlyStopping: e.target.checked })}
                  className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                />
                Early Stopping
              </label>

              {customReg.earlyStopping && (
                <div className="flex items-center gap-1.5 text-xs">
                  <span className="text-slate-500">Patience:</span>
                  <input
                    type="number"
                    min={5}
                    max={50}
                    disabled={isTraining}
                    value={customReg.patience}
                    onChange={(e) =>
                      onUpdateCustomReg({
                        patience: Math.max(5, Math.min(50, Number(e.target.value) || 15)),
                      })
                    }
                    className="w-14 font-mono tabular-nums text-xs bg-slate-50 border border-slate-300 rounded px-1.5 py-0.5"
                  />
                </div>
              )}
            </div>

            <button
              type="button"
              disabled={isTraining}
              onClick={onRunCustomVariant}
              className="w-full px-3 py-2 text-xs font-semibold text-slate-900 bg-slate-100 border border-slate-300 rounded hover:bg-slate-200 transition-colors disabled:opacity-50 whitespace-nowrap shrink-0"
            >
              Train Custom Variant
            </button>
          </div>
        )}
      </div>

      {/* Section C: Individual Model Suite Roster */}
      <div className="border-t border-slate-100 pt-4">
        <div className="text-xs font-semibold text-slate-800 mb-2.5">
          Suite Models (Click to Re-Run Individual)
        </div>
        <div className="divide-y divide-slate-100">
          {experiments.map((exp) => {
            const isRunningThis = activeTrainingId === exp.config.id;
            const last = exp.history[exp.history.length - 1];
            return (
              <div
                key={exp.config.id}
                className="py-2 flex items-center justify-between gap-2"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span
                      className="w-2.5 h-2.5 rounded-xs shrink-0"
                      style={{ backgroundColor: exp.config.color }}
                    />
                    <span className="text-xs font-medium text-slate-900 truncate">
                      {exp.config.name}
                    </span>
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5 pl-4">
                    {isRunningThis
                      ? `Training epoch ${last?.epoch ?? 1}/${exp.config.epochs}...`
                      : exp.testEval
                      ? `Test ${exp.testEval.testLoss.toFixed(3)} · Best ep ${exp.bestEpoch}/${exp.stoppedEpoch}`
                      : 'Ready to train'}
                  </div>
                </div>

                <button
                  type="button"
                  disabled={isTraining}
                  onClick={() => onRunSingleModel(exp.config)}
                  className="px-2.5 py-1 text-[11px] font-medium text-slate-700 bg-white border border-slate-300 rounded hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap shrink-0"
                >
                  Run
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </aside>
  );
};
