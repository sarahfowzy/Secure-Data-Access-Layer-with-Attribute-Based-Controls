import React, { useRef, useState } from 'react';
import { Upload } from 'lucide-react';
import {
  CustomCsvData,
  DATASET_PRESETS,
  parseCsvDataset,
} from '../ml/datasets';
import {
  DatasetPresetId,
  DatasetSplitConfig,
  PreparedDataset,
  ScalingMethod,
} from '../ml/types';

interface DatasetSplitPanelProps {
  config: DatasetSplitConfig;
  dataset: PreparedDataset;
  customCsv: CustomCsvData | null;
  isTraining: boolean;
  onUpdateConfig: (next: Partial<DatasetSplitConfig>) => void;
  onUploadCustomCsv: (data: CustomCsvData) => void;
}

export const DatasetSplitPanel: React.FC<DatasetSplitPanelProps> = ({
  config,
  dataset,
  customCsv,
  isTraining,
  onUpdateConfig,
  onUploadCustomCsv,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [csvError, setCsvError] = useState<string | null>(null);

  const handlePresetClick = (id: DatasetPresetId) => {
    const meta = DATASET_PRESETS.find((p) => p.id === id);
    if (meta) {
      onUpdateConfig({
        presetId: id,
        noiseLevel: meta.defaultNoise,
        sampleCount: meta.defaultSamples,
      });
    } else {
      onUpdateConfig({ presetId: id });
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setCsvError(null);
    const text = await file.text();
    const res = parseCsvDataset(text, file.name);
    if (res.error || !res.data) {
      setCsvError(res.error || 'Failed to parse CSV file.');
    } else {
      onUploadCustomCsv(res.data);
      onUpdateConfig({ presetId: 'custom_csv' });
    }
    e.target.value = '';
  };

  const handleSplitChange = (newTrainPct: number, newValPct: number) => {
    const clampedTrain = Math.max(0.4, Math.min(0.8, newTrainPct));
    const clampedVal = Math.max(0.1, Math.min(0.9 - clampedTrain, newValPct));
    const newTest = Math.max(0.1, Number((1 - clampedTrain - clampedVal).toFixed(2)));
    onUpdateConfig({
      trainRatio: Number(clampedTrain.toFixed(2)),
      valRatio: Number(clampedVal.toFixed(2)),
      testRatio: newTest,
    });
  };

  const totalSamples = dataset.train.length + dataset.val.length + dataset.test.length;

  return (
    <section
      id="dataset"
      className="bg-white border border-slate-200 rounded-md p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            01. Dataset Selection, Leak-Free Preprocessing & Split Configuration
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Select a benchmark dataset or upload a numeric CSV · Scaler statistics are fitted strictly on the training split
          </p>
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            disabled={isTraining}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-300 rounded hover:bg-slate-100 transition-colors disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Upload className="w-3.5 h-3.5" />
            Upload CSV
          </button>
        </div>
      </div>

      {csvError && (
        <div className="mt-3 px-3 py-2 bg-rose-50 border border-rose-200 rounded text-xs text-rose-700">
          ✖ {csvError}
        </div>
      )}

      {/* Dataset Preset Segmented Bar */}
      <div className="mt-4 flex flex-wrap items-center gap-2">
        {DATASET_PRESETS.map((preset) => {
          const active = config.presetId === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              disabled={isTraining}
              onClick={() => handlePresetClick(preset.id)}
              className={`px-3.5 py-2 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 ${
                active
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300 hover:bg-slate-50'
              }`}
            >
              {preset.shortLabel}
              <span className={`ml-1.5 font-mono text-[11px] ${active ? 'text-slate-300' : 'text-slate-400'}`}>
                {preset.taskType === 'classification' ? 'CLS' : 'REG'}
              </span>
            </button>
          );
        })}

        {customCsv && (
          <button
            type="button"
            disabled={isTraining}
            onClick={() => handlePresetClick('custom_csv')}
            className={`px-3.5 py-2 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 ${
              config.presetId === 'custom_csv'
                ? 'bg-slate-900 text-white border-slate-900'
                : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
            }`}
          >
            {customCsv.name} (CSV)
          </button>
        )}
      </div>

      {/* Active Dataset Summary + Split Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mt-5 pt-4 border-t border-slate-100">
        {/* Left: Description & Split Partition Visual */}
        <div className="lg:col-span-5 space-y-3">
          <div>
            <div className="text-sm font-semibold text-slate-900">{dataset.name}</div>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">{dataset.description}</p>
          </div>

          <div className="text-xs text-slate-600 flex flex-wrap items-center gap-x-2 gap-y-1 font-mono tabular-nums">
            <span>{totalSamples} samples</span>
            <span aria-hidden="true">·</span>
            <span>{dataset.featureNames.length} features</span>
            <span aria-hidden="true">·</span>
            <span className="capitalize">{dataset.taskType}</span>
            {dataset.positiveRate && (
              <>
                <span aria-hidden="true">·</span>
                <span>
                  Pos rate {(dataset.positiveRate.train * 100).toFixed(0)}% / {(dataset.positiveRate.val * 100).toFixed(0)}% / {(dataset.positiveRate.test * 100).toFixed(0)}%
                </span>
              </>
            )}
          </div>

          {/* Split Proportion Bar */}
          <div>
            <div className="flex justify-between text-[11px] font-mono tabular-nums text-slate-600 mb-1">
              <span>Train: {dataset.train.length} ({Math.round(config.trainRatio * 100)}%)</span>
              <span>Val: {dataset.val.length} ({Math.round(config.valRatio * 100)}%)</span>
              <span>Test: {dataset.test.length} ({Math.round(config.testRatio * 100)}%)</span>
            </div>
            <div className="w-full h-2.5 flex rounded-xs overflow-hidden bg-slate-100">
              <div
                className="bg-blue-600 h-full"
                style={{ width: `${config.trainRatio * 100}%` }}
              />
              <div
                className="bg-amber-500 h-full"
                style={{ width: `${config.valRatio * 100}%` }}
              />
              <div
                className="bg-slate-800 h-full"
                style={{ width: `${config.testRatio * 100}%` }}
              />
            </div>
          </div>
        </div>

        {/* Middle: Sample & Noise Sliders */}
        <div className="lg:col-span-4 space-y-3">
          {config.presetId !== 'custom_csv' && (
            <>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="sample-count" className="font-medium text-slate-700">
                    Dataset Size (N)
                  </label>
                  <span className="font-mono tabular-nums text-slate-900">
                    {config.sampleCount} rows
                  </span>
                </div>
                <input
                  id="sample-count"
                  type="range"
                  min={120}
                  max={600}
                  step={20}
                  disabled={isTraining}
                  value={config.sampleCount}
                  onChange={(e) => onUpdateConfig({ sampleCount: Number(e.target.value) })}
                  className="w-full lab-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="noise-level" className="font-medium text-slate-700">
                    Observation Noise (σ)
                  </label>
                  <span className="font-mono tabular-nums text-slate-900">
                    {config.noiseLevel.toFixed(2)}
                  </span>
                </div>
                <input
                  id="noise-level"
                  type="range"
                  min={0.05}
                  max={0.45}
                  step={0.01}
                  disabled={isTraining}
                  value={config.noiseLevel}
                  onChange={(e) => onUpdateConfig({ noiseLevel: Number(e.target.value) })}
                  className="w-full lab-slider"
                />
              </div>
            </>
          )}

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="train-ratio" className="font-medium text-slate-700">
                  Train Split
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {Math.round(config.trainRatio * 100)}%
                </span>
              </div>
              <input
                id="train-ratio"
                type="range"
                min={0.4}
                max={0.8}
                step={0.05}
                disabled={isTraining}
                value={config.trainRatio}
                onChange={(e) => handleSplitChange(Number(e.target.value), config.valRatio)}
                className="w-full lab-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="val-ratio" className="font-medium text-slate-700">
                  Val Split
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {Math.round(config.valRatio * 100)}%
                </span>
              </div>
              <input
                id="val-ratio"
                type="range"
                min={0.1}
                max={0.4}
                step={0.05}
                disabled={isTraining}
                value={config.valRatio}
                onChange={(e) => handleSplitChange(config.trainRatio, Number(e.target.value))}
                className="w-full lab-slider"
              />
            </div>
          </div>
        </div>

        {/* Right: Preprocessing Scaler & Random Seed */}
        <div className="lg:col-span-3 space-y-3">
          <div>
            <label htmlFor="scaling-select" className="block text-xs font-medium text-slate-700 mb-1">
              Feature Scaling (Train-Fitted)
            </label>
            <select
              id="scaling-select"
              disabled={isTraining}
              value={config.scaling}
              onChange={(e) => onUpdateConfig({ scaling: e.target.value as ScalingMethod })}
              className="w-full text-xs font-medium text-slate-900 bg-slate-50 border border-slate-300 rounded px-2.5 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="standard">Z-Score Standardization (μ=0, σ=1)</option>
              <option value="minmax">Min-Max Scaling ([-1, 1])</option>
              <option value="none">None (Raw Feature Units)</option>
            </select>
          </div>

          <div className="flex items-end justify-between gap-3">
            <div className="flex-1">
              <label htmlFor="seed-input" className="block text-xs font-medium text-slate-700 mb-1">
                Split Seed
              </label>
              <input
                id="seed-input"
                type="number"
                disabled={isTraining}
                value={config.seed}
                onChange={(e) =>
                  onUpdateConfig({ seed: Math.max(1, parseInt(e.target.value, 10) || 42) })
                }
                className="w-full text-xs font-mono tabular-nums text-slate-900 bg-slate-50 border border-slate-300 rounded px-2.5 py-1.5"
              />
            </div>
            <div className="text-[11px] font-mono text-slate-500 pb-1.5">
              {dataset.scalerStats[0]
                ? `μ₀=${dataset.scalerStats[0].mean.toFixed(2)}, σ₀=${dataset.scalerStats[0].std.toFixed(2)}`
                : ''}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
