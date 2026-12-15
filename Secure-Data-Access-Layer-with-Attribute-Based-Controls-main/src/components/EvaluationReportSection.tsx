import React, { useMemo, useState } from 'react';
import { Copy, Download } from 'lucide-react';
import { generateValidationReport } from '../ml/reportGenerator';
import { PreparedDataset, TestEvaluation, TrainedExperiment } from '../ml/types';

interface EvaluationReportSectionProps {
  dataset: PreparedDataset;
  experiments: TrainedExperiment[];
}

function renderDiagnosisBadge(diagnosis: TestEvaluation['diagnosis']) {
  if (diagnosis === 'well_generalized') {
    return <span className="font-mono text-xs font-medium text-emerald-700">● Well-Generalized</span>;
  }
  if (diagnosis === 'mild_overfit') {
    return <span className="font-mono text-xs font-medium text-amber-700">▲ Mild Overfit</span>;
  }
  if (diagnosis === 'severe_overfit') {
    return <span className="font-mono text-xs font-medium text-rose-700">✖ Severe Overfit</span>;
  }
  return <span className="font-mono text-xs font-medium text-slate-600">◆ Underfit</span>;
}

export const EvaluationReportSection: React.FC<EvaluationReportSectionProps> = ({
  dataset,
  experiments,
}) => {
  const completed = useMemo(
    () => experiments.filter((e) => e.status === 'completed' && e.testEval !== null),
    [experiments]
  );

  const [inspectedId, setInspectedId] = useState<string>('combined');
  const [copied, setCopied] = useState(false);

  const inspectedModel =
    completed.find((e) => e.config.id === inspectedId) ||
    completed[completed.length - 1] ||
    null;

  const report = useMemo(
    () => generateValidationReport(dataset, experiments),
    [dataset, experiments]
  );

  const metricLabel = dataset.taskType === 'classification' ? 'Accuracy' : 'R²';
  const secondaryLabel = dataset.taskType === 'classification' ? 'F1 Score' : 'MAE';
  const lossLabel = dataset.taskType === 'classification' ? 'BCE Loss' : 'MSE Loss';

  // Find lowest test loss for best-row highlighting
  const bestTestLoss = useMemo(() => {
    if (completed.length === 0) return Infinity;
    return Math.min(...completed.map((e) => e.testEval!.testLoss));
  }, [completed]);

  const handleCopyMarkdown = async () => {
    await navigator.clipboard.writeText(report.markdown);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadMarkdown = () => {
    const blob = new Blob([report.markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `validation-report-${dataset.id}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadJson = () => {
    const payload = {
      generatedAt: new Date().toISOString(),
      dataset: {
        id: dataset.id,
        name: dataset.name,
        taskType: dataset.taskType,
        trainSize: dataset.train.length,
        valSize: dataset.val.length,
        testSize: dataset.test.length,
        scaling: dataset.scalingApplied,
      },
      experiments: completed.map((e) => ({
        id: e.config.id,
        name: e.config.name,
        strategy: e.config.strategy,
        hyperparameters: {
          hiddenLayers: e.config.hiddenLayers,
          activation: e.config.activation,
          learningRate: e.config.learningRate,
          dropoutRate: e.config.dropoutRate,
          l2Lambda: e.config.l2Lambda,
          earlyStopping: e.config.earlyStopping,
          patience: e.config.patience,
        },
        bestEpoch: e.bestEpoch,
        stoppedEpoch: e.stoppedEpoch,
        restoredBestWeights: e.restoredBestWeights,
        testEvaluation: e.testEval,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `validation-metrics-${dataset.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const formatPrimaryMetric = (val: number) =>
    dataset.taskType === 'classification' ? `${(val * 100).toFixed(1)}%` : val.toFixed(3);

  return (
    <div className="space-y-6">
      {/* 03. Held-Out Test Set Evaluation Table */}
      <section id="evaluation" className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              03. Held-Out Test Set Evaluation Matrix
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Unseen test partition ({dataset.test.length} samples) evaluated once after training & checkpoint restoration
            </p>
          </div>
          {completed.length > 0 && (
            <div className="text-xs font-mono tabular-nums text-slate-600">
              Lowest Test {lossLabel}:{' '}
              <strong className="text-slate-900">{bestTestLoss.toFixed(4)}</strong>
            </div>
          )}
        </div>

        {completed.length === 0 ? (
          <div className="py-12 text-center text-sm text-slate-500">
            Run the experiment suite to evaluate baseline and regularized models on the held-out test set.
          </div>
        ) : (
          <div className="overflow-x-auto mt-3">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] font-medium text-slate-500">
                  <th className="py-2.5 pr-4">Model Variant</th>
                  <th className="py-2.5 px-3 text-right">Train Loss</th>
                  <th className="py-2.5 px-3 text-right">Val Loss</th>
                  <th className="py-2.5 px-3 text-right">Test {lossLabel}</th>
                  <th className="py-2.5 px-3 text-right">Test {metricLabel}</th>
                  <th className="py-2.5 px-3 text-right">Test {secondaryLabel}</th>
                  <th className="py-2.5 px-3 text-right">Gen. Gap</th>
                  <th className="py-2.5 px-3 text-right">‖W‖₂</th>
                  <th className="py-2.5 px-3 text-right">Best / Stop</th>
                  <th className="py-2.5 pl-4">Diagnosis</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {completed.map((exp) => {
                  const ev = exp.testEval!;
                  const last = exp.history[exp.history.length - 1];
                  const isBest = Math.abs(ev.testLoss - bestTestLoss) < 1e-6;
                  return (
                    <tr
                      key={exp.config.id}
                      onClick={() => setInspectedId(exp.config.id)}
                      className={`cursor-pointer transition-colors ${
                        inspectedModel?.config.id === exp.config.id
                          ? 'bg-blue-50/50'
                          : 'hover:bg-slate-50'
                      }`}
                    >
                      <td className="py-3 pr-4 font-medium text-slate-900 whitespace-nowrap">
                        <span className="inline-flex items-center gap-2">
                          <span
                            className="w-2.5 h-2.5 rounded-xs shrink-0"
                            style={{ backgroundColor: exp.config.color }}
                          />
                          <span>{exp.config.name}</span>
                          {isBest && (
                            <span className="font-mono text-[11px] text-emerald-700 font-semibold">
                              ★ Best
                            </span>
                          )}
                        </span>
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-600">
                        {last.trainLoss.toFixed(4)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-600">
                        {last.valLoss.toFixed(4)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                        {ev.testLoss.toFixed(4)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                        {formatPrimaryMetric(ev.testMetric)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                        {ev.secondaryMetric.toFixed(3)}
                      </td>
                      <td
                        className={`py-3 px-3 text-right font-mono tabular-nums ${
                          ev.generalizationGap > 0.15
                            ? 'text-rose-700 font-medium'
                            : 'text-slate-700'
                        }`}
                      >
                        {ev.generalizationGap >= 0 ? '+' : ''}
                        {ev.generalizationGap.toFixed(4)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                        {ev.weightL2Norm.toFixed(2)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-600">
                        {exp.bestEpoch}/{exp.stoppedEpoch}
                      </td>
                      <td className="py-3 pl-4 whitespace-nowrap">
                        {renderDiagnosisBadge(ev.diagnosis)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {/* Test-Set Error Inspection (Confusion Matrix or Residual Summary) */}
        {inspectedModel?.testEval && (
          <div className="mt-5 pt-4 border-t border-slate-200 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-5">
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-xs font-semibold text-slate-800">
                  Test Error Diagnostics: {inspectedModel.config.name}
                </h3>
                <select
                  value={inspectedModel.config.id}
                  onChange={(e) => setInspectedId(e.target.value)}
                  aria-label="Inspect model test diagnostics"
                  className="text-xs bg-slate-50 border border-slate-300 rounded px-2 py-1"
                >
                  {completed.map((c) => (
                    <option key={c.config.id} value={c.config.id}>
                      {c.config.name}
                    </option>
                  ))}
                </select>
              </div>

              {dataset.taskType === 'classification' && inspectedModel.testEval.confusionMatrix ? (
                <div className="grid grid-cols-3 gap-1.5 text-center text-xs mt-2">
                  <div />
                  <div className="py-1 font-mono text-[11px] text-slate-500">Pred 0</div>
                  <div className="py-1 font-mono text-[11px] text-slate-500">Pred 1</div>

                  <div className="py-3 font-mono text-[11px] text-slate-500 flex items-center justify-end pr-2">
                    Actual 0
                  </div>
                  <div className="py-3 bg-emerald-50 border border-emerald-200 rounded font-mono tabular-nums">
                    <div className="text-base font-semibold text-emerald-900">
                      {inspectedModel.testEval.confusionMatrix.tn}
                    </div>
                    <div className="text-[10px] text-emerald-700">True Neg</div>
                  </div>
                  <div className="py-3 bg-rose-50 border border-rose-200 rounded font-mono tabular-nums">
                    <div className="text-base font-semibold text-rose-900">
                      {inspectedModel.testEval.confusionMatrix.fp}
                    </div>
                    <div className="text-[10px] text-rose-700">False Pos</div>
                  </div>

                  <div className="py-3 font-mono text-[11px] text-slate-500 flex items-center justify-end pr-2">
                    Actual 1
                  </div>
                  <div className="py-3 bg-rose-50 border border-rose-200 rounded font-mono tabular-nums">
                    <div className="text-base font-semibold text-rose-900">
                      {inspectedModel.testEval.confusionMatrix.fn}
                    </div>
                    <div className="text-[10px] text-rose-700">False Neg</div>
                  </div>
                  <div className="py-3 bg-emerald-50 border border-emerald-200 rounded font-mono tabular-nums">
                    <div className="text-base font-semibold text-emerald-900">
                      {inspectedModel.testEval.confusionMatrix.tp}
                    </div>
                    <div className="text-[10px] text-emerald-700">True Pos</div>
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-3 mt-2">
                  <div className="p-3 bg-slate-50 border border-slate-200 rounded">
                    <div className="text-[11px] text-slate-500">Test R² Score</div>
                    <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                      {inspectedModel.testEval.testMetric.toFixed(3)}
                    </div>
                  </div>
                  <div className="p-3 bg-slate-50 border border-slate-200 rounded">
                    <div className="text-[11px] text-slate-500">Mean Absolute Error</div>
                    <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                      {inspectedModel.testEval.secondaryMetric.toFixed(4)}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Layer-by-layer norm breakdown */}
            <div className="lg:col-span-7">
              <div className="text-xs font-semibold text-slate-800 mb-2">
                Layer-Wise Weight Statistics ({inspectedModel.config.name})
              </div>
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-[11px] text-slate-500">
                    <th className="py-1.5 text-left font-medium">Layer</th>
                    <th className="py-1.5 text-right font-medium">L2 Norm</th>
                    <th className="py-1.5 text-right font-medium">Mean |W|</th>
                    <th className="py-1.5 text-right font-medium">Near-Zero (|W|&lt;0.02)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {inspectedModel.layerNorms.map((ln) => (
                    <tr key={ln.layer}>
                      <td className="py-2 font-sans font-medium text-slate-800">{ln.layer}</td>
                      <td className="py-2 text-right text-slate-700">{ln.l2Norm.toFixed(3)}</td>
                      <td className="py-2 text-right text-slate-700">{ln.meanAbs.toFixed(4)}</td>
                      <td className="py-2 text-right text-slate-700">
                        {(ln.zeroFraction * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* 04. Executive Validation Report */}
      <section id="report" className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              04. Validation & Regularization Findings Report
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">{report.headline}</p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleCopyMarkdown}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-300 rounded hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
            >
              <Copy className="w-3.5 h-3.5" />
              {copied ? 'Copied Markdown' : 'Copy Report'}
            </button>
            <button
              type="button"
              onClick={handleDownloadMarkdown}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-300 rounded hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Export .md
            </button>
            <button
              type="button"
              onClick={handleDownloadJson}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 rounded hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Export JSON
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mt-4 text-xs leading-relaxed text-slate-700">
          <div className="space-y-3">
            <div>
              <h3 className="text-xs font-semibold text-slate-900 mb-1">
                Dataset & Leak-Free Protocol
              </h3>
              <p>{report.datasetSummary}</p>
            </div>
            <div>
              <h3 className="text-xs font-semibold text-slate-900 mb-1">
                Baseline Overfitting Diagnosis
              </h3>
              <p>{report.baselineDiagnosis}</p>
            </div>
            <div>
              <h3 className="text-xs font-semibold text-slate-900 mb-1">
                Deployment Recommendation
              </h3>
              <p>{report.recommendation}</p>
            </div>
          </div>

          <div className="space-y-3">
            <div>
              <h3 className="text-xs font-semibold text-slate-900 mb-1">
                Best Generalizing Model
              </h3>
              <p>{report.bestModelSummary}</p>
            </div>
            {report.regularizationEffects.length > 0 && (
              <div>
                <h3 className="text-xs font-semibold text-slate-900 mb-1">
                  Technique-by-Technique Impact
                </h3>
                <ul className="space-y-1.5 list-disc pl-4">
                  {report.regularizationEffects.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
