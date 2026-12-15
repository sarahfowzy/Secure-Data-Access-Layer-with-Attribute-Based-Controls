import { PreparedDataset, TrainedExperiment } from './types';

export interface ValidationReportSummary {
  headline: string;
  datasetSummary: string;
  baselineDiagnosis: string;
  bestModelSummary: string;
  regularizationEffects: string[];
  recommendation: string;
  markdown: string;
}

export function generateValidationReport(
  dataset: PreparedDataset,
  experiments: TrainedExperiment[]
): ValidationReportSummary {
  const completed = experiments.filter((e) => e.status === 'completed' && e.testEval !== null);
  const metricLabel = dataset.taskType === 'classification' ? 'Accuracy' : 'R²';
  const lossLabel = dataset.taskType === 'classification' ? 'Binary Cross-Entropy' : 'MSE';

  const totalN = dataset.train.length + dataset.val.length + dataset.test.length;
  const splitStr = `${dataset.train.length} train / ${dataset.val.length} val / ${dataset.test.length} test`;
  const scalerDesc =
    dataset.scalingApplied === 'standard'
      ? 'Z-score standardization fitted exclusively on the training partition'
      : dataset.scalingApplied === 'minmax'
      ? 'Min-Max scaling to [-1, 1] fitted exclusively on the training partition'
      : 'unscaled raw feature values';

  const datasetSummary = `${dataset.name} (${totalN} total observations, ${dataset.featureNames.length} features, ${dataset.taskType} task) was partitioned into ${splitStr} with ${scalerDesc} to prevent data leakage.`;

  if (completed.length === 0) {
    return {
      headline: 'Run the validation suite to generate empirical findings.',
      datasetSummary,
      baselineDiagnosis: 'Pending baseline training run.',
      bestModelSummary: 'Pending regularized model evaluations.',
      regularizationEffects: [],
      recommendation: 'Execute the full experiment suite to compare baseline and regularized generalization.',
      markdown: `# Model Validation Report\n\n${datasetSummary}\n\nNo completed experiments recorded yet.`,
    };
  }

  const baseline = completed.find((e) => e.config.strategy === 'baseline') || completed[0];
  const sortedByTestLoss = [...completed].sort(
    (a, b) => (a.testEval?.testLoss ?? Infinity) - (b.testEval?.testLoss ?? Infinity)
  );
  const best = sortedByTestLoss[0];

  const baseLast = baseline.history[baseline.history.length - 1];
  const baseBestEpoch = baseline.bestEpoch;
  const baseEval = baseline.testEval!;
  const bestEval = best.testEval!;

  const formatPct = (v: number) => `${(v * 100).toFixed(1)}%`;
  const formatMetric = (v: number) =>
    dataset.taskType === 'classification' ? formatPct(v) : v.toFixed(3);

  const baselineDiagnosis =
    baseEval.diagnosis === 'severe_overfit' || baseEval.diagnosis === 'mild_overfit'
      ? `${baseline.config.name} achieved ${formatMetric(baseLast.trainMetric)} training ${metricLabel} (${baseLast.trainLoss.toFixed(3)} loss) but degraded on unseen data with ${bestOrBaseLoss(baseEval.testLoss)} test ${lossLabel} and a generalization gap of +${baseEval.generalizationGap.toFixed(3)}. Validation loss reached its minimum at epoch ${baseBestEpoch} before diverging upward.`
      : `${baseline.config.name} converged to ${baseEval.testLoss.toFixed(3)} test ${lossLabel} (${formatMetric(baseEval.testMetric)} ${metricLabel}) with a generalization gap of ${baseEval.generalizationGap >= 0 ? '+' : ''}${baseEval.generalizationGap.toFixed(3)}.`;

  const lossReductionPct =
    baseEval.testLoss > 0
      ? ((baseEval.testLoss - bestEval.testLoss) / baseEval.testLoss) * 100
      : 0;

  const bestModelSummary =
    best.config.id === baseline.config.id
      ? `${best.config.name} recorded the lowest held-out test loss (${bestEval.testLoss.toFixed(3)}) and ${formatMetric(bestEval.testMetric)} test ${metricLabel}. Increasing dataset noise or network capacity can reveal stronger regularization benefits.`
      : `${best.config.name} achieved the strongest test-set generalization, lowering held-out ${lossLabel} from ${baseEval.testLoss.toFixed(3)} to ${bestEval.testLoss.toFixed(3)} (${lossReductionPct >= 0 ? `-${lossReductionPct.toFixed(1)}%` : `+${Math.abs(lossReductionPct).toFixed(1)}%`}) and reaching ${formatMetric(bestEval.testMetric)} test ${metricLabel}.`;

  const regularizationEffects: string[] = [];

  for (const exp of completed) {
    if (exp.config.id === baseline.config.id) continue;
    const ev = exp.testEval!;
    const gapDelta = baseEval.generalizationGap - ev.generalizationGap;
    const normDeltaPct =
      baseEval.weightL2Norm > 0
        ? ((baseEval.weightL2Norm - ev.weightL2Norm) / baseEval.weightL2Norm) * 100
        : 0;

    if (exp.config.strategy === 'dropout') {
      regularizationEffects.push(
        `${exp.config.name}: Reduced generalization gap by ${gapDelta >= 0 ? gapDelta.toFixed(3) : `-${Math.abs(gapDelta).toFixed(3)}`} and achieved ${formatMetric(ev.testMetric)} test ${metricLabel} (test loss ${ev.testLoss.toFixed(3)}) by preventing co-adaptation across hidden activations.`
      );
    } else if (exp.config.strategy === 'l2') {
      regularizationEffects.push(
        `${exp.config.name}: Compressed total weight L2 norm by ${normDeltaPct.toFixed(1)}% (${baseEval.weightL2Norm.toFixed(2)} → ${ev.weightL2Norm.toFixed(2)}), yielding ${ev.testLoss.toFixed(3)} test loss and ${formatMetric(ev.testMetric)} test ${metricLabel}.`
      );
    } else if (exp.config.strategy === 'early_stopping') {
      regularizationEffects.push(
        `${exp.config.name}: Halted training at epoch ${exp.stoppedEpoch} and restored weights from optimal validation checkpoint (epoch ${exp.bestEpoch}), avoiding post-peak memorization with ${ev.testLoss.toFixed(3)} test loss.`
      );
    } else {
      regularizationEffects.push(
        `${exp.config.name}: Delivered ${ev.testLoss.toFixed(3)} test loss (${formatMetric(ev.testMetric)} ${metricLabel}) with weight norm ${ev.weightL2Norm.toFixed(2)} and gap ${ev.generalizationGap >= 0 ? '+' : ''}${ev.generalizationGap.toFixed(3)}.`
      );
    }
  }

  const recommendation =
    best.config.strategy === 'combined'
      ? `Deploy the combined regularization profile (${best.config.name}) for production inference: combining moderate stochastic dropout with L2 weight decay and validation-monitored early stopping yields the lowest generalization error without sacrificing expressive capacity.`
      : `Promote ${best.config.name} as the production candidate for this data regime, and consider pairing it with validation early stopping (patience ${best.config.patience}) to lock in peak generalization automatically.`;

  const tableRows = completed
    .map((exp) => {
      const ev = exp.testEval!;
      const last = exp.history[exp.history.length - 1];
      return `| ${exp.config.name} | ${last.trainLoss.toFixed(4)} | ${last.valLoss.toFixed(4)} | ${ev.testLoss.toFixed(4)} | ${formatMetric(ev.testMetric)} | ${ev.generalizationGap.toFixed(4)} | ${ev.weightL2Norm.toFixed(2)} | ${exp.bestEpoch}/${exp.stoppedEpoch} |`;
    })
    .join('\n');

  const markdown = `# Model Validation & Regularization Experiment Report

## 1. Dataset & Preprocessing Protocol
${datasetSummary}

## 2. Baseline Overfitting Diagnosis
${baselineDiagnosis}

## 3. Comparative Test Set Results
| Model Variant | Train Loss | Val Loss | Test Loss | Test ${metricLabel} | Gen. Gap | Weight L2 | Best/Stop Epoch |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
${tableRows}

## 4. Regularization Findings
- **Top Performing Variant**: ${bestModelSummary}
${regularizationEffects.map((line) => `- ${line}`).join('\n')}

## 5. Production Recommendation
${recommendation}
`;

  return {
    headline: `${best.config.name} achieves best test generalization (${bestEval.testLoss.toFixed(3)} ${lossLabel}, ${formatMetric(bestEval.testMetric)} ${metricLabel}).`,
    datasetSummary,
    baselineDiagnosis,
    bestModelSummary,
    regularizationEffects,
    recommendation,
    markdown,
  };
}

function bestOrBaseLoss(val: number): string {
  return val.toFixed(3);
}
