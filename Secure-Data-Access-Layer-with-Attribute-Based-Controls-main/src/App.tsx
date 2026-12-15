import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { DatasetSplitPanel } from './components/DatasetSplitPanel';
import { DecisionBoundaryCanvas } from './components/DecisionBoundaryCanvas';
import { EvaluationReportSection } from './components/EvaluationReportSection';
import { ExperimentWorkbench } from './components/ExperimentWorkbench';
import { LearningCurvesChart } from './components/LearningCurvesChart';
import { WeightDistributionChart } from './components/WeightDistributionChart';
import { CustomCsvData, DATASET_PRESETS, prepareDataset } from './ml/datasets';
import { DEFAULT_EXPERIMENT_SUITE, runTrainingExperiment } from './ml/neuralNet';
import {
  ActivationType,
  DatasetSplitConfig,
  ModelConfig,
  TrainedExperiment,
} from './ml/types';

function createInitialExperimentState(configs: ModelConfig[]): TrainedExperiment[] {
  return configs.map((config) => ({
    config,
    status: 'idle',
    history: [],
    bestEpoch: 1,
    stoppedEpoch: 0,
    restoredBestWeights: false,
    weightHistogram: [],
    layerNorms: [],
    testEval: null,
    weightsSnapshot: null,
    durationMs: 0,
  }));
}

export default function App() {
  const [splitConfig, setSplitConfig] = useState<DatasetSplitConfig>({
    presetId: 'spiral',
    sampleCount: DATASET_PRESETS[0].defaultSamples,
    noiseLevel: DATASET_PRESETS[0].defaultNoise,
    trainRatio: 0.6,
    valRatio: 0.2,
    testRatio: 0.2,
    scaling: 'standard',
    seed: 42,
  });

  const [customCsv, setCustomCsv] = useState<CustomCsvData | null>(null);

  const [sharedArch, setSharedArch] = useState<{
    hiddenLayers: number[];
    activation: ActivationType;
    learningRate: number;
    epochs: number;
    batchSize: number;
  }>({
    hiddenLayers: [48, 48, 24],
    activation: 'relu',
    learningRate: 0.012,
    epochs: 150,
    batchSize: 32,
  });

  const [customReg, setCustomReg] = useState({
    dropoutRate: 0.2,
    l2Lambda: 0.0015,
    earlyStopping: true,
    patience: 20,
  });

  const dataset = useMemo(
    () => prepareDataset(splitConfig, customCsv),
    [splitConfig, customCsv]
  );

  const [experiments, setExperiments] = useState<TrainedExperiment[]>(() =>
    createInitialExperimentState(DEFAULT_EXPERIMENT_SUITE)
  );
  const [visibleIds, setVisibleIds] = useState<Set<string>>(
    () => new Set(DEFAULT_EXPERIMENT_SUITE.map((c) => c.id))
  );
  const [leftModelId, setLeftModelId] = useState<string>('baseline');
  const [rightModelId, setRightModelId] = useState<string>('combined');
  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [activeTrainingId, setActiveTrainingId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const hasAutoRunRef = useRef(false);

  const buildConfigsWithSharedArch = useCallback((): ModelConfig[] => {
    return DEFAULT_EXPERIMENT_SUITE.map((base) => ({
      ...base,
      hiddenLayers: [...sharedArch.hiddenLayers],
      activation: sharedArch.activation,
      learningRate: sharedArch.learningRate,
      epochs: sharedArch.epochs,
      batchSize: sharedArch.batchSize,
      seed: splitConfig.seed,
    }));
  }, [sharedArch, splitConfig.seed]);

  const runSuite = useCallback(
    async (targetDataset = dataset) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const configs = buildConfigsWithSharedArch();
      setExperiments(createInitialExperimentState(configs));
      setVisibleIds(new Set(configs.map((c) => c.id)));
      setIsTraining(true);

      try {
        for (const cfg of configs) {
          if (controller.signal.aborted) break;
          setActiveTrainingId(cfg.id);
          await runTrainingExperiment(
            cfg,
            targetDataset,
            (partial) => {
              setExperiments((prev) =>
                prev.map((item) => (item.config.id === cfg.id ? partial : item))
              );
            },
            controller.signal
          );
        }
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          console.error('Training suite error:', err);
        }
      } finally {
        if (abortRef.current === controller) {
          setIsTraining(false);
          setActiveTrainingId(null);
        }
      }
    },
    [buildConfigsWithSharedArch, dataset]
  );

  // Auto-run initial validation suite once on first mount so user sees real live curves immediately
  useEffect(() => {
    if (!hasAutoRunRef.current) {
      hasAutoRunRef.current = true;
      void runSuite(dataset);
    }
    return () => {
      abortRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleUpdateSplitConfig = (next: Partial<DatasetSplitConfig>) => {
    abortRef.current?.abort();
    setIsTraining(false);
    setActiveTrainingId(null);
    setSplitConfig((prev) => ({ ...prev, ...next }));
    setExperiments(createInitialExperimentState(buildConfigsWithSharedArch()));
  };

  const handleRunSingleModel = async (baseConfig: ModelConfig) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const mergedConfig: ModelConfig = {
      ...baseConfig,
      hiddenLayers: [...sharedArch.hiddenLayers],
      activation: sharedArch.activation,
      learningRate: sharedArch.learningRate,
      epochs: sharedArch.epochs,
      batchSize: sharedArch.batchSize,
      seed: splitConfig.seed,
    };

    setIsTraining(true);
    setActiveTrainingId(mergedConfig.id);
    setVisibleIds((prev) => new Set(prev).add(mergedConfig.id));

    try {
      await runTrainingExperiment(
        mergedConfig,
        dataset,
        (partial) => {
          setExperiments((prev) => {
            const exists = prev.some((e) => e.config.id === mergedConfig.id);
            if (exists) {
              return prev.map((e) => (e.config.id === mergedConfig.id ? partial : e));
            }
            return [...prev, partial];
          });
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        console.error('Single model run failed:', err);
      }
    } finally {
      if (abortRef.current === controller) {
        setIsTraining(false);
        setActiveTrainingId(null);
      }
    }
  };

  const handleRunCustomVariant = async () => {
    const customConfig: ModelConfig = {
      id: 'custom',
      name: `Custom (p=${customReg.dropoutRate.toFixed(2)}, λ=${customReg.l2Lambda.toFixed(3)}${
        customReg.earlyStopping ? ', ES' : ''
      })`,
      strategy: 'custom',
      color: '#0891B2',
      hiddenLayers: [...sharedArch.hiddenLayers],
      activation: sharedArch.activation,
      learningRate: sharedArch.learningRate,
      epochs: sharedArch.epochs,
      batchSize: sharedArch.batchSize,
      dropoutRate: customReg.dropoutRate,
      l2Lambda: customReg.l2Lambda,
      earlyStopping: customReg.earlyStopping,
      patience: customReg.patience,
      minDelta: 0.002,
      seed: splitConfig.seed,
    };

    await handleRunSingleModel(customConfig);
    setRightModelId('custom');
  };

  const handleAbort = () => {
    abortRef.current?.abort();
    setIsTraining(false);
    setActiveTrainingId(null);
  };

  const handleReset = () => {
    abortRef.current?.abort();
    setIsTraining(false);
    setActiveTrainingId(null);
    const configs = buildConfigsWithSharedArch();
    setExperiments(createInitialExperimentState(configs));
    setVisibleIds(new Set(configs.map((c) => c.id)));
  };

  const handleToggleVisible = (id: string) => {
    setVisibleIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  // Summary KPIs derived from completed runs
  const completed = experiments.filter((e) => e.status === 'completed' && e.testEval);
  const baselineExp = completed.find((e) => e.config.strategy === 'baseline');
  const bestRegExp = completed
    .filter((e) => e.config.strategy !== 'baseline')
    .sort((a, b) => (a.testEval?.testLoss ?? Infinity) - (b.testEval?.testLoss ?? Infinity))[0];

  const metricName = dataset.taskType === 'classification' ? 'Test Acc' : 'Test R²';
  const formatMetric = (v: number) =>
    dataset.taskType === 'classification' ? `${(v * 100).toFixed(1)}%` : v.toFixed(3);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Strictly 3-Zone Top Bar */}
      <header className="bg-white border-b border-slate-200 px-6 py-3.5">
        <div className="max-w-[1440px] mx-auto flex items-center justify-between gap-8">
          <a
            href="#dataset"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Regularization Lab
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a
              href="#dataset"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Dataset
            </a>
            <a
              href="#experiments"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Learning Curves
            </a>
            <a
              href="#boundaries"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Decision Surface
            </a>
            <a
              href="#evaluation"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Evaluation
            </a>
            <a
              href="#report"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Report
            </a>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={() => (isTraining ? handleAbort() : void runSuite(dataset))}
              className={`px-4 py-2 text-xs font-semibold rounded transition-colors whitespace-nowrap shrink-0 ${
                isTraining
                  ? 'bg-rose-600 text-white hover:bg-rose-700'
                  : 'bg-slate-900 text-white hover:bg-slate-800'
              }`}
            >
              {isTraining ? 'Stop Suite' : 'Run Validation Suite'}
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
        {/* Clean Editorial Intro + 4-Column Quantitative Summary Strip */}
        <section className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="max-w-3xl">
              <h1 className="text-2xl md:text-3xl font-bold tracking-tight text-slate-900 text-balance">
                Neural Network Validation & Regularization Workbench
              </h1>
              <p className="text-sm text-slate-600 mt-1">
                Diagnose overfitting via train/validation divergence and benchmark Dropout, L2 Weight Decay, and Early Stopping on a held-out test split.
              </p>
            </div>
            <div className="text-xs font-mono tabular-nums text-slate-500">
              {isTraining
                ? `Executing ${activeTrainingId ?? 'suite'}...`
                : `${completed.length} of ${experiments.length} models evaluated`}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-xs text-slate-500">Baseline Held-Out Loss</div>
              <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                {baselineExp?.testEval ? baselineExp.testEval.testLoss.toFixed(4) : '—'}
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-500 mt-1">
                {baselineExp?.testEval
                  ? `${metricName}: ${formatMetric(baselineExp.testEval.testMetric)} · Gap ${
                      baselineExp.testEval.generalizationGap >= 0 ? '+' : ''
                    }${baselineExp.testEval.generalizationGap.toFixed(3)}`
                  : 'Pending baseline run'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-xs text-slate-500">Best Regularized Loss</div>
              <div className="text-2xl font-mono font-semibold tabular-nums text-emerald-700 mt-1">
                {bestRegExp?.testEval ? bestRegExp.testEval.testLoss.toFixed(4) : '—'}
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-600 mt-1 truncate">
                {bestRegExp?.testEval
                  ? `${bestRegExp.config.name} · ${metricName}: ${formatMetric(
                      bestRegExp.testEval.testMetric
                    )}`
                  : 'Pending regularized runs'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-xs text-slate-500">Test Loss Improvement</div>
              <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                {baselineExp?.testEval && bestRegExp?.testEval
                  ? `${(
                      ((baselineExp.testEval.testLoss - bestRegExp.testEval.testLoss) /
                        Math.max(1e-6, baselineExp.testEval.testLoss)) *
                      100
                    ).toFixed(1)}%`
                  : '—'}
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-500 mt-1">
                {baselineExp?.testEval && bestRegExp?.testEval
                  ? `‖W‖₂: ${baselineExp.testEval.weightL2Norm.toFixed(1)} → ${bestRegExp.testEval.weightL2Norm.toFixed(1)}`
                  : 'Relative to unregularized baseline'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-xs text-slate-500">Active Split Partition</div>
              <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                {dataset.train.length} / {dataset.val.length} / {dataset.test.length}
              </div>
              <div className="text-xs font-mono text-slate-500 mt-1 truncate">
                {dataset.name} · {dataset.scalingApplied}
              </div>
            </div>
          </div>
        </section>

        {/* 01. Dataset & Split Panel */}
        <DatasetSplitPanel
          config={splitConfig}
          dataset={dataset}
          customCsv={customCsv}
          isTraining={isTraining}
          onUpdateConfig={handleUpdateSplitConfig}
          onUploadCustomCsv={setCustomCsv}
        />

        {/* 02. Asymmetric Experiment Split Console */}
        <section
          id="experiments"
          className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start"
        >
          <div className="xl:col-span-4">
            <ExperimentWorkbench
              sharedArch={sharedArch}
              customReg={customReg}
              experiments={experiments}
              isTraining={isTraining}
              activeTrainingId={activeTrainingId}
              onUpdateArch={(next) => setSharedArch((prev) => ({ ...prev, ...next }))}
              onUpdateCustomReg={(next) => setCustomReg((prev) => ({ ...prev, ...next }))}
              onRunAllSuite={() => void runSuite(dataset)}
              onRunSingleModel={(cfg) => void handleRunSingleModel(cfg)}
              onRunCustomVariant={() => void handleRunCustomVariant()}
              onAbortTraining={handleAbort}
              onResetExperiments={handleReset}
            />
          </div>

          <div className="xl:col-span-8 space-y-6">
            <LearningCurvesChart
              experiments={experiments}
              taskType={dataset.taskType}
              visibleIds={visibleIds}
              onToggleVisible={handleToggleVisible}
            />

            <div id="boundaries">
              <DecisionBoundaryCanvas
                dataset={dataset}
                experiments={experiments}
                leftModelId={leftModelId}
                rightModelId={rightModelId}
                onChangeLeftModel={setLeftModelId}
                onChangeRightModel={setRightModelId}
              />
            </div>

            <WeightDistributionChart experiments={experiments} />
          </div>
        </section>

        {/* 03 & 04. Test Set Evaluation Matrix + Validation Report */}
        <EvaluationReportSection dataset={dataset} experiments={experiments} />
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12 px-6 py-4">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>Regularization Lab · Client-Side Neural Network Validation Workbench</span>
          <span className="font-mono tabular-nums">
            Train-fitted scaling · Zero test-set leakage
          </span>
        </div>
      </footer>
    </div>
  );
}
