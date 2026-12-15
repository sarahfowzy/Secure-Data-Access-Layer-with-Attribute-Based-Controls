export type TaskType = 'classification' | 'regression';

export type DatasetPresetId =
  | 'spiral'
  | 'moons'
  | 'tabular_risk'
  | 'sine_regression'
  | 'custom_csv';

export type ScalingMethod = 'standard' | 'minmax' | 'none';

export type ActivationType = 'relu' | 'tanh' | 'leaky_relu';

export type ExperimentStrategy =
  | 'baseline'
  | 'dropout'
  | 'l2'
  | 'early_stopping'
  | 'combined'
  | 'custom';

export interface DataSample {
  features: number[];
  target: number; // 0 or 1 for binary classification; continuous float for regression
  rawFeatures?: number[];
}

export interface DatasetSplitConfig {
  presetId: DatasetPresetId;
  sampleCount: number;
  noiseLevel: number; // 0.0 to 0.5
  trainRatio: number; // e.g., 0.6
  valRatio: number; // e.g., 0.2
  testRatio: number; // e.g., 0.2
  scaling: ScalingMethod;
  seed: number;
}

export interface FeatureStat {
  name: string;
  mean: number;
  std: number;
  min: number;
  max: number;
}

export interface PreparedDataset {
  id: DatasetPresetId;
  name: string;
  description: string;
  taskType: TaskType;
  featureNames: string[];
  targetName: string;
  train: DataSample[];
  val: DataSample[];
  test: DataSample[];
  scalerStats: FeatureStat[];
  scalingApplied: ScalingMethod;
  positiveRate?: {
    train: number;
    val: number;
    test: number;
  };
  /** Bounds in scaled feature space for 2D grid visualization (features 0 & 1) */
  plotBounds: {
    xMin: number;
    xMax: number;
    yMin: number;
    yMax: number;
  };
}

export interface ModelConfig {
  id: string;
  name: string;
  strategy: ExperimentStrategy;
  color: string;
  hiddenLayers: number[];
  activation: ActivationType;
  learningRate: number;
  epochs: number;
  batchSize: number;
  dropoutRate: number; // 0 to 0.7
  l2Lambda: number; // 0 to 0.1
  earlyStopping: boolean;
  patience: number;
  minDelta: number;
  seed: number;
}

export interface EpochRecord {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainMetric: number; // Accuracy [0..1] for classification, R^2 for regression
  valMetric: number;
  weightL2Norm: number;
  generalizationGap: number; // valLoss - trainLoss
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface TestEvaluation {
  testLoss: number;
  testMetric: number; // Accuracy or R^2
  secondaryMetric: number; // F1 for classification, MAE for regression
  generalizationGap: number; // testLoss - finalTrainLoss
  metricGap: number; // finalTrainMetric - testMetric
  weightL2Norm: number;
  confusionMatrix?: ConfusionMatrix;
  predictions: { actual: number; predicted: number; probability?: number }[];
  diagnosis: 'well_generalized' | 'mild_overfit' | 'severe_overfit' | 'underfit';
}

export interface TrainedExperiment {
  config: ModelConfig;
  status: 'idle' | 'training' | 'completed';
  history: EpochRecord[];
  bestEpoch: number; // 1-indexed epoch where best val loss occurred
  stoppedEpoch: number; // Total epochs executed
  restoredBestWeights: boolean;
  weightHistogram: { binLabel: string; count: number; min: number; max: number }[];
  layerNorms: { layer: string; l2Norm: number; meanAbs: number; zeroFraction: number }[];
  testEval: TestEvaluation | null;
  /** Lightweight serialized weights for live boundary/curve inference */
  weightsSnapshot: SerializedNetwork | null;
  durationMs: number;
}

export interface SerializedLayer {
  inDim: number;
  outDim: number;
  weights: Float64Array; // row-major [inDim * outDim]
  biases: Float64Array; // [outDim]
}

export interface SerializedNetwork {
  inputDim: number;
  hiddenLayers: number[];
  activation: ActivationType;
  taskType: TaskType;
  layers: SerializedLayer[];
}
