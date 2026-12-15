import { createSeededRng, sampleGaussian } from './datasets';
import {
  ActivationType,
  ConfusionMatrix,
  DataSample,
  EpochRecord,
  ModelConfig,
  PreparedDataset,
  SerializedLayer,
  SerializedNetwork,
  TaskType,
  TestEvaluation,
  TrainedExperiment,
} from './types';

interface LayerState {
  inDim: number;
  outDim: number;
  weights: Float64Array;
  biases: Float64Array;
  mW: Float64Array;
  vW: Float64Array;
  mB: Float64Array;
  vB: Float64Array;
  gradW: Float64Array;
  gradB: Float64Array;
}

function activate(z: number, type: ActivationType): number {
  if (type === 'relu') return z > 0 ? z : 0;
  if (type === 'leaky_relu') return z > 0 ? z : 0.05 * z;
  return Math.tanh(z);
}

function activateDeriv(z: number, a: number, type: ActivationType): number {
  if (type === 'relu') return z > 0 ? 1 : 0;
  if (type === 'leaky_relu') return z > 0 ? 1 : 0.05;
  return 1 - a * a;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function initializeNetwork(
  inputDim: number,
  hiddenLayers: number[],
  activation: ActivationType,
  seed: number
): LayerState[] {
  const rng = createSeededRng(seed);
  const dims = [inputDim, ...hiddenLayers, 1];
  const layers: LayerState[] = [];

  for (let l = 0; l < dims.length - 1; l++) {
    const inDim = dims[l];
    const outDim = dims[l + 1];
    const isOutput = l === dims.length - 2;
    const scale =
      !isOutput && (activation === 'relu' || activation === 'leaky_relu')
        ? Math.sqrt(2 / inDim)
        : Math.sqrt(1 / inDim);

    const weights = new Float64Array(inDim * outDim);
    for (let i = 0; i < weights.length; i++) {
      weights[i] = sampleGaussian(rng, 0, scale);
    }
    const biases = new Float64Array(outDim);

    layers.push({
      inDim,
      outDim,
      weights,
      biases,
      mW: new Float64Array(inDim * outDim),
      vW: new Float64Array(inDim * outDim),
      mB: new Float64Array(outDim),
      vB: new Float64Array(outDim),
      gradW: new Float64Array(inDim * outDim),
      gradB: new Float64Array(outDim),
    });
  }

  return layers;
}

function cloneLayersSnapshot(
  layers: LayerState[],
  inputDim: number,
  hiddenLayers: number[],
  activation: ActivationType,
  taskType: TaskType
): SerializedNetwork {
  return {
    inputDim,
    hiddenLayers: [...hiddenLayers],
    activation,
    taskType,
    layers: layers.map(
      (l): SerializedLayer => ({
        inDim: l.inDim,
        outDim: l.outDim,
        weights: new Float64Array(l.weights),
        biases: new Float64Array(l.biases),
      })
    ),
  };
}

function restoreLayersSnapshot(layers: LayerState[], snapshot: SerializedNetwork): void {
  for (let l = 0; l < layers.length; l++) {
    layers[l].weights.set(snapshot.layers[l].weights);
    layers[l].biases.set(snapshot.layers[l].biases);
  }
}

export function predictSingle(network: SerializedNetwork, features: number[]): number {
  let current = features;
  const numLayers = network.layers.length;

  for (let l = 0; l < numLayers; l++) {
    const layer = network.layers[l];
    const isOutput = l === numLayers - 1;
    const next = new Array<number>(layer.outDim);

    for (let j = 0; j < layer.outDim; j++) {
      let sum = layer.biases[j];
      for (let i = 0; i < layer.inDim; i++) {
        sum += current[i] * layer.weights[i * layer.outDim + j];
      }
      if (isOutput) {
        next[j] = network.taskType === 'classification' ? sigmoid(sum) : sum;
      } else {
        next[j] = activate(sum, network.activation);
      }
    }
    current = next;
  }

  return current[0];
}

function evaluateSplit(
  layers: LayerState[] | SerializedLayer[],
  samples: DataSample[],
  activation: ActivationType,
  taskType: TaskType
): {
  loss: number;
  metric: number;
  secondaryMetric: number;
  predictions: { actual: number; predicted: number; probability?: number }[];
  confusionMatrix?: ConfusionMatrix;
} {
  if (samples.length === 0) {
    return { loss: 0, metric: 0, secondaryMetric: 0, predictions: [] };
  }

  let totalLoss = 0;
  let correct = 0;
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let absErrorSum = 0;
  const predictions: { actual: number; predicted: number; probability?: number }[] = [];

  const numLayers = layers.length;
  // Reusable activation buffers
  const buffers = layers.map((l) => new Float64Array(l.outDim));

  let sumActual = 0;
  for (const s of samples) sumActual += s.target;
  const meanActual = sumActual / samples.length;
  let ssTot = 0;
  let ssRes = 0;

  for (const sample of samples) {
    let inputArr: ArrayLike<number> = sample.features;
    for (let l = 0; l < numLayers; l++) {
      const layer = layers[l];
      const outBuf = buffers[l];
      const isOutput = l === numLayers - 1;

      for (let j = 0; j < layer.outDim; j++) {
        let sum = layer.biases[j];
        const w = layer.weights;
        for (let i = 0; i < layer.inDim; i++) {
          sum += inputArr[i] * w[i * layer.outDim + j];
        }
        if (isOutput) {
          outBuf[j] = taskType === 'classification' ? sigmoid(sum) : sum;
        } else {
          outBuf[j] = activate(sum, activation);
        }
      }
      inputArr = outBuf;
    }

    const out = buffers[numLayers - 1][0];
    if (taskType === 'classification') {
      const clipped = Math.min(1 - 1e-7, Math.max(1e-7, out));
      const y = sample.target;
      totalLoss += -(y * Math.log(clipped) + (1 - y) * Math.log(1 - clipped));
      const predLabel = out >= 0.5 ? 1 : 0;
      if (predLabel === y) correct++;
      if (predLabel === 1 && y === 1) tp++;
      else if (predLabel === 1 && y === 0) fp++;
      else if (predLabel === 0 && y === 0) tn++;
      else fn++;
      predictions.push({ actual: y, predicted: predLabel, probability: out });
    } else {
      const diff = out - sample.target;
      totalLoss += 0.5 * diff * diff;
      absErrorSum += Math.abs(diff);
      ssRes += diff * diff;
      const totDiff = sample.target - meanActual;
      ssTot += totDiff * totDiff;
      predictions.push({ actual: sample.target, predicted: out });
    }
  }

  const loss = totalLoss / samples.length;

  if (taskType === 'classification') {
    const accuracy = correct / samples.length;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      loss,
      metric: accuracy,
      secondaryMetric: f1,
      predictions,
      confusionMatrix: { tp, fp, tn, fn, precision, recall, f1 },
    };
  }

  const r2 = ssTot > 1e-10 ? 1 - ssRes / ssTot : 0;
  const mae = absErrorSum / samples.length;
  return {
    loss,
    metric: Math.max(-1, r2),
    secondaryMetric: mae,
    predictions,
  };
}

function computeWeightStats(layers: LayerState[]) {
  let sumSq = 0;
  const allWeights: number[] = [];
  const layerNorms: { layer: string; l2Norm: number; meanAbs: number; zeroFraction: number }[] = [];

  layers.forEach((layer, idx) => {
    let layerSq = 0;
    let absSum = 0;
    let nearZero = 0;
    for (let i = 0; i < layer.weights.length; i++) {
      const w = layer.weights[i];
      sumSq += w * w;
      layerSq += w * w;
      absSum += Math.abs(w);
      if (Math.abs(w) < 0.02) nearZero++;
      allWeights.push(w);
    }
    const label = idx === layers.length - 1 ? 'Output Layer' : `Hidden ${idx + 1}`;
    layerNorms.push({
      layer: label,
      l2Norm: Math.sqrt(layerSq),
      meanAbs: absSum / Math.max(1, layer.weights.length),
      zeroFraction: nearZero / Math.max(1, layer.weights.length),
    });
  });

  // Build symmetric histogram across [-1.5, 1.5] in 15 bins
  const numBins = 15;
  const minEdge = -1.5;
  const maxEdge = 1.5;
  const step = (maxEdge - minEdge) / numBins;
  const counts = new Array<number>(numBins).fill(0);

  for (const w of allWeights) {
    const clamped = Math.max(minEdge, Math.min(maxEdge - 1e-9, w));
    const binIdx = Math.min(numBins - 1, Math.max(0, Math.floor((clamped - minEdge) / step)));
    counts[binIdx]++;
  }

  const weightHistogram = counts.map((count, i) => {
    const bMin = minEdge + i * step;
    const bMax = bMin + step;
    const center = (bMin + bMax) / 2;
    return {
      binLabel: center.toFixed(1),
      count,
      min: bMin,
      max: bMax,
    };
  });

  return {
    weightL2Norm: Math.sqrt(sumSq),
    weightHistogram,
    layerNorms,
  };
}

function classifyDiagnosis(
  taskType: TaskType,
  trainLoss: number,
  testLoss: number,
  trainMetric: number,
  testMetric: number
): TestEvaluation['diagnosis'] {
  if (taskType === 'classification') {
    if (trainMetric < 0.66 && testMetric < 0.64) return 'underfit';
    const gap = testLoss - trainLoss;
    const accGap = trainMetric - testMetric;
    if (gap > 0.22 || accGap > 0.12) return 'severe_overfit';
    if (gap > 0.08 || accGap > 0.05) return 'mild_overfit';
    return 'well_generalized';
  }

  if (trainMetric < 0.35 && testMetric < 0.35) return 'underfit';
  const relGap = (testLoss - trainLoss) / Math.max(0.01, trainLoss);
  if (relGap > 0.65 || trainMetric - testMetric > 0.16) return 'severe_overfit';
  if (relGap > 0.22 || trainMetric - testMetric > 0.06) return 'mild_overfit';
  return 'well_generalized';
}

export async function runTrainingExperiment(
  config: ModelConfig,
  dataset: PreparedDataset,
  onProgress?: (partial: TrainedExperiment) => void,
  signal?: AbortSignal
): Promise<TrainedExperiment> {
  const startTime = performance.now();
  const inputDim = dataset.featureNames.length;
  const layers = initializeNetwork(inputDim, config.hiddenLayers, config.activation, config.seed);
  const rng = createSeededRng(config.seed + 777);

  const numLayers = layers.length;
  const preActs = layers.map((l) => new Float64Array(l.outDim));
  const acts = layers.map((l) => new Float64Array(l.outDim));
  const dropMasks = layers.map((l) => new Float64Array(l.outDim));
  const deltas = layers.map((l) => new Float64Array(l.outDim));

  const history: EpochRecord[] = [];
  let bestValLoss = Infinity;
  let bestEpoch = 1;
  let bestSnapshot = cloneLayersSnapshot(
    layers,
    inputDim,
    config.hiddenLayers,
    config.activation,
    dataset.taskType
  );
  let waitCount = 0;
  let stoppedEpoch = config.epochs;
  let restoredBestWeights = false;
  let adamStep = 0;

  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const keepProb = Math.max(0.15, 1 - config.dropoutRate);
  const invKeepProb = 1 / keepProb;

  const trainIndices = dataset.train.map((_, idx) => idx);

  const buildPartialResult = (
    status: TrainedExperiment['status'],
    testEval: TestEvaluation | null = null,
    snapshot: SerializedNetwork | null = null
  ): TrainedExperiment => {
    const stats = computeWeightStats(layers);
    return {
      config,
      status,
      history: [...history],
      bestEpoch,
      stoppedEpoch,
      restoredBestWeights,
      weightHistogram: stats.weightHistogram,
      layerNorms: stats.layerNorms,
      testEval,
      weightsSnapshot: snapshot,
      durationMs: Math.round(performance.now() - startTime),
    };
  };

  for (let epoch = 1; epoch <= config.epochs; epoch++) {
    if (signal?.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }

    // Shuffle training order
    for (let i = trainIndices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [trainIndices[i], trainIndices[j]] = [trainIndices[j], trainIndices[i]];
    }

    const batchSize = Math.max(1, Math.min(config.batchSize, trainIndices.length));

    for (let batchStart = 0; batchStart < trainIndices.length; batchStart += batchSize) {
      const batchEnd = Math.min(trainIndices.length, batchStart + batchSize);
      const currentBatchCount = batchEnd - batchStart;

      // Zero gradients
      for (let l = 0; l < numLayers; l++) {
        layers[l].gradW.fill(0);
        layers[l].gradB.fill(0);
      }

      for (let b = batchStart; b < batchEnd; b++) {
        const sample = dataset.train[trainIndices[b]];
        let inputArr: ArrayLike<number> = sample.features;

        // Forward pass with inverted dropout
        for (let l = 0; l < numLayers; l++) {
          const layer = layers[l];
          const zBuf = preActs[l];
          const aBuf = acts[l];
          const maskBuf = dropMasks[l];
          const isOutput = l === numLayers - 1;

          for (let j = 0; j < layer.outDim; j++) {
            let sum = layer.biases[j];
            const w = layer.weights;
            for (let i = 0; i < layer.inDim; i++) {
              sum += inputArr[i] * w[i * layer.outDim + j];
            }
            zBuf[j] = sum;

            if (isOutput) {
              aBuf[j] = dataset.taskType === 'classification' ? sigmoid(sum) : sum;
              maskBuf[j] = 1;
            } else {
              const activated = activate(sum, config.activation);
              if (config.dropoutRate > 0) {
                const keep = rng() < keepProb ? invKeepProb : 0;
                maskBuf[j] = keep;
                aBuf[j] = activated * keep;
              } else {
                maskBuf[j] = 1;
                aBuf[j] = activated;
              }
            }
          }
          inputArr = aBuf;
        }

        // Backward pass
        const outLayerIdx = numLayers - 1;
        const pred = acts[outLayerIdx][0];
        // For both BCE+sigmoid and 0.5*MSE+linear, dL/dz_out = pred - target
        deltas[outLayerIdx][0] = pred - sample.target;

        for (let l = outLayerIdx; l >= 0; l--) {
          const layer = layers[l];
          const delta = deltas[l];
          const prevAct: ArrayLike<number> = l === 0 ? sample.features : acts[l - 1];

          for (let i = 0; i < layer.inDim; i++) {
            const aPrev = prevAct[i];
            const offset = i * layer.outDim;
            for (let j = 0; j < layer.outDim; j++) {
              layer.gradW[offset + j] += aPrev * delta[j];
            }
          }
          for (let j = 0; j < layer.outDim; j++) {
            layer.gradB[j] += delta[j];
          }

          if (l > 0) {
            const prevLayer = layers[l - 1];
            const prevDelta = deltas[l - 1];
            const prevZ = preActs[l - 1];
            const prevA = acts[l - 1];
            const prevMask = dropMasks[l - 1];

            for (let i = 0; i < prevLayer.outDim; i++) {
              let errSum = 0;
              const offset = i * layer.outDim;
              for (let j = 0; j < layer.outDim; j++) {
                errSum += delta[j] * layer.weights[offset + j];
              }
              const deriv = activateDeriv(prevZ[i], prevA[i], config.activation);
              prevDelta[i] = errSum * deriv * prevMask[i];
            }
          }
        }
      }

      // Adam update + L2 Weight Decay
      adamStep++;
      const bc1 = 1 - Math.pow(beta1, adamStep);
      const bc2 = 1 - Math.pow(beta2, adamStep);
      const invBatch = 1 / currentBatchCount;

      for (let l = 0; l < numLayers; l++) {
        const layer = layers[l];
        for (let i = 0; i < layer.weights.length; i++) {
          let g = layer.gradW[i] * invBatch + config.l2Lambda * layer.weights[i];
          if (g > 5) g = 5;
          else if (g < -5) g = -5;

          layer.mW[i] = beta1 * layer.mW[i] + (1 - beta1) * g;
          layer.vW[i] = beta2 * layer.vW[i] + (1 - beta2) * g * g;
          const mHat = layer.mW[i] / bc1;
          const vHat = layer.vW[i] / bc2;
          layer.weights[i] -= (config.learningRate * mHat) / (Math.sqrt(vHat) + eps);
        }

        for (let j = 0; j < layer.biases.length; j++) {
          let g = layer.gradB[j] * invBatch;
          if (g > 5) g = 5;
          else if (g < -5) g = -5;

          layer.mB[j] = beta1 * layer.mB[j] + (1 - beta1) * g;
          layer.vB[j] = beta2 * layer.vB[j] + (1 - beta2) * g * g;
          const mHat = layer.mB[j] / bc1;
          const vHat = layer.vB[j] / bc2;
          layer.biases[j] -= (config.learningRate * mHat) / (Math.sqrt(vHat) + eps);
        }
      }
    }

    // Evaluate Train & Val (inference mode: dropout disabled)
    const trainEval = evaluateSplit(layers, dataset.train, config.activation, dataset.taskType);
    const valEval = evaluateSplit(layers, dataset.val, config.activation, dataset.taskType);
    let weightSq = 0;
    for (const l of layers) {
      for (let i = 0; i < l.weights.length; i++) {
        weightSq += l.weights[i] * l.weights[i];
      }
    }

    history.push({
      epoch,
      trainLoss: trainEval.loss,
      valLoss: valEval.loss,
      trainMetric: trainEval.metric,
      valMetric: valEval.metric,
      weightL2Norm: Math.sqrt(weightSq),
      generalizationGap: valEval.loss - trainEval.loss,
    });

    if (valEval.loss < bestValLoss - config.minDelta) {
      bestValLoss = valEval.loss;
      bestEpoch = epoch;
      bestSnapshot = cloneLayersSnapshot(
        layers,
        inputDim,
        config.hiddenLayers,
        config.activation,
        dataset.taskType
      );
      waitCount = 0;
    } else if (epoch >= 20) {
      waitCount++;
    }

    if (config.earlyStopping && waitCount >= config.patience && epoch >= 30) {
      stoppedEpoch = epoch;
      restoreLayersSnapshot(layers, bestSnapshot);
      restoredBestWeights = true;
      break;
    }

    // Yield periodically for smooth live curve animation
    if (onProgress && (epoch % 6 === 0 || epoch === config.epochs)) {
      onProgress(buildPartialResult('training'));
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  // Final evaluation on held-out Test Set (using restored best weights if early stopping triggered)
  const finalTrain = evaluateSplit(layers, dataset.train, config.activation, dataset.taskType);
  const testRes = evaluateSplit(layers, dataset.test, config.activation, dataset.taskType);
  const weightStats = computeWeightStats(layers);
  const finalSnapshot = cloneLayersSnapshot(
    layers,
    inputDim,
    config.hiddenLayers,
    config.activation,
    dataset.taskType
  );

  const testEval: TestEvaluation = {
    testLoss: testRes.loss,
    testMetric: testRes.metric,
    secondaryMetric: testRes.secondaryMetric,
    generalizationGap: testRes.loss - finalTrain.loss,
    metricGap: finalTrain.metric - testRes.metric,
    weightL2Norm: weightStats.weightL2Norm,
    confusionMatrix: testRes.confusionMatrix,
    predictions: testRes.predictions,
    diagnosis: classifyDiagnosis(
      dataset.taskType,
      finalTrain.loss,
      testRes.loss,
      finalTrain.metric,
      testRes.metric
    ),
  };

  const completed = buildPartialResult('completed', testEval, finalSnapshot);
  if (onProgress) onProgress(completed);
  return completed;
}

export const DEFAULT_EXPERIMENT_SUITE: ModelConfig[] = [
  {
    id: 'baseline',
    name: 'Baseline (Unregularized)',
    strategy: 'baseline',
    color: '#2563EB',
    hiddenLayers: [48, 48, 24],
    activation: 'relu',
    learningRate: 0.012,
    epochs: 150,
    batchSize: 32,
    dropoutRate: 0,
    l2Lambda: 0,
    earlyStopping: false,
    patience: 22,
    minDelta: 0.001,
    seed: 42,
  },
  {
    id: 'dropout',
    name: 'Dropout (p = 0.20)',
    strategy: 'dropout',
    color: '#D97706',
    hiddenLayers: [48, 48, 24],
    activation: 'relu',
    learningRate: 0.012,
    epochs: 150,
    batchSize: 32,
    dropoutRate: 0.2,
    l2Lambda: 0,
    earlyStopping: false,
    patience: 22,
    minDelta: 0.001,
    seed: 42,
  },
  {
    id: 'l2',
    name: 'L2 Weight Decay (λ = 0.0015)',
    strategy: 'l2',
    color: '#059669',
    hiddenLayers: [48, 48, 24],
    activation: 'relu',
    learningRate: 0.012,
    epochs: 150,
    batchSize: 32,
    dropoutRate: 0,
    l2Lambda: 0.0015,
    earlyStopping: false,
    patience: 22,
    minDelta: 0.001,
    seed: 42,
  },
  {
    id: 'early_stopping',
    name: 'Early Stopping (Patience 20)',
    strategy: 'early_stopping',
    color: '#7C3AED',
    hiddenLayers: [48, 48, 24],
    activation: 'relu',
    learningRate: 0.012,
    epochs: 150,
    batchSize: 32,
    dropoutRate: 0,
    l2Lambda: 0,
    earlyStopping: true,
    patience: 20,
    minDelta: 0.001,
    seed: 42,
  },
  {
    id: 'combined',
    name: 'Combined (Dropout + L2 + Early Stop)',
    strategy: 'combined',
    color: '#0F172A',
    hiddenLayers: [48, 48, 24],
    activation: 'relu',
    learningRate: 0.012,
    epochs: 150,
    batchSize: 32,
    dropoutRate: 0.15,
    l2Lambda: 0.001,
    earlyStopping: true,
    patience: 24,
    minDelta: 0.001,
    seed: 42,
  },
];
