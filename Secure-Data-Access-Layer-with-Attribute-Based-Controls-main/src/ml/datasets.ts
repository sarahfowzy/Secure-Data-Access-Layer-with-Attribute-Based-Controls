import {
  DataSample,
  DatasetPresetId,
  DatasetSplitConfig,
  FeatureStat,
  PreparedDataset,
  ScalingMethod,
  TaskType,
} from './types';

/** Deterministic Mulberry32 PRNG */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller Gaussian sample */
export function sampleGaussian(rng: () => number, mean = 0, std = 1): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z0 * std;
}

export interface DatasetPresetMeta {
  id: DatasetPresetId;
  name: string;
  shortLabel: string;
  taskType: TaskType;
  featureCount: number;
  description: string;
  defaultNoise: number;
  defaultSamples: number;
}

export const DATASET_PRESETS: DatasetPresetMeta[] = [
  {
    id: 'spiral',
    name: 'Noisy Two-Spiral Manifold',
    shortLabel: 'Two-Spiral',
    taskType: 'classification',
    featureCount: 2,
    description:
      'Intertwined non-linear spirals with Gaussian coordinate jitter. High-capacity networks easily memorize local noise pockets without regularization.',
    defaultNoise: 0.24,
    defaultSamples: 320,
  },
  {
    id: 'moons',
    name: 'Dual Moons with Label Noise',
    shortLabel: 'Noisy Moons',
    taskType: 'classification',
    featureCount: 2,
    description:
      'Two interleaving crescents with feature variance and stochastic label flips, testing resilience against mislabeled training observations.',
    defaultNoise: 0.22,
    defaultSamples: 340,
  },
  {
    id: 'tabular_risk',
    name: 'High-Dimensional Tabular Risk (10D)',
    shortLabel: '10D Tabular',
    taskType: 'classification',
    featureCount: 10,
    description:
      'Four true non-linear risk factors embedded alongside six correlated nuisance noise dimensions. Demonstrates how L2 weight decay suppresses spurious features.',
    defaultNoise: 0.25,
    defaultSamples: 400,
  },
  {
    id: 'sine_regression',
    name: 'Multi-Frequency Sinusoidal Regression',
    shortLabel: 'Sine Curve',
    taskType: 'regression',
    featureCount: 1,
    description:
      'Continuous target generated from composite harmonics with additive Gaussian noise. Unregularized networks overfit individual spikes with high-variance oscillations.',
    defaultNoise: 0.22,
    defaultSamples: 220,
  },
];

function generateRawDataset(
  presetId: DatasetPresetId,
  sampleCount: number,
  noiseLevel: number,
  seed: number
): {
  samples: DataSample[];
  featureNames: string[];
  targetName: string;
  taskType: TaskType;
  name: string;
  description: string;
} {
  const rng = createSeededRng(seed);

  if (presetId === 'spiral') {
    const samples: DataSample[] = [];
    const perClass = Math.floor(sampleCount / 2);
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < perClass; i++) {
        const r = (i / perClass) * 1.0 + 0.08;
        const theta =
          (i / perClass) * 3.1 * Math.PI + (c === 1 ? Math.PI : 0) + sampleGaussian(rng, 0, noiseLevel * 0.65);
        const x1 = r * Math.sin(theta) + sampleGaussian(rng, 0, noiseLevel * 0.28);
        const x2 = r * Math.cos(theta) + sampleGaussian(rng, 0, noiseLevel * 0.28);
        // Mild label flip at high noise to mimic real-world measurement error
        const flip = noiseLevel > 0.15 && rng() < noiseLevel * 0.16;
        samples.push({
          features: [x1, x2],
          target: flip ? 1 - c : c,
        });
      }
    }
    return {
      samples,
      featureNames: ['x₁ (Radial Sin)', 'x₂ (Radial Cos)'],
      targetName: 'Class',
      taskType: 'classification',
      name: 'Noisy Two-Spiral Manifold',
      description: DATASET_PRESETS[0].description,
    };
  }

  if (presetId === 'moons') {
    const samples: DataSample[] = [];
    const perClass = Math.floor(sampleCount / 2);
    for (let i = 0; i < perClass; i++) {
      const angle = (i / perClass) * Math.PI;
      const x1 = Math.cos(angle) + sampleGaussian(rng, 0, noiseLevel * 0.75);
      const x2 = Math.sin(angle) + sampleGaussian(rng, 0, noiseLevel * 0.75);
      const flip = rng() < noiseLevel * 0.28;
      samples.push({
        features: [x1, x2],
        target: flip ? 1 : 0,
      });
    }
    for (let i = 0; i < perClass; i++) {
      const angle = (i / perClass) * Math.PI;
      const x1 = 1 - Math.cos(angle) + sampleGaussian(rng, 0, noiseLevel * 0.75);
      const x2 = 1 - Math.sin(angle) - 0.5 + sampleGaussian(rng, 0, noiseLevel * 0.75);
      const flip = rng() < noiseLevel * 0.28;
      samples.push({
        features: [x1, x2],
        target: flip ? 0 : 1,
      });
    }
    return {
      samples,
      featureNames: ['x₁ (Horizontal)', 'x₂ (Vertical)'],
      targetName: 'Class',
      taskType: 'classification',
      name: 'Dual Moons with Label Noise',
      description: DATASET_PRESETS[1].description,
    };
  }

  if (presetId === 'tabular_risk') {
    const samples: DataSample[] = [];
    const featureNames = [
      'Signal_A (Nonlinear)',
      'Signal_B (Interaction)',
      'Signal_C (Threshold)',
      'Signal_D (Quadratic)',
      'Nuisance_1',
      'Nuisance_2',
      'Nuisance_3',
      'Nuisance_4',
      'Correlated_Noise_1',
      'Correlated_Noise_2',
    ];

    for (let i = 0; i < sampleCount; i++) {
      const f0 = sampleGaussian(rng, 0, 1);
      const f1 = sampleGaussian(rng, 0, 1);
      const f2 = sampleGaussian(rng, 0, 1);
      const f3 = sampleGaussian(rng, 0, 1);
      // 6 nuisance dimensions (4 pure noise, 2 collinear noise)
      const n1 = sampleGaussian(rng, 0, 1.15);
      const n2 = sampleGaussian(rng, 0, 1.15);
      const n3 = sampleGaussian(rng, 0, 1.15);
      const n4 = sampleGaussian(rng, 0, 1.15);
      const c1 = 0.65 * f0 + sampleGaussian(rng, 0, 0.85);
      const c2 = -0.6 * f1 + sampleGaussian(rng, 0, 0.85);

      const logit =
        1.45 * Math.sin(1.2 * f0) +
        1.1 * (f0 * f1) +
        0.95 * Math.tanh(1.5 * f2) -
        0.85 * (f3 * f3 - 0.8) +
        sampleGaussian(rng, 0, noiseLevel * 2.2);

      const prob = 1 / (1 + Math.exp(-logit));
      const target = prob >= 0.5 ? 1 : 0;

      samples.push({
        features: [f0, f1, f2, f3, n1, n2, n3, n4, c1, c2],
        target,
      });
    }

    return {
      samples,
      featureNames,
      targetName: 'Risk Outcome',
      taskType: 'classification',
      name: 'High-Dimensional Tabular Risk (10D)',
      description: DATASET_PRESETS[2].description,
    };
  }

  // sine_regression
  const samples: DataSample[] = [];
  for (let i = 0; i < sampleCount; i++) {
    const x = -3.0 + (6.0 * i) / Math.max(1, sampleCount - 1) + sampleGaussian(rng, 0, 0.04);
    const trueY = Math.sin(1.6 * x) + 0.45 * Math.cos(3.1 * x) - 0.12 * x;
    const noisyY = trueY + sampleGaussian(rng, 0, noiseLevel * 1.45);
    samples.push({
      features: [x],
      target: noisyY,
    });
  }

  return {
    samples,
    featureNames: ['x (Input Coordinate)'],
    targetName: 'y (Response)',
    taskType: 'regression',
    name: 'Multi-Frequency Sinusoidal Regression',
    description: DATASET_PRESETS[3].description,
  };
}

function shuffleInPlace<T>(arr: T[], rng: () => number): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function splitSamples(
  samples: DataSample[],
  taskType: TaskType,
  trainRatio: number,
  valRatio: number,
  seed: number
): { train: DataSample[]; val: DataSample[]; test: DataSample[] } {
  const rng = createSeededRng(seed + 101);

  if (taskType === 'classification') {
    const class0 = shuffleInPlace(
      samples.filter((s) => s.target === 0),
      rng
    );
    const class1 = shuffleInPlace(
      samples.filter((s) => s.target === 1),
      rng
    );

    const splitClass = (group: DataSample[]) => {
      const n = group.length;
      const nTrain = Math.max(1, Math.round(n * trainRatio));
      const nVal = Math.max(1, Math.round(n * valRatio));
      const train = group.slice(0, nTrain);
      const val = group.slice(nTrain, Math.min(n, nTrain + nVal));
      const test = group.slice(Math.min(n, nTrain + nVal));
      return { train, val, test };
    };

    const s0 = splitClass(class0);
    const s1 = splitClass(class1);

    return {
      train: shuffleInPlace([...s0.train, ...s1.train], rng),
      val: shuffleInPlace([...s0.val, ...s1.val], rng),
      test: shuffleInPlace([...s0.test, ...s1.test], rng),
    };
  }

  const shuffled = shuffleInPlace([...samples], rng);
  const n = shuffled.length;
  const nTrain = Math.max(2, Math.round(n * trainRatio));
  const nVal = Math.max(2, Math.round(n * valRatio));
  return {
    train: shuffled.slice(0, nTrain),
    val: shuffled.slice(nTrain, Math.min(n, nTrain + nVal)),
    test: shuffled.slice(Math.min(n, nTrain + nVal)),
  };
}

/**
 * Computes scaling statistics strictly on the Training split (leak-free preprocessing)
 * and applies the fitted transformation to Train, Validation, and Test splits.
 */
function fitAndApplyScaler(
  train: DataSample[],
  val: DataSample[],
  test: DataSample[],
  featureNames: string[],
  method: ScalingMethod
): {
  train: DataSample[];
  val: DataSample[];
  test: DataSample[];
  stats: FeatureStat[];
} {
  const dim = featureNames.length;
  const stats: FeatureStat[] = [];

  for (let d = 0; d < dim; d++) {
    let sum = 0;
    let min = Infinity;
    let max = -Infinity;
    for (const s of train) {
      const v = s.features[d];
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const mean = sum / Math.max(1, train.length);
    let sqDiff = 0;
    for (const s of train) {
      const diff = s.features[d] - mean;
      sqDiff += diff * diff;
    }
    const std = Math.sqrt(sqDiff / Math.max(1, train.length)) || 1;
    stats.push({
      name: featureNames[d],
      mean,
      std: std < 1e-8 ? 1 : std,
      min,
      max: max - min < 1e-8 ? min + 1 : max,
    });
  }

  const transformSample = (sample: DataSample): DataSample => {
    const raw = [...sample.features];
    if (method === 'none') {
      return { features: raw, target: sample.target, rawFeatures: raw };
    }
    const scaled = raw.map((val, d) => {
      const st = stats[d];
      if (method === 'standard') {
        return (val - st.mean) / st.std;
      }
      // minmax -> [-1, 1] centered scaling for neural net stability
      return ((val - st.min) / (st.max - st.min)) * 2 - 1;
    });
    return { features: scaled, target: sample.target, rawFeatures: raw };
  };

  return {
    train: train.map(transformSample),
    val: val.map(transformSample),
    test: test.map(transformSample),
    stats,
  };
}

export interface CustomCsvData {
  name: string;
  samples: DataSample[];
  featureNames: string[];
  targetName: string;
  taskType: TaskType;
}

export function parseCsvDataset(
  csvText: string,
  fileName: string,
  targetColumnIndex?: number
): { data?: CustomCsvData; headers?: string[]; error?: string } {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 20) {
    return { error: 'CSV must contain at least 20 valid data rows (plus header).' };
  }

  const headers = lines[0].split(',').map((h) => h.trim().replace(/^["']|["']$/g, ''));
  if (headers.length < 2) {
    return { error: 'CSV must include at least 1 feature column and 1 target column.' };
  }

  const targetIdx = targetColumnIndex !== undefined ? targetColumnIndex : headers.length - 1;
  const featureIndices = headers.map((_, i) => i).filter((i) => i !== targetIdx);
  const featureNames = featureIndices.map((i) => headers[i] || `Feature_${i + 1}`);
  const targetName = headers[targetIdx] || 'Target';

  const parsedRows: DataSample[] = [];
  const uniqueTargets = new Set<number>();

  for (let r = 1; r < lines.length; r++) {
    const cols = lines[r].split(',').map((c) => c.trim().replace(/^["']|["']$/g, ''));
    if (cols.length !== headers.length) continue;
    const targetVal = Number(cols[targetIdx]);
    if (!Number.isFinite(targetVal)) continue;

    const features: number[] = [];
    let valid = true;
    for (const idx of featureIndices) {
      const val = Number(cols[idx]);
      if (!Number.isFinite(val)) {
        valid = false;
        break;
      }
      features.push(val);
    }
    if (!valid) continue;
    uniqueTargets.add(targetVal);
    parsedRows.push({ features, target: targetVal });
  }

  if (parsedRows.length < 20) {
    return { error: 'Found fewer than 20 complete numeric rows after filtering missing values.' };
  }

  // Determine binary classification vs regression
  const sortedTargets = Array.from(uniqueTargets).sort((a, b) => a - b);
  let taskType: TaskType = 'regression';
  let normalizedRows = parsedRows;

  if (sortedTargets.length === 2) {
    taskType = 'classification';
    const [neg, pos] = sortedTargets;
    normalizedRows = parsedRows.map((row) => ({
      ...row,
      target: row.target === pos ? 1 : 0,
    }));
    if (neg !== 0 || pos !== 1) {
      // mapped cleanly to {0, 1}
    }
  }

  return {
    headers,
    data: {
      name: fileName.replace(/\.csv$/i, ''),
      samples: normalizedRows,
      featureNames,
      targetName,
      taskType,
    },
  };
}

export function prepareDataset(
  config: DatasetSplitConfig,
  customCsv: CustomCsvData | null
): PreparedDataset {
  const raw =
    config.presetId === 'custom_csv' && customCsv
      ? {
          samples: customCsv.samples,
          featureNames: customCsv.featureNames,
          targetName: customCsv.targetName,
          taskType: customCsv.taskType,
          name: customCsv.name,
          description: `Uploaded CSV dataset (${customCsv.samples.length} rows, ${customCsv.featureNames.length} numeric features).`,
        }
      : generateRawDataset(config.presetId, config.sampleCount, config.noiseLevel, config.seed);

  const splits = splitSamples(
    raw.samples,
    raw.taskType,
    config.trainRatio,
    config.valRatio,
    config.seed
  );

  const scaled = fitAndApplyScaler(
    splits.train,
    splits.val,
    splits.test,
    raw.featureNames,
    config.scaling
  );

  const allScaled = [...scaled.train, ...scaled.val, ...scaled.test];
  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;

  for (const s of allScaled) {
    const x = s.features[0];
    const y = raw.featureNames.length > 1 ? s.features[1] : s.target;
    if (x < xMin) xMin = x;
    if (x > xMax) xMax = x;
    if (y < yMin) yMin = y;
    if (y > yMax) yMax = y;
  }

  const xPad = Math.max(0.25, (xMax - xMin) * 0.14);
  const yPad = Math.max(0.25, (yMax - yMin) * 0.14);

  const positiveRate =
    raw.taskType === 'classification'
      ? {
          train: scaled.train.filter((s) => s.target === 1).length / Math.max(1, scaled.train.length),
          val: scaled.val.filter((s) => s.target === 1).length / Math.max(1, scaled.val.length),
          test: scaled.test.filter((s) => s.target === 1).length / Math.max(1, scaled.test.length),
        }
      : undefined;

  return {
    id: config.presetId,
    name: raw.name,
    description: raw.description,
    taskType: raw.taskType,
    featureNames: raw.featureNames,
    targetName: raw.targetName,
    train: scaled.train,
    val: scaled.val,
    test: scaled.test,
    scalerStats: scaled.stats,
    scalingApplied: config.scaling,
    positiveRate,
    plotBounds: {
      xMin: xMin - xPad,
      xMax: xMax + xPad,
      yMin: yMin - yPad,
      yMax: yMax + yPad,
    },
  };
}
