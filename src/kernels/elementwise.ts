// src/kernels/elementwise.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

export function saxpyFlops(p: Params): number {
  return 2 * p.N;
}

/** Read x, read y, write y. Identical for both cache models: streaming data has no reuse. */
export function saxpyBytes(p: Params, prec: Precision, _cache?: CacheModel): Traffic {
  return { dramBytes: 3 * p.N * BPE[prec] };
}

export const elementwise: KernelModel = {
  id: 'elementwise',
  label: 'Elementwise (SAXPY)',
  description:
    'y = a·x + y over N elements — the arithmetic-intensity floor. Every byte is touched exactly once, so caches cannot help: tiled and naive traffic are identical, and AI is pinned at 2/(3·bpe).',
  paramSpecs: [
    { key: 'N', label: 'Elements N', min: 1_048_576, max: 1_073_741_824, step: 1_048_576, default: 134_217_728, scale: 'log', unit: 'elements' },
  ],
  presets: [{ id: 'saxpy-128m', label: 'SAXPY', params: { N: 134_217_728 }, rooflineDot: true }],
  supportedPrecisions: ['fp64', 'fp32', 'fp16'],
  defaultPrecision: 'fp32',
  flops: saxpyFlops,
  bytes: saxpyBytes,
  workItems: (p) => p.N,
};
