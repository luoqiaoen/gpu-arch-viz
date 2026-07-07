// src/kernels/reduction.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

/** Traffic-model block size; becomes a real launch parameter in Phase 3. */
export const REDUCTION_BLOCK = 256;

export function reductionFlops(p: Params): number {
  return p.N - 1; // summing N numbers takes N−1 adds
}

/** tiled: one shared-memory tree pass — read N, write ⌈N/B⌉ partials, read them back (final pass negligible).
 *  naive: pairwise tree in global memory — N−1 adds × (2 reads + 1 write). */
export function reductionBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const bpe = BPE[prec];
  const dramBytes =
    cache === 'tiled'
      ? (p.N + 2 * Math.ceil(p.N / REDUCTION_BLOCK)) * bpe
      : 3 * (p.N - 1) * bpe;
  return { dramBytes };
}

export const reduction: KernelModel = {
  id: 'reduction',
  label: 'Reduction (sum)',
  description:
    'Sum of N elements. Bandwidth-bound with a log-pass subtlety: a shared-memory tree keeps DRAM traffic at ~N·bpe, while a global-memory pairwise tree pays 3× — same FLOPs, triple the bytes.',
  paramSpecs: [
    { key: 'N', label: 'Elements N', min: 1_048_576, max: 1_073_741_824, step: 1_048_576, default: 134_217_728, scale: 'log', unit: 'elements' },
  ],
  presets: [{ id: 'reduce-128m', label: 'Reduction', params: { N: 134_217_728 }, rooflineDot: true }],
  supportedPrecisions: ['fp64', 'fp32', 'fp16'],
  defaultPrecision: 'fp32',
  flops: reductionFlops,
  bytes: reductionBytes,
  workItems: (p) => p.N,
};
