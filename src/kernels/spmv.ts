// src/kernels/spmv.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

const IDX_BYTES = 4; // int32 column indices and row pointers

export function spmvNnz(p: Params): number {
  return Math.round(p.density * p.N * p.N);
}

export function spmvFlops(p: Params): number {
  return 2 * spmvNnz(p);
}

/** tiled: x vector cached perfectly (read once). naive: x gathered from DRAM per nonzero. */
export function spmvBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const bpe = BPE[prec];
  const nnz = spmvNnz(p);
  const rowPtrs = (p.N + 1) * IDX_BYTES;
  const y = p.N * bpe;
  const dramBytes =
    cache === 'tiled'
      ? nnz * (bpe + IDX_BYTES) + rowPtrs + p.N * bpe + y
      : nnz * (bpe + IDX_BYTES + bpe) + rowPtrs + y;
  return { dramBytes };
}

export const spmv: KernelModel = {
  id: 'spmv',
  label: 'SpMV (CSR)',
  description:
    'Sparse matrix-vector multiply y = A·x with A in CSR format (int32 indices). Index metadata caps arithmetic intensity below 2/(bpe+4) regardless of density — this kernel can never be compute-bound on any GPU.',
  paramSpecs: [
    { key: 'N', label: 'Matrix edge N', min: 10_000, max: 1_000_000, step: 10_000, default: 100_000, scale: 'log', unit: 'rows' },
    { key: 'density', label: 'Density', min: 0.0001, max: 0.1, step: 0.0001, default: 0.001, scale: 'log' },
  ],
  presets: [{ id: 'spmv-1e5', label: 'SpMV', params: { N: 100_000, density: 0.001 }, rooflineDot: true }],
  supportedPrecisions: ['fp64', 'fp32'],
  defaultPrecision: 'fp64',
  flops: spmvFlops,
  bytes: spmvBytes,
  workItems: (p) => p.N,
};
