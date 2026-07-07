// src/kernels/gemm.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

export function gemmFlops(p: Params): number {
  return 2 * p.M * p.N * p.K;
}

/** tiled: each matrix crosses DRAM once. naive: every FMA re-reads a and b from DRAM;
 *  C accumulates in registers and is written once. */
export function gemmBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const bpe = BPE[prec];
  const dramBytes =
    cache === 'tiled'
      ? (p.M * p.K + p.K * p.N + p.M * p.N) * bpe
      : (2 * p.M * p.N * p.K + p.M * p.N) * bpe;
  return { dramBytes };
}

export const gemm: KernelModel = {
  id: 'gemm',
  label: 'GEMM (dense matmul)',
  description:
    'C = A·B with A M×K and B K×N. The canonical compute-bound kernel: tiled reuse lifts AI to 2N/(3·bpe) for square matrices, while the naive variant collapses to the 1/bpe streaming floor — reuse is the entire game.',
  paramSpecs: [
    { key: 'M', label: 'Rows M', min: 256, max: 16384, step: 256, default: 4096, scale: 'log' },
    { key: 'N', label: 'Columns N', min: 256, max: 16384, step: 256, default: 4096, scale: 'log' },
    { key: 'K', label: 'Inner dim K', min: 256, max: 16384, step: 256, default: 4096, scale: 'log' },
  ],
  presets: [{ id: 'gemm-4096', label: 'GEMM 4096³', params: { M: 4096, N: 4096, K: 4096 }, rooflineDot: true }],
  supportedPrecisions: ['fp64', 'fp32', 'fp16', 'int8'],
  defaultPrecision: 'fp16',
  flops: gemmFlops,
  bytes: gemmBytes,
  workItems: (p) => p.M * p.N,
};
