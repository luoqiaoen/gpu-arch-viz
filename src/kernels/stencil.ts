// src/kernels/stencil.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

// 5-point von Neumann star in 2D, 7-point in 3D.
function points(dims: number): number {
  return dims === 3 ? 7 : 5;
}

function cells(p: Params): number {
  return p.N ** p.dims;
}

export function stencilFlops(p: Params): number {
  return 2 * points(p.dims) * cells(p);
}

/** tiled: grid read once + written once (coefficients register-resident, boundary ignored).
 *  naive: every neighbor fetched from DRAM → points reads + 1 write per cell. */
export function stencilBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const factor = cache === 'tiled' ? 2 : points(p.dims) + 1;
  return { dramBytes: factor * cells(p) * BPE[prec] };
}

export const stencil: KernelModel = {
  id: 'stencil',
  label: 'Stencil (Jacobi)',
  description:
    'One Jacobi sweep over an N^dims grid: each cell becomes a weighted sum of its von Neumann neighbors (5-point star in 2D, 7-point in 3D). The PDE-solver workhorse — arithmetic intensity is capped at points/bpe no matter how large the grid.',
  paramSpecs: [
    { key: 'N', label: 'Grid edge N', min: 256, max: 8192, step: 256, default: 4096, scale: 'log', unit: 'cells' },
    { key: 'dims', label: 'Dimensions', min: 2, max: 3, step: 1, default: 2, scale: 'linear' },
  ],
  presets: [
    { id: 'stencil-2d', label: '2D Stencil', params: { N: 4096, dims: 2 }, rooflineDot: true },
    { id: 'stencil-3d', label: '3D Stencil', params: { N: 512, dims: 3 }, rooflineDot: true },
  ],
  supportedPrecisions: ['fp64', 'fp32'],
  defaultPrecision: 'fp64',
  flops: stencilFlops,
  bytes: stencilBytes,
  workItems: cells,
};
