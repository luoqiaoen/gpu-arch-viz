// src/kernels/index.ts
import type { WorkloadPoint } from '../lib/roofline';
import { attention } from './attention';
import { conv2d } from './conv2d';
import { elementwise } from './elementwise';
import { gemm } from './gemm';
import { reduction } from './reduction';
import { spmv } from './spmv';
import { stencil } from './stencil';
import type { CacheModel, KernelModel, Params, Precision } from './types';

export const KERNEL_LIST: KernelModel[] = [conv2d, stencil, spmv, elementwise, reduction, gemm, attention];

export const KERNELS: Record<string, KernelModel> = Object.fromEntries(
  KERNEL_LIST.map((k) => [k.id, k]),
);

export function kernelAI(k: KernelModel, p: Params, prec: Precision, cache: CacheModel): number {
  return k.flops(p) / k.bytes(p, prec, cache).dramBytes;
}

/** Total thread blocks launched. Phase 3 may add per-kernel overrides for tile-based kernels. */
export function blocksFor(k: KernelModel, p: Params, threadsPerBlock: number): number {
  return Math.ceil(k.workItems(p) / threadsPerBlock);
}

/** Static Learn-view roofline dots: every rooflineDot preset whose kernel supports the
 *  active precision, at ideal (tiled) reuse. Conv dots stay dynamic via the calculator sync. */
export function kernelRooflinePoints(precision: Precision): WorkloadPoint[] {
  const pts: WorkloadPoint[] = [];
  for (const k of KERNEL_LIST) {
    if (!k.supportedPrecisions.includes(precision)) continue;
    for (const preset of k.presets) {
      if (!preset.rooflineDot) continue;
      pts.push({ label: preset.label, intensity: kernelAI(k, preset.params, precision, 'tiled') });
    }
  }
  return pts;
}
