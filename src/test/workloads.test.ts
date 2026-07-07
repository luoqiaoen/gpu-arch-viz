import { describe, it, expect } from 'vitest';
import { WORKLOADS, computeUtilization, isBlockActive, type WorkloadId } from '../data/workloads';
import { GPU_MAP } from '../data/gpus';
import { KERNELS, kernelAI } from '../kernels';

describe('workloads', () => {
  it('defines all 4 workloads', () => {
    expect(Object.keys(WORKLOADS).sort()).toEqual(
      ['fp16-inference', 'fp32-imaging', 'fp64-sim', 'matmul-training'].sort(),
    );
  });

  it('computeUtilization gives the strongest FP64 card 100% on fp64-sim', () => {
    // mi300x has the highest fp64Vector (81.7)
    expect(computeUtilization(GPU_MAP['mi300x'], 'fp64-sim')).toBe(100);
  });

  it('computeUtilization crushes L20 on fp64-sim (<5%)', () => {
    expect(computeUtilization(GPU_MAP['l20'], 'fp64-sim')).toBeLessThan(5);
  });

  it('isBlockActive: tensor is idle for fp64-sim but active for matmul-training', () => {
    expect(isBlockActive('tensor', 'fp64-sim')).toBe(false);
    expect(isBlockActive('tensor', 'matmul-training')).toBe(true);
  });

  it('isBlockActive: compute-cluster is active for every workload', () => {
    for (const id of Object.keys(WORKLOADS) as WorkloadId[]) {
      expect(isBlockActive('compute-cluster', id)).toBe(true);
    }
  });

  it('every workload has a positive arithmetic intensity', () => {
    for (const wl of Object.values(WORKLOADS)) {
      expect(wl.arithmeticIntensity).toBeGreaterThan(0);
    }
  });

  it('fp64-sim AI derives from the 2D FP64 stencil preset (0.625, was hardcoded 2)', () => {
    expect(WORKLOADS['fp64-sim'].kernelRef?.kernelId).toBe('stencil');
    expect(WORKLOADS['fp64-sim'].arithmeticIntensity).toBeCloseTo(0.625, 10);
  });

  it('fp32-imaging AI derives from the 3×3 conv preset (≈2.25, was hardcoded 1)', () => {
    expect(WORKLOADS['fp32-imaging'].kernelRef?.kernelId).toBe('conv2d');
    expect(WORKLOADS['fp32-imaging'].arithmeticIntensity).toBeCloseTo(2.25, 2);
  });

  it('folded AI equals calling the kernel engine directly', () => {
    expect(WORKLOADS['fp64-sim'].arithmeticIntensity).toBe(
      kernelAI(KERNELS.stencil, { N: 4096, dims: 2 }, 'fp64', 'tiled'),
    );
  });

  it('no workload carries a placeholder AI anymore (v1.5 complete)', () => {
    for (const wl of Object.values(WORKLOADS)) {
      expect(wl.aiPlaceholder).toBeUndefined();
      expect(wl.kernelRef).toBeDefined();
    }
  });

  it('matmul-training AI derives from GEMM 4096³ fp16 tiled (≈1365.33)', () => {
    expect(WORKLOADS['matmul-training'].arithmeticIntensity).toBeCloseTo(1365.33, 1);
    expect(WORKLOADS['matmul-training'].arithmeticIntensity).toBe(
      kernelAI(KERNELS.gemm, { M: 4096, N: 4096, K: 4096 }, 'fp16', 'tiled'),
    );
  });

  it('fp16-inference AI derives from naive attention @4k (≈62.06)', () => {
    expect(WORKLOADS['fp16-inference'].arithmeticIntensity).toBeCloseTo(62.06, 1);
    expect(WORKLOADS['fp16-inference'].kernelRef?.kernelId).toBe('attention');
    expect(WORKLOADS['fp16-inference'].kernelRef?.cacheModel).toBe('naive');
  });
});
