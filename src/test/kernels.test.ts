// src/test/kernels.test.ts
import { describe, it, expect } from 'vitest';
import { KERNELS, KERNEL_LIST, blocksFor, kernelAI, kernelRooflinePoints } from '../kernels';

describe('kernel registry', () => {
  it('registers exactly the five v1 kernels with unique ids', () => {
    expect(KERNEL_LIST.map((k) => k.id).sort()).toEqual(
      ['attention', 'conv2d', 'elementwise', 'gemm', 'reduction', 'spmv', 'stencil'],
    );
    expect(Object.keys(KERNELS).length).toBe(KERNEL_LIST.length);
  });

  it('every preset satisfies the kernel paramSpecs (keys present, values within [min, max])', () => {
    for (const k of KERNEL_LIST) {
      expect(k.presets.length).toBeGreaterThan(0);
      for (const preset of k.presets) {
        for (const spec of k.paramSpecs) {
          const v = preset.params[spec.key];
          expect(v, `${k.id}/${preset.id}/${spec.key}`).toBeDefined();
          expect(v).toBeGreaterThanOrEqual(spec.min);
          expect(v).toBeLessThanOrEqual(spec.max);
        }
      }
    }
  });

  it('paramSpec defaults are within range; defaultPrecision is supported', () => {
    for (const k of KERNEL_LIST) {
      for (const spec of k.paramSpecs) {
        expect(spec.default).toBeGreaterThanOrEqual(spec.min);
        expect(spec.default).toBeLessThanOrEqual(spec.max);
      }
      expect(k.supportedPrecisions).toContain(k.defaultPrecision);
    }
  });

  it('flops and bytes are positive; naive ≥ tiled traffic (equal only for elementwise)', () => {
    for (const k of KERNEL_LIST) {
      for (const preset of k.presets) {
        const flops = k.flops(preset.params);
        const tiled = k.bytes(preset.params, k.defaultPrecision, 'tiled').dramBytes;
        const naive = k.bytes(preset.params, k.defaultPrecision, 'naive').dramBytes;
        expect(flops).toBeGreaterThan(0);
        expect(tiled).toBeGreaterThan(0);
        if (k.id === 'elementwise') expect(naive).toBe(tiled);
        else expect(naive).toBeGreaterThan(tiled);
      }
    }
  });

  it('kernelAI = flops / dramBytes', () => {
    const ai = kernelAI(KERNELS.stencil, { N: 4096, dims: 2 }, 'fp64', 'tiled');
    expect(ai).toBeCloseTo(0.625, 10);
  });

  it('blocksFor = ceil(workItems / threadsPerBlock)', () => {
    expect(blocksFor(KERNELS.stencil, { N: 4096, dims: 2 }, 256)).toBe(65_536);
    expect(blocksFor(KERNELS.spmv, { N: 1000, density: 0.01 }, 256)).toBe(4); // ceil(1000/256)
  });

  it('kernelRooflinePoints(fp64) yields the six static dots with computed intensities', () => {
    const pts = kernelRooflinePoints('fp64');
    expect(pts.map((p) => p.label)).toEqual(['2D Stencil', '3D Stencil', 'SpMV', 'SAXPY', 'Reduction', 'GEMM 4096³']);
    expect(pts[0].intensity).toBeCloseTo(0.625, 10);
    expect(pts[1].intensity).toBeCloseTo(0.875, 10);
    expect(pts[5].intensity).toBeCloseTo((2 * 4096) / 24, 2); // 341.33
  });

  it('kernelRooflinePoints filters by precision: fp16 gains GEMM + Attn, int8 is GEMM-only', () => {
    const fp16 = kernelRooflinePoints('fp16');
    expect(fp16.map((p) => p.label)).toEqual(['SAXPY', 'Reduction', 'GEMM 4096³', 'Attn 4k']);
    expect(fp16[3].intensity).toBe(2048); // flash S/bpe
    const int8 = kernelRooflinePoints('int8');
    expect(int8.map((p) => p.label)).toEqual(['GEMM 4096³']);
    expect(int8[0].intensity).toBeCloseTo((2 * 4096) / 3, 2); // 2730.67
  });

  it('every static roofline dot lies within the chart X domain for every supported precision', () => {
    // Must match the XAxis domain in src/learn/RooflineChart.tsx
    const X_MIN = 0.05;
    const X_MAX = 5000;
    for (const prec of ['fp64', 'fp32', 'fp16', 'int8'] as const) {
      for (const pt of kernelRooflinePoints(prec)) {
        expect(pt.intensity, `${pt.label} @ ${prec}`).toBeGreaterThanOrEqual(X_MIN);
        expect(pt.intensity).toBeLessThanOrEqual(X_MAX);
      }
    }
  });
});
