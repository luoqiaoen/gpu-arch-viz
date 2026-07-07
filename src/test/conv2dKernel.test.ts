// src/test/conv2dKernel.test.ts
import { describe, it, expect } from 'vitest';
import { conv2d } from '../kernels/conv2d';
import { convBytesNaive, convBytesTiled, convFlops, type ConvPrecision } from '../lib/convolutionAI';

const PRECISIONS: ConvPrecision[] = ['fp32', 'fp16', 'int8'];

describe('conv2d kernel adapter', () => {
  it('adapter output is identical to lib/convolutionAI for every preset × precision × cache model', () => {
    for (const preset of conv2d.presets) {
      const p = preset.params;
      const libParams = { imageW: p.imageW, imageH: p.imageH, kSize: p.kSize, cIn: p.cIn, cOut: p.cOut };
      expect(conv2d.flops(p)).toBe(convFlops(libParams));
      for (const prec of PRECISIONS) {
        expect(conv2d.bytes(p, prec, 'tiled').dramBytes).toBe(convBytesTiled(libParams, prec));
        expect(conv2d.bytes(p, prec, 'naive').dramBytes).toBe(convBytesNaive(libParams, prec));
      }
    }
  });

  // Spec anchor: 3×3 grayscale @1080p fp32 tiled → AI ≈ 2.25
  it('3×3 @1080p fp32 tiled AI ≈ 2.25', () => {
    const p = { imageW: 1920, imageH: 1080, kSize: 3, cIn: 1, cOut: 1 };
    expect(conv2d.flops(p) / conv2d.bytes(p, 'fp32', 'tiled').dramBytes).toBeCloseTo(2.25, 2);
  });

  it('conv presets never join the static roofline dots (dynamic calculator sync owns them)', () => {
    for (const preset of conv2d.presets) {
      expect(preset.rooflineDot).toBe(false);
    }
  });

  it('fp64 is rejected — the conv lib has no fp64 path', () => {
    const p = { imageW: 1920, imageH: 1080, kSize: 3, cIn: 1, cOut: 1 };
    expect(() => conv2d.bytes(p, 'fp64', 'tiled')).toThrow();
    expect(conv2d.supportedPrecisions).not.toContain('fp64');
  });

  it('workItems = W·H·cOut', () => {
    expect(conv2d.workItems({ imageW: 1920, imageH: 1080, kSize: 3, cIn: 1, cOut: 4 })).toBe(1920 * 1080 * 4);
  });
});
