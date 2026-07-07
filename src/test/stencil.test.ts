// src/test/stencil.test.ts
import { describe, it, expect } from 'vitest';
import { stencil } from '../kernels/stencil';

describe('stencil kernel', () => {
  // Hand-computed: N=4096, dims=2 → cells = 16,777,216
  // flops = 2·5·16,777,216 = 167,772,160
  // tiled bytes (fp64) = 2·16,777,216·8 = 268,435,456 → AI = 0.625 exactly
  // naive bytes (fp64) = 6·16,777,216·8 = 805,306,368
  it('2D fp64: hand-computed flops and bytes', () => {
    const p = { N: 4096, dims: 2 };
    expect(stencil.flops(p)).toBe(167_772_160);
    expect(stencil.bytes(p, 'fp64', 'tiled').dramBytes).toBe(268_435_456);
    expect(stencil.bytes(p, 'fp64', 'naive').dramBytes).toBe(805_306_368);
  });

  // Hand-computed: N=64, dims=3 → cells = 262,144
  // flops = 2·7·262,144 = 3,670,016
  // tiled bytes (fp32) = 2·262,144·4 = 2,097,152 → AI = 1.75 = 7/4
  it('3D fp32: hand-computed flops and bytes', () => {
    const p = { N: 64, dims: 3 };
    expect(stencil.flops(p)).toBe(3_670_016);
    expect(stencil.bytes(p, 'fp32', 'tiled').dramBytes).toBe(2_097_152);
    expect(stencil.bytes(p, 'fp32', 'naive').dramBytes).toBe(8_388_608); // 8·262,144·4
  });

  it('tiled AI = points/bpe: 0.625 for 2D fp64, 0.875 for 3D fp64', () => {
    const ai2d = stencil.flops({ N: 4096, dims: 2 }) / stencil.bytes({ N: 4096, dims: 2 }, 'fp64', 'tiled').dramBytes;
    const ai3d = stencil.flops({ N: 512, dims: 3 }) / stencil.bytes({ N: 512, dims: 3 }, 'fp64', 'tiled').dramBytes;
    expect(ai2d).toBeCloseTo(0.625, 10);
    expect(ai3d).toBeCloseTo(0.875, 10);
  });

  it('workItems = N^dims', () => {
    expect(stencil.workItems({ N: 4096, dims: 2 })).toBe(16_777_216);
    expect(stencil.workItems({ N: 512, dims: 3 })).toBe(134_217_728);
  });
});
