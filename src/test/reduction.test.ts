// src/test/reduction.test.ts
import { describe, it, expect } from 'vitest';
import { reduction, REDUCTION_BLOCK } from '../kernels/reduction';

describe('reduction kernel (sum of N)', () => {
  it('block-size model constant is 256 until Phase 3 makes it a real parameter', () => {
    expect(REDUCTION_BLOCK).toBe(256);
  });

  // Hand-computed: N=1024 → flops = 1023
  // tiled fp32: (1024 + 2·ceil(1024/256))·4 = (1024 + 8)·4 = 4,128
  // naive fp32: pairwise tree in global memory = 3·(1024−1)·4 = 12,276
  it('fp32: hand-computed flops and bytes at N=1024', () => {
    const p = { N: 1024 };
    expect(reduction.flops(p)).toBe(1_023);
    expect(reduction.bytes(p, 'fp32', 'tiled').dramBytes).toBe(4_128);
    expect(reduction.bytes(p, 'fp32', 'naive').dramBytes).toBe(12_276);
  });

  // Hand-computed: N=1000 (not divisible by 256) → ceil(1000/256) = 4
  // tiled fp64: (1000 + 8)·8 = 8,064
  it('fp64: ceil on partial final block at N=1000', () => {
    expect(reduction.bytes({ N: 1000 }, 'fp64', 'tiled').dramBytes).toBe(8_064);
  });

  it('tiled AI ≈ 1/bpe for large N; naive costs 3× the traffic', () => {
    const p = { N: 134_217_728 };
    const tiled = reduction.flops(p) / reduction.bytes(p, 'fp32', 'tiled').dramBytes;
    const naive = reduction.flops(p) / reduction.bytes(p, 'fp32', 'naive').dramBytes;
    expect(tiled).toBeCloseTo(0.248, 2);
    expect(naive).toBeCloseTo(1 / 12, 3);
  });

  it('workItems = N', () => {
    expect(reduction.workItems({ N: 1024 })).toBe(1_024);
  });
});
