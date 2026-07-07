// src/test/gemm.test.ts
import { describe, it, expect } from 'vitest';
import { gemm } from '../kernels/gemm';

describe('gemm kernel', () => {
  // Hand-computed: M=N=K=64 → flops = 2·64³ = 524,288
  // tiled fp32 = 3·(64·64)·4 = 49,152
  // naive fp32 = (2·64³ + 64²)·4 = (524,288 + 4,096)·4 = 2,113,536
  it('square 64³: hand-computed flops and bytes (fp32)', () => {
    const p = { M: 64, N: 64, K: 64 };
    expect(gemm.flops(p)).toBe(524_288);
    expect(gemm.bytes(p, 'fp32', 'tiled').dramBytes).toBe(49_152);
    expect(gemm.bytes(p, 'fp32', 'naive').dramBytes).toBe(2_113_536);
  });

  // Hand-computed: M=128, N=64, K=32 → flops = 2·128·64·32 = 524,288
  // tiled fp16 = (128·32 + 32·64 + 128·64)·2 = (4,096 + 2,048 + 8,192)·2 = 28,672
  it('rectangular 128×64×32: hand-computed flops and tiled bytes (fp16)', () => {
    const p = { M: 128, N: 64, K: 32 };
    expect(gemm.flops(p)).toBe(524_288);
    expect(gemm.bytes(p, 'fp16', 'tiled').dramBytes).toBe(28_672);
  });

  it('square tiled AI = 2N/(3·bpe): ≈1365.33 fp16, ≈341.33 fp64 at 4096³', () => {
    const p = { M: 4096, N: 4096, K: 4096 };
    expect(gemm.flops(p) / gemm.bytes(p, 'fp16', 'tiled').dramBytes).toBeCloseTo((2 * 4096) / 6, 2);
    expect(gemm.flops(p) / gemm.bytes(p, 'fp64', 'tiled').dramBytes).toBeCloseTo((2 * 4096) / 24, 2);
  });

  it('naive AI approaches the 1/bpe streaming floor (fp32 → ≈0.25)', () => {
    const p = { M: 512, N: 512, K: 4096 };
    expect(gemm.flops(p) / gemm.bytes(p, 'fp32', 'naive').dramBytes).toBeCloseTo(0.25, 3);
  });

  it('workItems = M·N', () => {
    expect(gemm.workItems({ M: 128, N: 64, K: 32 })).toBe(8_192);
  });
});
