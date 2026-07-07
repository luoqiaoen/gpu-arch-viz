// src/test/spmv.test.ts
import { describe, it, expect } from 'vitest';
import { spmv, spmvNnz } from '../kernels/spmv';

describe('spmv kernel (CSR, int32 indices)', () => {
  // Hand-computed: N=1000, density=0.01 → nnz = 10,000; flops = 20,000
  // tiled fp64: 10,000·(8+4) + 1001·4 + 1000·8 + 1000·8 = 120,000 + 4,004 + 8,000 + 8,000 = 140,004
  // naive fp64: 10,000·(8+4+8) + 1001·4 + 1000·8 = 200,000 + 4,004 + 8,000 = 212,004
  it('fp64: hand-computed flops and bytes at N=1000, density=0.01', () => {
    const p = { N: 1000, density: 0.01 };
    expect(spmvNnz(p)).toBe(10_000);
    expect(spmv.flops(p)).toBe(20_000);
    expect(spmv.bytes(p, 'fp64', 'tiled').dramBytes).toBe(140_004);
    expect(spmv.bytes(p, 'fp64', 'naive').dramBytes).toBe(212_004);
  });

  // Hand-computed: N=100, density=0.1 → nnz = 1,000; flops = 2,000
  // tiled fp32: 1,000·(4+4) + 101·4 + 100·4 + 100·4 = 8,000 + 404 + 400 + 400 = 9,204
  it('fp32: hand-computed bytes at N=100, density=0.1', () => {
    const p = { N: 100, density: 0.1 };
    expect(spmv.bytes(p, 'fp32', 'tiled').dramBytes).toBe(9_204);
  });

  it('fp32 tiled AI approaches the textbook 2/(bpe+4) = 0.25 cap for large nnz', () => {
    const p = { N: 100_000, density: 0.001 }; // nnz = 10^7
    const ai = spmv.flops(p) / spmv.bytes(p, 'fp32', 'tiled').dramBytes;
    expect(ai).toBeGreaterThan(0.24);
    expect(ai).toBeLessThan(0.25); // can never reach it — this kernel is never compute-bound
  });

  it('workItems = one row per thread (CSR-scalar)', () => {
    expect(spmv.workItems({ N: 100_000, density: 0.001 })).toBe(100_000);
  });
});
