// src/test/elementwise.test.ts
import { describe, it, expect } from 'vitest';
import { elementwise } from '../kernels/elementwise';

describe('elementwise kernel (SAXPY: y = a·x + y)', () => {
  // Hand-computed: N=1024 → flops = 2,048; fp32 bytes = 3·1024·4 = 12,288 → AI = 1/6
  it('fp32: hand-computed flops and bytes at N=1024', () => {
    const p = { N: 1024 };
    expect(elementwise.flops(p)).toBe(2_048);
    expect(elementwise.bytes(p, 'fp32', 'tiled').dramBytes).toBe(12_288);
  });

  // Hand-computed: N=1000, fp16 → bytes = 3·1000·2 = 6,000
  it('fp16: hand-computed bytes at N=1000', () => {
    expect(elementwise.bytes({ N: 1000 }, 'fp16', 'tiled').dramBytes).toBe(6_000);
  });

  it('naive equals tiled exactly — streaming kernels have no reuse to exploit', () => {
    const p = { N: 134_217_728 };
    expect(elementwise.bytes(p, 'fp32', 'naive').dramBytes).toBe(elementwise.bytes(p, 'fp32', 'tiled').dramBytes);
  });

  it('AI = 2/(3·bpe): 0.167 fp32, 0.083 fp64', () => {
    const p = { N: 1_048_576 };
    expect(elementwise.flops(p) / elementwise.bytes(p, 'fp32', 'tiled').dramBytes).toBeCloseTo(2 / 12, 10);
    expect(elementwise.flops(p) / elementwise.bytes(p, 'fp64', 'tiled').dramBytes).toBeCloseTo(2 / 24, 10);
  });

  it('workItems = N', () => {
    expect(elementwise.workItems({ N: 1_048_576 })).toBe(1_048_576);
  });
});
