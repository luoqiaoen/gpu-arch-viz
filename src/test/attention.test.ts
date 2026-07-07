// src/test/attention.test.ts
import { describe, it, expect } from 'vitest';
import { attention } from '../kernels/attention';

describe('attention kernel (flash = tiled, naive = materialized scores)', () => {
  // Hand-computed: S=1024, d=64, H=1 → flops = 4·1024²·64 = 268,435,456
  // flash fp16 = 4·1024·64·2 = 524,288 → AI = 512 = S/bpe exactly
  // naive fp16 = (4·1024² + 4·1024·64)·2 = (4,194,304 + 262,144)·2 = 8,912,896
  it('S=1024, d=64, H=1: hand-computed flops and bytes (fp16)', () => {
    const p = { S: 1024, dHead: 64, H: 1 };
    expect(attention.flops(p)).toBe(268_435_456);
    expect(attention.bytes(p, 'fp16', 'tiled').dramBytes).toBe(524_288);
    expect(attention.bytes(p, 'fp16', 'naive').dramBytes).toBe(8_912_896);
    expect(attention.flops(p) / attention.bytes(p, 'fp16', 'tiled').dramBytes).toBe(512);
  });

  // Hand-computed: S=256, d=128, H=2, fp32 → flops = 4·2·256²·128 = 67,108,864
  // flash = 2·4·256·128·4 = 1,048,576
  // naive = 2·(4·256² + 4·256·128)·4 = 2·(262,144 + 131,072)·4 = 3,145,728
  it('S=256, d=128, H=2: hand-computed bytes (fp32)', () => {
    const p = { S: 256, dHead: 128, H: 2 };
    expect(attention.flops(p)).toBe(67_108_864);
    expect(attention.bytes(p, 'fp32', 'tiled').dramBytes).toBe(1_048_576);
    expect(attention.bytes(p, 'fp32', 'naive').dramBytes).toBe(3_145_728);
  });

  it('flash AI = S/bpe grows with S; naive AI = S·d/((S+d)·bpe) caps near d/bpe', () => {
    const p = { S: 4096, dHead: 128, H: 32 };
    expect(attention.flops(p) / attention.bytes(p, 'fp16', 'tiled').dramBytes).toBe(2048);
    expect(attention.flops(p) / attention.bytes(p, 'fp16', 'naive').dramBytes).toBeCloseTo(62.06, 1);
  });

  it('AI is invariant in H (heads scale flops and bytes equally)', () => {
    const ai = (H: number) => {
      const p = { S: 1024, dHead: 64, H };
      return attention.flops(p) / attention.bytes(p, 'fp16', 'naive').dramBytes;
    };
    expect(ai(8)).toBe(ai(1));
  });

  it('workItems = H·S·dHead', () => {
    expect(attention.workItems({ S: 4096, dHead: 128, H: 32 })).toBe(16_777_216);
  });
});
