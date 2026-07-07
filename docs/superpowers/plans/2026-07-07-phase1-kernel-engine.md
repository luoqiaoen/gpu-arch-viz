# Phase 1: Kernel Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make kernels first-class parametric objects (Conv2D, Stencil, SpMV, Elementwise, Reduction) so every arithmetic-intensity number in the app traces to a formula; rewire the two HPC/imaging workloads and the static roofline dots to derive from them.

**Architecture:** New `src/kernels/` module with a shared `KernelModel` interface (pure functions: `flops`, `bytes`, `workItems`). Conv2D *wraps* the untouched `src/lib/convolutionAI.ts`. A registry (`src/kernels/index.ts`) exposes lookup, `kernelAI`, `blocksFor`, and `kernelRooflinePoints`. `src/data/workloads.ts` binds two workloads to kernel presets and folds AI at module load; `WORKLOAD_POINTS` in `src/lib/roofline.ts` is deleted in favor of registry-derived dots.

**Tech Stack:** TypeScript + Vite, Vitest (`npm test` = `vitest run`), React 18 (one small component edit), Zustand untouched.

**Spec:** `docs/superpowers/specs/2026-07-06-phase1-kernel-engine-design.md`

## Global Constraints

- FLOP convention: 1 FMA = 2 FLOPs, everywhere.
- Bytes per element: fp64 = 8, fp32 = 4, fp16 = 2, int8 = 1 (single `BPE` map in `src/kernels/types.ts`).
- `tiled` = ideal on-chip reuse (minimum DRAM traffic); `naive` = zero on-chip reuse. All byte models are DRAM-traffic models.
- Kernels are pure synchronous functions of params — no state, no async, no rounding beyond what's specified.
- **Never modify:** `src/lib/convolutionAI.ts`, `src/learn/ConvolutionCalc.tsx`, `src/test/convolutionAI.test.ts`. Conv behavior must stay bit-identical.
- No UI layout changes; the only component edit is the `RooflineChart.tsx` data-source swap (Task 8).
- Every commit: `npx tsc --noEmit` clean and `npm test` green.
- Commit messages end with: `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`

## File Structure

```
src/kernels/types.ts        # Precision, CacheModel, BPE, Traffic, ParamSpec, Params, KernelPreset, KernelModel
src/kernels/stencil.ts      # 2D/3D Jacobi
src/kernels/spmv.ts         # CSR sparse matrix-vector
src/kernels/elementwise.ts  # SAXPY
src/kernels/reduction.ts    # sum of N
src/kernels/conv2d.ts       # adapter over lib/convolutionAI.ts
src/kernels/index.ts        # KERNELS, KERNEL_LIST, kernelAI, blocksFor, kernelRooflinePoints
src/test/stencil.test.ts  spmv.test.ts  elementwise.test.ts  reduction.test.ts  conv2dKernel.test.ts  kernels.test.ts
```

Modified: `src/data/workloads.ts`, `src/lib/roofline.ts`, `src/learn/RooflineChart.tsx`, `src/test/workloads.test.ts`, `src/test/roofline.test.ts`, `src/test/CompareTable.test.tsx` (one stale comment), `README.md`.

**Pre-computed verdict audit (Task 8 context):** `CompareTable.tsx:110-114` computes every bottleneck verdict against the FP32 ceiling. FP32 ridge points across all ten GPUs range 14.1 (MI210) to 104.7 (L40). The AI shifts (fp64-sim 2 → 0.625, fp32-imaging 1 → 2.25) stay far below every ridge → all verdicts remain "memory". **Zero verdict flips expected.** If a flip appears, that's a bug in the new code, not a modeling outcome.

---

### Task 1: Kernel types + Stencil

**Files:**
- Create: `src/kernels/types.ts`
- Create: `src/kernels/stencil.ts`
- Test: `src/test/stencil.test.ts`

**Interfaces:**
- Consumes: nothing.
- Produces: everything in `types.ts` below (all later tasks import from it), and `stencil: KernelModel` with preset ids `'stencil-2d'`, `'stencil-3d'`.

- [ ] **Step 1: Write the failing test**

```typescript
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run src/test/stencil.test.ts`
Expected: FAIL — `Cannot find module '../kernels/stencil'`

- [ ] **Step 3: Write the implementation**

```typescript
// src/kernels/types.ts
export type Precision = 'fp64' | 'fp32' | 'fp16' | 'int8';
export type CacheModel = 'naive' | 'tiled';

export const BPE: Record<Precision, number> = { fp64: 8, fp32: 4, fp16: 2, int8: 1 };

export interface Traffic {
  dramBytes: number; // Phase 4 adds optional per-level fields (l2Bytes, smemBytes) non-breaking
}

export interface ParamSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
  scale: 'linear' | 'log'; // Phase 2 renders sliders/sweeps from this
  unit?: string;
}

export type Params = Record<string, number>;

export interface KernelPreset {
  id: string;
  label: string;
  params: Params;
  rooflineDot?: boolean; // include in the Learn-view static roofline dot set
  color?: string;
}

export interface KernelModel {
  id: string;
  label: string;
  description: string;
  paramSpecs: ParamSpec[];
  presets: KernelPreset[]; // presets[0] is the default
  supportedPrecisions: Precision[];
  defaultPrecision: Precision;
  flops(p: Params): number;
  bytes(p: Params, prec: Precision, cache: CacheModel): Traffic;
  workItems(p: Params): number; // total parallel work items (≈ threads); Phase 3 contract
}
```

```typescript
// src/kernels/stencil.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

// 5-point von Neumann star in 2D, 7-point in 3D.
function points(dims: number): number {
  return dims === 3 ? 7 : 5;
}

function cells(p: Params): number {
  return p.N ** p.dims;
}

export function stencilFlops(p: Params): number {
  return 2 * points(p.dims) * cells(p);
}

/** tiled: grid read once + written once (coefficients register-resident, boundary ignored).
 *  naive: every neighbor fetched from DRAM → points reads + 1 write per cell. */
export function stencilBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const factor = cache === 'tiled' ? 2 : points(p.dims) + 1;
  return { dramBytes: factor * cells(p) * BPE[prec] };
}

export const stencil: KernelModel = {
  id: 'stencil',
  label: 'Stencil (Jacobi)',
  description:
    'One Jacobi sweep over an N^dims grid: each cell becomes a weighted sum of its von Neumann neighbors (5-point star in 2D, 7-point in 3D). The PDE-solver workhorse — arithmetic intensity is capped at points/bpe no matter how large the grid.',
  paramSpecs: [
    { key: 'N', label: 'Grid edge N', min: 256, max: 8192, step: 256, default: 4096, scale: 'log', unit: 'cells' },
    { key: 'dims', label: 'Dimensions', min: 2, max: 3, step: 1, default: 2, scale: 'linear' },
  ],
  presets: [
    { id: 'stencil-2d', label: '2D Stencil', params: { N: 4096, dims: 2 }, rooflineDot: true },
    { id: 'stencil-3d', label: '3D Stencil', params: { N: 512, dims: 3 }, rooflineDot: true },
  ],
  supportedPrecisions: ['fp64', 'fp32'],
  defaultPrecision: 'fp64',
  flops: stencilFlops,
  bytes: stencilBytes,
  workItems: cells,
};
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `npx vitest run src/test/stencil.test.ts` → PASS (4 tests)
Run: `npx tsc --noEmit` → clean

- [ ] **Step 5: Commit**

```bash
git add src/kernels/types.ts src/kernels/stencil.ts src/test/stencil.test.ts
git commit -m "feat: kernel engine types + stencil (Jacobi) kernel model

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: SpMV kernel

**Files:**
- Create: `src/kernels/spmv.ts`
- Test: `src/test/spmv.test.ts`

**Interfaces:**
- Consumes: `src/kernels/types.ts` (`KernelModel`, `Params`, `Precision`, `CacheModel`, `Traffic`, `BPE`).
- Produces: `spmv: KernelModel` with preset id `'spmv-1e5'`; helper `spmvNnz(p: Params): number`.

- [ ] **Step 1: Write the failing test**

```typescript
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run src/test/spmv.test.ts`
Expected: FAIL — `Cannot find module '../kernels/spmv'`

- [ ] **Step 3: Write the implementation**

```typescript
// src/kernels/spmv.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

const IDX_BYTES = 4; // int32 column indices and row pointers

export function spmvNnz(p: Params): number {
  return Math.round(p.density * p.N * p.N);
}

export function spmvFlops(p: Params): number {
  return 2 * spmvNnz(p);
}

/** tiled: x vector cached perfectly (read once). naive: x gathered from DRAM per nonzero. */
export function spmvBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const bpe = BPE[prec];
  const nnz = spmvNnz(p);
  const rowPtrs = (p.N + 1) * IDX_BYTES;
  const y = p.N * bpe;
  const dramBytes =
    cache === 'tiled'
      ? nnz * (bpe + IDX_BYTES) + rowPtrs + p.N * bpe + y
      : nnz * (bpe + IDX_BYTES + bpe) + rowPtrs + y;
  return { dramBytes };
}

export const spmv: KernelModel = {
  id: 'spmv',
  label: 'SpMV (CSR)',
  description:
    'Sparse matrix-vector multiply y = A·x with A in CSR format (int32 indices). Index metadata caps arithmetic intensity below 2/(bpe+4) regardless of density — this kernel can never be compute-bound on any GPU.',
  paramSpecs: [
    { key: 'N', label: 'Matrix edge N', min: 10_000, max: 1_000_000, step: 10_000, default: 100_000, scale: 'log', unit: 'rows' },
    { key: 'density', label: 'Density', min: 0.0001, max: 0.1, step: 0.0001, default: 0.001, scale: 'log' },
  ],
  presets: [{ id: 'spmv-1e5', label: 'SpMV', params: { N: 100_000, density: 0.001 }, rooflineDot: true }],
  supportedPrecisions: ['fp64', 'fp32'],
  defaultPrecision: 'fp64',
  flops: spmvFlops,
  bytes: spmvBytes,
  workItems: (p) => p.N,
};
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `npx vitest run src/test/spmv.test.ts` → PASS (4 tests)
Run: `npx tsc --noEmit` → clean

- [ ] **Step 5: Commit**

```bash
git add src/kernels/spmv.ts src/test/spmv.test.ts
git commit -m "feat: SpMV (CSR) kernel model — index metadata caps AI below 2/(bpe+4)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: Elementwise (SAXPY) kernel

**Files:**
- Create: `src/kernels/elementwise.ts`
- Test: `src/test/elementwise.test.ts`

**Interfaces:**
- Consumes: `src/kernels/types.ts`.
- Produces: `elementwise: KernelModel` with preset id `'saxpy-128m'`.

- [ ] **Step 1: Write the failing test**

```typescript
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run src/test/elementwise.test.ts`
Expected: FAIL — `Cannot find module '../kernels/elementwise'`

- [ ] **Step 3: Write the implementation**

```typescript
// src/kernels/elementwise.ts
import { BPE, type KernelModel, type Params, type Precision, type Traffic } from './types';

export function saxpyFlops(p: Params): number {
  return 2 * p.N;
}

/** Read x, read y, write y. Identical for both cache models: streaming data has no reuse. */
export function saxpyBytes(p: Params, prec: Precision): Traffic {
  return { dramBytes: 3 * p.N * BPE[prec] };
}

export const elementwise: KernelModel = {
  id: 'elementwise',
  label: 'Elementwise (SAXPY)',
  description:
    'y = a·x + y over N elements — the arithmetic-intensity floor. Every byte is touched exactly once, so caches cannot help: tiled and naive traffic are identical, and AI is pinned at 2/(3·bpe).',
  paramSpecs: [
    { key: 'N', label: 'Elements N', min: 1_048_576, max: 1_073_741_824, step: 1_048_576, default: 134_217_728, scale: 'log', unit: 'elements' },
  ],
  presets: [{ id: 'saxpy-128m', label: 'SAXPY', params: { N: 134_217_728 }, rooflineDot: true }],
  supportedPrecisions: ['fp64', 'fp32', 'fp16'],
  defaultPrecision: 'fp32',
  flops: saxpyFlops,
  bytes: (p, prec) => saxpyBytes(p, prec),
  workItems: (p) => p.N,
};
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `npx vitest run src/test/elementwise.test.ts` → PASS (5 tests)
Run: `npx tsc --noEmit` → clean

- [ ] **Step 5: Commit**

```bash
git add src/kernels/elementwise.ts src/test/elementwise.test.ts
git commit -m "feat: elementwise SAXPY kernel model — the AI floor, immune to caching

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: Reduction kernel

**Files:**
- Create: `src/kernels/reduction.ts`
- Test: `src/test/reduction.test.ts`

**Interfaces:**
- Consumes: `src/kernels/types.ts`.
- Produces: `reduction: KernelModel` with preset id `'reduce-128m'`; exported model constant `REDUCTION_BLOCK = 256`.

- [ ] **Step 1: Write the failing test**

```typescript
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run src/test/reduction.test.ts`
Expected: FAIL — `Cannot find module '../kernels/reduction'`

- [ ] **Step 3: Write the implementation**

```typescript
// src/kernels/reduction.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

/** Traffic-model block size; becomes a real launch parameter in Phase 3. */
export const REDUCTION_BLOCK = 256;

export function reductionFlops(p: Params): number {
  return p.N - 1; // summing N numbers takes N−1 adds
}

/** tiled: one shared-memory tree pass — read N, write ⌈N/B⌉ partials, read them back (final pass negligible).
 *  naive: pairwise tree in global memory — N−1 adds × (2 reads + 1 write). */
export function reductionBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const bpe = BPE[prec];
  const dramBytes =
    cache === 'tiled'
      ? (p.N + 2 * Math.ceil(p.N / REDUCTION_BLOCK)) * bpe
      : 3 * (p.N - 1) * bpe;
  return { dramBytes };
}

export const reduction: KernelModel = {
  id: 'reduction',
  label: 'Reduction (sum)',
  description:
    'Sum of N elements. Bandwidth-bound with a log-pass subtlety: a shared-memory tree keeps DRAM traffic at ~N·bpe, while a global-memory pairwise tree pays 3× — same FLOPs, triple the bytes.',
  paramSpecs: [
    { key: 'N', label: 'Elements N', min: 1_048_576, max: 1_073_741_824, step: 1_048_576, default: 134_217_728, scale: 'log', unit: 'elements' },
  ],
  presets: [{ id: 'reduce-128m', label: 'Reduction', params: { N: 134_217_728 }, rooflineDot: true }],
  supportedPrecisions: ['fp64', 'fp32', 'fp16'],
  defaultPrecision: 'fp32',
  flops: reductionFlops,
  bytes: reductionBytes,
  workItems: (p) => p.N,
};
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `npx vitest run src/test/reduction.test.ts` → PASS (5 tests)
Run: `npx tsc --noEmit` → clean

- [ ] **Step 5: Commit**

```bash
git add src/kernels/reduction.ts src/test/reduction.test.ts
git commit -m "feat: reduction kernel model — smem tree vs 3x-traffic global tree

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: Conv2D adapter

**Files:**
- Create: `src/kernels/conv2d.ts`
- Test: `src/test/conv2dKernel.test.ts`
- **Do NOT touch** `src/lib/convolutionAI.ts` or `src/test/convolutionAI.test.ts`.

**Interfaces:**
- Consumes: `src/kernels/types.ts`; from `src/lib/convolutionAI.ts`: `convFlops(p: ConvParams): number`, `convBytesTiled(p, prec: ConvPrecision): number`, `convBytesNaive(p, prec): number`, `CONV_OPS: ConvOp[]` (ids `'k3' | 'k7' | 'k11' | 'k15'`, each with `kSize`, `cIn: 1`, `cOut: 1`, `label`, `color`).
- Produces: `conv2d: KernelModel` with preset ids `'k3'`, `'k7'`, `'k11'`, `'k15'` (all `rooflineDot: false`) at 1920×1080.

- [ ] **Step 1: Write the failing test**

```typescript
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run src/test/conv2dKernel.test.ts`
Expected: FAIL — `Cannot find module '../kernels/conv2d'`

- [ ] **Step 3: Write the implementation**

```typescript
// src/kernels/conv2d.ts
import {
  CONV_OPS,
  convBytesNaive,
  convBytesTiled,
  convFlops,
  type ConvParams,
  type ConvPrecision,
} from '../lib/convolutionAI';
import type { CacheModel, KernelModel, Params, Precision, Traffic } from './types';

function toConvParams(p: Params): ConvParams {
  return { imageW: p.imageW, imageH: p.imageH, kSize: p.kSize, cIn: p.cIn, cOut: p.cOut };
}

function toConvPrecision(prec: Precision): ConvPrecision {
  if (prec === 'fp64') throw new Error('conv2d: fp64 is not supported by the convolution model');
  return prec;
}

function conv2dBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const fn = cache === 'tiled' ? convBytesTiled : convBytesNaive;
  return { dramBytes: fn(toConvParams(p), toConvPrecision(prec)) };
}

export const conv2d: KernelModel = {
  id: 'conv2d',
  label: '2D Convolution',
  description:
    'K×K convolution over a W×H image with Cin→Cout channels. Tiled reuse lifts AI toward K²·2/(2·bpe); the naive variant re-reads every input patch from DRAM and stays memory-bound forever. Wraps the existing convolution model unchanged.',
  paramSpecs: [
    { key: 'imageW', label: 'Image width', min: 256, max: 8192, step: 16, default: 1920, scale: 'log', unit: 'px' },
    { key: 'imageH', label: 'Image height', min: 256, max: 8192, step: 16, default: 1080, scale: 'log', unit: 'px' },
    { key: 'kSize', label: 'Kernel size K', min: 3, max: 15, step: 2, default: 3, scale: 'linear' },
    { key: 'cIn', label: 'Input channels', min: 1, max: 512, step: 1, default: 1, scale: 'log' },
    { key: 'cOut', label: 'Output channels', min: 1, max: 512, step: 1, default: 1, scale: 'log' },
  ],
  // The roofline already draws conv dots dynamically via the calculator sync — static dots would double-draw.
  presets: CONV_OPS.map((op) => ({
    id: op.id,
    label: op.label,
    params: { imageW: 1920, imageH: 1080, kSize: op.kSize, cIn: op.cIn, cOut: op.cOut },
    rooflineDot: false,
    color: op.color,
  })),
  supportedPrecisions: ['fp32', 'fp16', 'int8'],
  defaultPrecision: 'fp32',
  flops: (p) => convFlops(toConvParams(p)),
  bytes: conv2dBytes,
  workItems: (p) => p.imageW * p.imageH * p.cOut,
};
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `npx vitest run src/test/conv2dKernel.test.ts` → PASS (5 tests)
Run: `npx vitest run src/test/convolutionAI.test.ts` → PASS, **file unmodified** (`git status` must show it untouched)
Run: `npx tsc --noEmit` → clean

- [ ] **Step 5: Commit**

```bash
git add src/kernels/conv2d.ts src/test/conv2dKernel.test.ts
git commit -m "feat: conv2d kernel adapter wrapping lib/convolutionAI unchanged

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: Registry + kernelAI + blocksFor + kernelRooflinePoints

**Files:**
- Create: `src/kernels/index.ts`
- Test: `src/test/kernels.test.ts`

**Interfaces:**
- Consumes: the five kernel modules; `WorkloadPoint` type from `src/lib/roofline.ts` (`{ label: string; intensity: number }`).
- Produces (Tasks 7–8 rely on these exact names):
  - `KERNELS: Record<string, KernelModel>` and `KERNEL_LIST: KernelModel[]`
  - `kernelAI(k: KernelModel, p: Params, prec: Precision, cache: CacheModel): number`
  - `blocksFor(k: KernelModel, p: Params, threadsPerBlock: number): number`
  - `kernelRooflinePoints(precision: Precision): WorkloadPoint[]`

- [ ] **Step 1: Write the failing test**

```typescript
// src/test/kernels.test.ts
import { describe, it, expect } from 'vitest';
import { KERNELS, KERNEL_LIST, blocksFor, kernelAI, kernelRooflinePoints } from '../kernels';

describe('kernel registry', () => {
  it('registers exactly the five v1 kernels with unique ids', () => {
    expect(KERNEL_LIST.map((k) => k.id).sort()).toEqual(['conv2d', 'elementwise', 'reduction', 'spmv', 'stencil']);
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

  it('kernelRooflinePoints(fp64) yields the five static dots with computed intensities', () => {
    const pts = kernelRooflinePoints('fp64');
    expect(pts.map((p) => p.label)).toEqual(['2D Stencil', '3D Stencil', 'SpMV', 'SAXPY', 'Reduction']);
    expect(pts[0].intensity).toBeCloseTo(0.625, 10);
    expect(pts[1].intensity).toBeCloseTo(0.875, 10);
  });

  it('kernelRooflinePoints filters by supported precision: fp16 → SAXPY + Reduction, int8 → none', () => {
    expect(kernelRooflinePoints('fp16').map((p) => p.label)).toEqual(['SAXPY', 'Reduction']);
    expect(kernelRooflinePoints('int8')).toEqual([]);
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run src/test/kernels.test.ts`
Expected: FAIL — `Cannot find module '../kernels'`

- [ ] **Step 3: Write the implementation**

```typescript
// src/kernels/index.ts
import type { WorkloadPoint } from '../lib/roofline';
import { conv2d } from './conv2d';
import { elementwise } from './elementwise';
import { reduction } from './reduction';
import { spmv } from './spmv';
import { stencil } from './stencil';
import type { CacheModel, KernelModel, Params, Precision } from './types';

export const KERNEL_LIST: KernelModel[] = [conv2d, stencil, spmv, elementwise, reduction];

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `npx vitest run src/test/kernels.test.ts` → PASS (8 tests)
Run: `npx tsc --noEmit` → clean

- [ ] **Step 5: Commit**

```bash
git add src/kernels/index.ts src/test/kernels.test.ts
git commit -m "feat: kernel registry with kernelAI, blocksFor, kernelRooflinePoints

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: Rewire workloads to kernel bindings

**Files:**
- Modify: `src/data/workloads.ts`
- Test: `src/test/workloads.test.ts` (add cases; existing six tests must pass unchanged)

**Interfaces:**
- Consumes: `KERNELS`, `kernelAI` from `src/kernels`; `Precision`, `CacheModel` from `src/kernels/types`.
- Produces: `Workload` gains `kernelRef?: KernelBinding` and `aiPlaceholder?: boolean`; `KernelBinding = { kernelId: string; presetId: string; precision: Precision; cacheModel: CacheModel }`. `Precision` is now defined in `src/kernels/types.ts` and re-exported from `data/workloads.ts` (existing importers unaffected).

- [ ] **Step 1: Write the failing tests (append inside the existing `describe('workloads')` block)**

```typescript
// src/test/workloads.test.ts — add these imports at the top:
import { KERNELS, kernelAI } from '../kernels';

// … and these cases inside describe('workloads', …):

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

  it('the two AI workloads are flagged as placeholders until v1.5', () => {
    expect(WORKLOADS['fp16-inference'].aiPlaceholder).toBe(true);
    expect(WORKLOADS['matmul-training'].aiPlaceholder).toBe(true);
    expect(WORKLOADS['fp64-sim'].aiPlaceholder).toBeUndefined();
    expect(WORKLOADS['fp32-imaging'].aiPlaceholder).toBeUndefined();
  });
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run src/test/workloads.test.ts`
Expected: FAIL — 4 new tests fail (`kernelRef` undefined, AI still 2/1, no `aiPlaceholder`); 6 existing tests still pass.

- [ ] **Step 3: Modify `src/data/workloads.ts`**

Replace the top of the file (lines 1–13: imports, `Precision` definition, `Workload` interface) with:

```typescript
import { GPU_SPECS, type GpuSpec, type BlockKind } from './gpus';
import { KERNELS, kernelAI } from '../kernels';
import type { CacheModel, Precision } from '../kernels/types';

export type { Precision };

export type WorkloadId = 'fp64-sim' | 'fp32-imaging' | 'fp16-inference' | 'matmul-training';

export interface KernelBinding {
  kernelId: string;
  presetId: string;
  precision: Precision;
  cacheModel: CacheModel;
}

export interface Workload {
  id: WorkloadId;
  label: string;
  description: string;
  activeBlocks: BlockKind[];
  dominantPrecision: Precision;
  arithmeticIntensity: number; // FLOP/byte — folded from kernelRef at module load when present
  kernelRef?: KernelBinding;
  aiPlaceholder?: boolean; // true = hand-assigned estimate until v1.5 lands GEMM/attention
}

function boundAI(ref: KernelBinding): number {
  const k = KERNELS[ref.kernelId];
  const preset = k.presets.find((pr) => pr.id === ref.presetId);
  if (!preset) throw new Error(`workload binding references unknown preset ${ref.kernelId}/${ref.presetId}`);
  return kernelAI(k, preset.params, ref.precision, ref.cacheModel);
}

const FP64_SIM_REF: KernelBinding = { kernelId: 'stencil', presetId: 'stencil-2d', precision: 'fp64', cacheModel: 'tiled' };
const FP32_IMAGING_REF: KernelBinding = { kernelId: 'conv2d', presetId: 'k3', precision: 'fp32', cacheModel: 'tiled' };
```

Then update the four entries in `WORKLOADS` — only the fields shown here change; `label`, `activeBlocks`, `dominantPrecision`, and the first sentences of each `description` stay exactly as they are:

```typescript
  'fp64-sim': {
    // …existing id/label/description/activeBlocks/dominantPrecision unchanged…
    arithmeticIntensity: boundAI(FP64_SIM_REF),   // was: 2
    kernelRef: FP64_SIM_REF,
  },
  'fp32-imaging': {
    // …existing fields unchanged…
    arithmeticIntensity: boundAI(FP32_IMAGING_REF), // was: 1
    kernelRef: FP32_IMAGING_REF,
  },
  'fp16-inference': {
    // …existing fields unchanged, EXCEPT append to description:
    // ' AI is an estimate until the GEMM/attention kernel models land (v1.5).'
    arithmeticIntensity: 100,
    aiPlaceholder: true,
  },
  'matmul-training': {
    // …same description suffix appended…
    arithmeticIntensity: 300,
    aiPlaceholder: true,
  },
```

`precisionThroughput`, `computeUtilization`, and `isBlockActive` are untouched.

- [ ] **Step 4: Run tests to verify they pass**

Run: `npx vitest run src/test/workloads.test.ts` → PASS (10 tests)
Run: `npm test` → all suites green (nothing else asserts the old AI constants — verified during planning)
Run: `npx tsc --noEmit` → clean

- [ ] **Step 5: Commit**

```bash
git add src/data/workloads.ts src/test/workloads.test.ts
git commit -m "feat: bind fp64-sim/fp32-imaging AI to kernel presets; flag AI workloads as placeholders

fp64-sim AI 2 -> 0.625 (2D FP64 Jacobi stencil, tiled)
fp32-imaging AI 1 -> 2.25 (3x3 grayscale conv @1080p, tiled)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 8: Replace WORKLOAD_POINTS with kernel-derived roofline dots

**Files:**
- Modify: `src/lib/roofline.ts` (delete `WORKLOAD_POINTS`, keep `WorkloadPoint`)
- Modify: `src/learn/RooflineChart.tsx:3,93` (data-source swap)
- Modify: `src/test/roofline.test.ts` (drop the stale test)
- Modify: `src/test/CompareTable.test.tsx:56` (stale comment only)

**Interfaces:**
- Consumes: `kernelRooflinePoints(precision)` from Task 6. `RooflinePrec` (`'fp32' | 'fp16' | 'int8' | 'fp64'`) is union-identical to `Precision`, so no cast is needed.
- Produces: nothing new — `WORKLOAD_POINTS` ceases to exist; any future import of it is a compile error.

- [ ] **Step 1: Update the test first**

In `src/test/roofline.test.ts`: change line 2 to drop the deleted symbol, and delete the `'exposes named workload points'` test (lines 23–25) — its replacement already lives in `kernels.test.ts` (Task 6).

```typescript
import { ridgePoint, achievableThroughput, bottleneck } from '../lib/roofline';
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run src/test/roofline.test.ts`
Expected: PASS (7 remaining tests) — but `npx tsc --noEmit` still clean only because `WORKLOAD_POINTS` still exists. Proceed.

- [ ] **Step 3: Delete the constant and swap the chart's source**

In `src/lib/roofline.ts`, delete lines 23–29 (`export const WORKLOAD_POINTS … ];`). Keep the `WorkloadPoint` interface — `src/kernels/index.ts` imports it.

In `src/learn/RooflineChart.tsx`:

Line 3, replace:
```typescript
import { achievableThroughput, WORKLOAD_POINTS } from '../lib/roofline';
```
with:
```typescript
import { achievableThroughput } from '../lib/roofline';
import { kernelRooflinePoints } from '../kernels';
```

Inside the component, after `const activeWl = WORKLOADS[workload];` (line 36), add:
```typescript
  const staticPoints = kernelRooflinePoints(precision);
```

Line 93, replace:
```typescript
            {WORKLOAD_POINTS.map((wp, i) => (
```
with:
```typescript
            {staticPoints.map((wp, i) => (
```

(The `key={wp.label}`, `x={wp.intensity}` body is shape-compatible and stays as-is. Dots now respond to the precision toggle: 5 markers on FP64/FP32, 2 on FP16, 0 on INT8 — conv's dynamic dots still cover INT8.)

In `src/test/CompareTable.test.tsx` line 56, replace the stale comment:
```typescript
    // fp64-sim has arithmeticIntensity=2, both cards are memory-bound at AI=2
```
with:
```typescript
    // fp64-sim AI ≈ 0.625 (2D FP64 stencil, tiled) — both cards are memory-bound
```

- [ ] **Step 4: Run tests + verdict audit**

Run: `npm test` → all suites green.
Run: `npx tsc --noEmit` → clean (proves nothing else imported `WORKLOAD_POINTS`).
Verdict audit: per the pre-computed table in File Structure, zero bottleneck flips expected — `CompareTable.test.tsx` behavior assertions pass unmodified. If any verdict-related test fails, stop and debug; do not update expectations.

- [ ] **Step 5: Commit**

```bash
git add src/lib/roofline.ts src/learn/RooflineChart.tsx src/test/roofline.test.ts src/test/CompareTable.test.tsx
git commit -m "feat: derive static roofline dots from kernel models, precision-aware

Replaces hardcoded WORKLOAD_POINTS (drops FFT / Molecular Dynamics — no
backing kernel). Verdict audit: zero bottleneck flips (all fp32 ridge
points >= 14.1; both new AI values < 2.3).

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 9: README + final verification

**Files:**
- Modify: `README.md` (workload table, Learn-view roofline row, new "Adding a kernel" section)

**Interfaces:** none — documentation of Tasks 1–8.

- [ ] **Step 1: Update the workload table** (README "Workload selector" section)

| Workload | Dominant precision | Arithmetic intensity | Typical bottleneck |
|----------|--------------------|---------------------|-------------------|
| FP64 Scientific Sim | FP64 | 0.625 FLOP/byte (2D FP64 stencil, tiled) | Memory bandwidth |
| FP32 Image Processing | FP32 | 2.25 FLOP/byte (3×3 conv @1080p, tiled) | Memory bandwidth |
| FP16/BF16 AI Inference | FP16 | ~100 FLOP/byte † | Compute (Tensor/MFMA) |
| Dense MatMul Training | FP16 | ~300 FLOP/byte † | Compute (Tensor/MFMA) |

Below the table add: `† Estimate — becomes kernel-derived when the GEMM/attention models land (v1.5).`

- [ ] **Step 2: Update the Learn-view roofline row**

In the Learn-view table, extend the "Roofline model" row's description with: "static kernel dots (2D/3D stencil, SpMV, SAXPY, reduction) computed from the kernel models and filtered by the active precision".

- [ ] **Step 3: Add an "Adding a kernel" section** (after "Adding a GPU")

````markdown
## Adding a kernel

Kernel models live in **`src/kernels/`**. Create `src/kernels/mykernel.ts` exporting a `KernelModel`:

- `flops(p)` / `bytes(p, precision, cacheModel)` — pure formulas; 1 FMA = 2 FLOPs; `tiled` = ideal
  on-chip reuse, `naive` = zero reuse. `bytes` returns `{ dramBytes }`.
- `workItems(p)` — total parallel work items (feeds `blocksFor`).
- `paramSpecs` — every parameter with min/max/step/default/scale (the future Kernel Lab renders these).
- `presets` — at least one; set `rooflineDot: true` to place it on the Learn-view roofline.

Register it in `src/kernels/index.ts` (`KERNEL_LIST`), then add a test file with ≥2 hand-computed
FLOPs/bytes cases (see `src/test/stencil.test.ts` for the pattern). `src/test/kernels.test.ts`
validates registry invariants automatically.
````

- [ ] **Step 4: Final verification**

Run: `npm test` → all suites green
Run: `npx tsc --noEmit` → clean
Run: `git status` → confirm `src/lib/convolutionAI.ts`, `src/learn/ConvolutionCalc.tsx`, `src/test/convolutionAI.test.ts` untouched for the whole branch: `git diff main --stat -- src/lib/convolutionAI.ts src/learn/ConvolutionCalc.tsx src/test/convolutionAI.test.ts` → empty
Run: `npm run dev` → visually confirm Learn view: 5 static dashed markers at FP64/FP32, 2 at FP16, 0 at INT8; conv dots unchanged; Explorer verdicts all "Mem BW ↑" for fp64-sim/fp32-imaging.

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: kernel-derived workload AI values and Adding-a-kernel guide

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```
