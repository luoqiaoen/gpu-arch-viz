# Phase 1 Spec — Kernel Engine

Date: 2026-07-06 · Status: draft for review · Roadmap: [ROADMAP.md](../../../ROADMAP.md) Phase 1

## Goal

Make kernels first-class parametric objects. Every arithmetic-intensity number the app shows must trace to a formula, generalizing the pattern `src/lib/convolutionAI.ts` already established. Ship five kernels (Conv2D, Stencil, SpMV, Elementwise, Reduction), rewire the two HPC/imaging workloads and the roofline dots to derive from them, and label the two AI workloads as placeholders until v1.5 (GEMM + attention).

**Non-goals (scope fence):**
- No Kernel Lab view, no new UI panels — Phase 2.
- No predicted times, no per-GPU ranking — Phase 2.
- No occupancy/grid visualization — Phase 3 (but the `workItems` contract lands now).
- `ConvolutionCalc.tsx` and `lib/convolutionAI.ts` are untouched — the calculator keeps importing the lib directly; bit-identical output is a hard requirement.
- Separable convolution stays a ConvolutionCalc-only feature; the registry exposes dense conv.
- No enum-valued parameters (v1 params are numeric only); consequence: elementwise ships saxpy only, bias+ReLU joins when enum params arrive.

## Interface

New directory `src/kernels/`:

```typescript
// src/kernels/types.ts
export type Precision = 'fp64' | 'fp32' | 'fp16' | 'int8'; // MOVES here from data/workloads.ts
export type CacheModel = 'naive' | 'tiled';

export interface Traffic {
  dramBytes: number;          // Phase 4 adds optional per-level fields (l2Bytes, smemBytes) non-breaking
}

export interface ParamSpec {
  key: string;                // e.g. 'imageW'
  label: string;              // 'Image width'
  min: number;
  max: number;
  step: number;
  default: number;
  scale: 'linear' | 'log';    // Phase 2 renders sliders/sweeps from this
  unit?: string;              // 'px', 'elements'
}

export type Params = Record<string, number>;

export interface KernelPreset {
  id: string;                 // 'k3-1080p'
  label: string;              // '3×3 conv @ 1080p'
  params: Params;
  rooflineDot?: boolean;      // include in the Learn-view roofline dot set
  color?: string;
}

export interface KernelModel {
  id: string;                 // 'conv2d' | 'stencil' | 'spmv' | 'elementwise' | 'reduction'
  label: string;
  description: string;        // one paragraph, teaching-oriented
  paramSpecs: ParamSpec[];
  presets: KernelPreset[];    // presets[0] is the default
  supportedPrecisions: Precision[];
  defaultPrecision: Precision;
  flops(p: Params): number;
  bytes(p: Params, prec: Precision, cache: CacheModel): Traffic;
  workItems(p: Params): number;   // total parallel work items (≈ threads); Phase 3 contract
}
```

```typescript
// src/kernels/index.ts
export const KERNELS: Record<string, KernelModel>;
export const KERNEL_LIST: KernelModel[];                    // display order
export function kernelAI(k: KernelModel, p: Params, prec: Precision, cache: CacheModel): number;
                                                            // flops / bytes.dramBytes
export function blocksFor(k: KernelModel, p: Params, threadsPerBlock: number): number;
                                                            // ceil(workItems / threadsPerBlock); Phase 3 may add per-kernel overrides
```

**Semantics, fixed project-wide:**
- **FLOP convention:** 1 FMA = 2 FLOPs (matches `convolutionAI.ts`).
- **`tiled`** = ideal on-chip reuse: every DRAM-resident operand crosses the DRAM bus the minimum number of times. **`naive`** = zero on-chip reuse: every access that *could* miss goes to DRAM. These are bounds that bracket real kernels; v1.5's attention maps flash→`tiled`, naive-attention→`naive` under the same semantics.
- **bpe** (bytes/element) from `Precision`: fp64 = 8, fp32 = 4, fp16 = 2, int8 = 1.
- Kernels are pure functions of params — no state, no async.

**Type migration:** `Precision` moves to `src/kernels/types.ts`; `data/workloads.ts` re-exports it (`export type { Precision }`) so existing imports (`precisionData.ts`, panels) keep working. This avoids a cycle: workloads will import from kernels, so kernels must not import from workloads.

## Kernel models

All formulas below are the implementation — tests hand-verify them.

### conv2d (port, not rewrite)

`src/kernels/conv2d.ts` **imports** `convFlops`, `convBytesTiled`, `convBytesNaive` from `lib/convolutionAI.ts` and adapts them to `KernelModel`. The lib file does not change.

| | Formula |
|---|---|
| flops | `2·W·H·K²·Cin·Cout` |
| bytes tiled | `(W·H·Cin + K²·Cin·Cout + W·H·Cout)·bpe` |
| bytes naive | `W·H·Cout·(2·K²·Cin + 1)·bpe` |
| workItems | `W·H·Cout` |

Params: `imageW`, `imageH` (256–8192, log), `kSize` (3–15, step 2), `cIn`, `cOut` (1–512, log). Precisions: fp32 (default), fp16, int8. Presets: the four grayscale `CONV_OPS` (3/7/11/15) at 1920×1080 — with `rooflineDot: false`, because the roofline already renders conv dots *dynamically* via the conv-calculator sync; adding static ones would double-draw. Consolidating the two dot paths is Phase 2 work.

Anchor: 3×3, C=1→1, 1920×1080, fp32, tiled → AI = 2·9/(2·4 + ε) ≈ **2.25**.

### stencil (Jacobi sweep)

`points = 5` when `dims = 2` (5-point star), `7` when `dims = 3`. One sweep over an N^dims grid; stencil = conv with `points` taps and no channels, so the FLOP convention lines up.

| | Formula |
|---|---|
| flops | `2·points·N^dims` |
| bytes tiled | `2·N^dims·bpe` (grid read once, written once; coefficients negligible) |
| bytes naive | `(points + 1)·N^dims·bpe` (every neighbor fetched from DRAM) |
| workItems | `N^dims` |

Params: `N` (256–8192, log), `dims` (2–3, step 1). Precisions: fp64 (default), fp32. Presets: 2D 4096² fp64 (roofline dot), 3D 512³ fp64 (roofline dot).

Anchors: AI tiled = `points/bpe` → 2D fp64 = **0.625**, 3D fp64 = **0.875**. Iteration count deliberately omitted: traffic and FLOPs scale linearly with sweeps, AI is invariant.

### spmv (CSR, int32 indices)

`nnz = round(density·R·C)`, index bytes `idx = 4`.

| | Formula |
|---|---|
| flops | `2·nnz` |
| bytes tiled | `nnz·(bpe + idx) + (R+1)·idx + C·bpe + R·bpe` (x vector cached perfectly) |
| bytes naive | `nnz·(bpe + idx + bpe) + (R+1)·idx + R·bpe` (x gathered from DRAM per nonzero) |
| workItems | `R` (CSR-scalar: one row per thread) |

Params: `N` (square, R = C = N, 10⁴–10⁶, log), `density` (10⁻⁴–10⁻¹, log). Precisions: fp64 (default), fp32. Preset: N = 10⁵, density = 10⁻³ (nnz = 10⁷), fp64 (roofline dot).

Anchor: AI tiled → `2/(bpe + idx)` asymptotically → fp32 = **0.25** (reproduces the textbook SpMV number the old hardcoded dot claimed), fp64 = **0.167**. The teaching point: index metadata caps AI regardless of density — this kernel can never be compute-bound.

### elementwise (saxpy: y = a·x + y)

| | Formula |
|---|---|
| flops | `2·N` |
| bytes tiled = naive | `3·N·bpe` (read x, read y, write y) |
| workItems | `N` |

Params: `N` (2²⁰–2³⁰, log). Precisions: fp32 (default), fp64, fp16. Preset: N = 2²⁷ (roofline dot).

`tiled` and `naive` return identical traffic by design — streaming kernels have no reuse to exploit; the UI (Phase 2) will surface "reuse: none possible." Anchor: AI = `2/(3·bpe)` → fp32 = **0.167**.

### reduction (sum of N)

Model constant `B = 256` (threads per block for the traffic model).

| | Formula |
|---|---|
| flops | `N − 1` |
| bytes tiled | `(N + 2·⌈N/B⌉)·bpe` (one shared-memory tree pass: read N, write N/B partials, tiny final pass) |
| bytes naive | `3·(N − 1)·bpe` (pairwise tree in global memory: N−1 adds × [2 reads + 1 write]) |
| workItems | `N` |

Params: `N` (2²⁰–2³⁰, log). Precisions: fp32 (default), fp64, fp16. Preset: N = 2²⁷ (roofline dot).

Anchors: AI tiled ≈ `1/bpe` → fp32 ≈ **0.25**; naive ≈ `1/(3·bpe)` → the log-pass structure costs 3× traffic.

## Integration changes

**`data/workloads.ts`** — `Workload` gains a kernel binding:

```typescript
interface KernelBinding {
  kernelId: string;
  presetId: string;
  precision: Precision;
  cacheModel: CacheModel;
}
// Workload gains: kernelRef?: KernelBinding
```

- `fp64-sim` → stencil, 2D 4096², fp64, tiled (AI 0.625 — was hardcoded 2).
- `fp32-imaging` → conv2d, 3×3 @ 1080p, fp32, tiled (AI 2.25 — was hardcoded 1).
- `fp16-inference` and `matmul-training` keep their constants with a new flag `aiPlaceholder: true`; their `description` strings get a trailing sentence: "AI is an estimate until the GEMM/attention kernel models land (v1.5)."
- `arithmeticIntensity` stays a plain number on the object for consumers, but is **computed at module load** from `kernelRef` when present (kernels are pure/synchronous, so this is a constant fold). A test asserts the folded value equals calling the kernel directly.

**`lib/roofline.ts`** — `WORKLOAD_POINTS` is deleted. Replacement: `kernelRooflinePoints(precision: Precision): WorkloadPoint[]` in `src/kernels/index.ts`, built from every preset with `rooflineDot: true`, evaluated at the given precision when supported (a dot whose kernel doesn't support the active precision is omitted). The static dot set is stencil 2D, stencil 3D, SpMV, saxpy, reduction — five dots, same count as before; FFT and Molecular Dynamics disappear (no backing kernel), and conv dots keep coming from the existing dynamic calculator sync, which this phase does not touch. `RooflineChart.tsx` swaps its static data source; the `{label, intensity}` point shape is unchanged.

**UI touch (minimal):** wherever the two placeholder workloads' AI is user-visible (workload selector description, README workload table), the placeholder wording/footnote appears. No layout changes.

**README:** workload table AI column updated (0.625, 2.25, placeholders marked); "Adding a kernel" section added next to "Adding a GPU."

## Downstream contracts (why the interface looks like this)

- **Phase 2** consumes `paramSpecs` (slider/sweep generation), `presets`, and `kernelAI` — every kernel must fully populate `paramSpecs` now even though no v1 UI reads them.
- **Phase 3** consumes `workItems` + `blocksFor`. v1 keeps the uniform `ceil(workItems/tpb)`; tile-based kernels (GEMM) will need a per-kernel override — the helper stays the single entry point so the override lands without touching callers.
- **Phase 4** reads `Traffic` — adding `l2Bytes`/`smemBytes` as optional fields is non-breaking because no caller destructures beyond `dramBytes`.
- **v1.5** (GEMM, attention) slots into the registry with zero interface change; flash-vs-naive attention is expressible as the existing `CacheModel` axis.

## File layout

```
src/kernels/
  types.ts        conv2d.ts   stencil.ts   spmv.ts   elementwise.ts   reduction.ts   index.ts
src/test/
  stencil.test.ts  spmv.test.ts  elementwise.test.ts  reduction.test.ts  kernels.test.ts
  (workloads.test.ts, roofline.test.ts updated; convolutionAI.test.ts UNTOUCHED)
```

## Test plan

1. **Per-kernel hand-computed cases** — ≥2 param sets per kernel with exact expected `flops`/`dramBytes` (computed by hand in the test comments, not by calling the implementation).
2. **Textbook anchors** — asserted to 3 significant figures: SpMV fp32 tiled → 0.25; stencil 2D fp64 tiled → 0.625; saxpy fp32 → 0.167; reduction fp32 tiled → ~0.25 (large N); conv 3×3 fp32 tiled @1080p → 2.25.
3. **Conv regression** — `convolutionAI.test.ts` and all ConvolutionCalc/roofline-sync tests pass **unmodified**; new adapter test asserts `KERNELS.conv2d.flops/bytes` ≡ direct `lib/convolutionAI.ts` calls for the four presets × three precisions.
4. **Registry invariants** (`kernels.test.ts`) — unique ids; `presets[0]` valid against `paramSpecs` ranges; every `default` within [min, max]; `defaultPrecision ∈ supportedPrecisions`; `flops > 0`, `dramBytes > 0` for all presets; `naive ≥ tiled` traffic for every kernel except elementwise where they're equal.
5. **Workload folding** — `fp64-sim`/`fp32-imaging` AI equals the direct kernel computation; the two placeholders carry `aiPlaceholder: true`.
6. **Verdict audit** — the AI shifts (2 → 0.625, 1 → 2.25) may flip Explorer bottleneck verdicts, most plausibly on FP64 for cards with crippled FP64 ratios. Flips are *correct modeling outcomes*: update `CompareTable.test.tsx` expectations deliberately and list every flip in the commit message.
7. `npx tsc --noEmit` and full `npm test` green.

## Risks & stated approximations

- **AI values move** (that's the point): fp64-sim 2 → 0.625, fp32-imaging 1 → 2.25. Verdict flips are audited, not suppressed.
- SpMV assumes int32 indices and CSR-scalar; row-pointer traffic is modeled, cache effects on `x` are bracketed by the two cache models.
- Reduction's `B = 256` is a model constant, not a tunable — revisit in Phase 3 when block size becomes a real parameter.
- Stencil coefficients treated as free (register-resident); boundary handling ignored (O(N^(d−1)/N) error).
- All models are DRAM-traffic models; nothing below L2 is represented until Phase 4.
