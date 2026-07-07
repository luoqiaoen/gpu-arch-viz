# Roadmap — gpu-arch-viz

**Vision:** an interactive tool where you pick a *kernel* (convolution, stencil, reduction, GEMM, attention…), set its parameters, and see — for any GPUs side by side — how it maps onto each die, what it costs in FLOPs and bytes, which resource it saturates, how long it takes, and *why*. The audience is a learner building durable mental models of GPU compute, using real hardware numbers.

---

## Where the project is today

Strong foundation, three gaps.

**Have:**
- Clean GPU data model (`src/data/gpus.ts`, 10 cards) with die diagrams, memory hierarchy profiles, compare table.
- Roofline engine (`src/lib/roofline.ts`) with per-precision ceilings.
- One *real* parametric kernel model: convolution (`src/lib/convolutionAI.ts`) — FLOPs/bytes computed from parameters, tiled vs naive cache models, separable variant. This is the template for everything below.
- Good pedagogy widgets (tiling depth, coalescing, occupancy, precision formats) and a strong test culture.

**Gaps vs the aspiration:**
1. **Kernels aren't first-class.** The four "workloads" (`src/data/workloads.ts`) carry hand-assigned AI constants (2, 1, 100, 300); the roofline's `WORKLOAD_POINTS` are five more hardcoded dots. Only convolution derives its numbers from a model.
2. **No execution mapping.** Nothing shows the core mental model of GPU compute: *a kernel is a grid of blocks that lands on SMs in waves*. `GpuSpec` has no per-SM limits (threads, registers, shared memory, warp size); the occupancy widget is generic, not tied to any GPU or kernel.
3. **Comparison is spec-centric, not task-centric.** The compare table ranks specs. The goal is "for THIS kernel with THESE parameters, GPU A takes X ms (memory-bound), GPU B takes Y ms (compute-bound), because…".

## Assumptions (flag if wrong)

- **Analytical models only** — roofline-family math, never cycle-accurate simulation. Fidelity target: "right shape, right ranking, ±2× absolute" with honest labeling.
- **Single GPU.** Multi-GPU / NVLink / scale-out is parked.
- **Client-side only.** No backend; all models run in the browser.
- Audience is technical (comfortable with matrix multiply and bytes), learning GPU architecture — i.e., you.

## Design principles

1. **Every number traceable.** Any dot, verdict, or time on screen must derive from a formula the user can expand ("Show math" panels, as ConvolutionCalc already does). No vibes constants.
2. **Two master mental models organize everything:** (a) roofline / arithmetic intensity — *is it worth the bytes?* — and (b) grid-on-SMs-in-waves — *does it fill the machine?* Every feature should strengthen one of the two.
3. **Predict, then reveal.** Where possible, let the user guess before showing the answer — that's what makes models stick.
4. **Comparison is the exam.** "Explain why GPU A beats GPU B on kernel K" is the end-state skill; features exist to make that answerable.

---

## Sequencing: why kernel-first

Three candidate strategies were considered:

- **A. Kernel-first (chosen).** Build the kernel engine, then comparisons, then execution visuals. Every later feature consumes kernel objects (grids, FLOPs, bytes), so building the model first avoids rework and kills the vibes-constants early.
- **B. Visual-first.** Build the wave-mapping animation on hardcoded grids for early wow. Rejected: the animation needs kernel-derived grid sizes anyway; would be rebuilt after Phase 1.
- **C. Curriculum-first.** Repackage existing widgets into a guided course. Rejected as a starting point: polishes what exists but doesn't advance the kernel × GPU core; lesson content would be rewritten after kernels land. Becomes Phase 5.

---

## Phase 1 — Kernel engine *(size: M)*

Promote kernels to first-class parametric objects; generalize the convolution pattern.

**Deliverables**
- `src/kernels/` with a common interface: `params → flops(p)`, `bytes(p, cacheModel)` for `naive | tiled/ideal`, `dominantPrecision`, `grid(p, blockConfig)` (block count — consumed in Phase 3), plus preset param sets.
- Kernel set v1 (HPC/imaging-first, per decision below):
  - **Conv2D** — port `convolutionAI.ts` unchanged in behavior.
  - **Stencil** (2D/3D Jacobi, FP64/FP32) — conv's HPC cousin without channels; backs the `fp64-sim` workload.
  - **SpMV** (CSR, density parameter) — AI < 1 no matter what; the "some kernels can never be compute-bound" lesson.
  - **Elementwise** (saxpy / bias+ReLU) — the AI floor (< 0.25); always memory-bound everywhere.
  - **Reduction** (sum over N) — bandwidth-bound with log-pass subtlety.
- Kernel set v1.5 (fast follow — small models, big payoff):
  - **GEMM** (M, N, K) — the canonical compute-bound kernel; AI ≈ MNK / (MK+KN+MN); one line of math.
  - **Attention** (seq len S, head dim d, heads H) — with `naive` vs `flash` as the cache-model axis, exactly parallel to conv's tiled-vs-naive. The S² HBM traffic that flash eliminates is the best modern reuse lesson available.
- Replace hand-assigned AI in `workloads.ts` and `WORKLOAD_POINTS` in `roofline.ts` with values computed from kernel presets (a "workload" becomes a pointer to a kernel + preset). With the v1 set this covers `fp64-sim` (stencil) and `fp32-imaging` (conv); `fp16-inference` and `matmul-training` keep their labeled constants until v1.5 lands GEMM + attention. Decorative roofline dots without a backing kernel (FFT, Molecular Dynamics) are dropped in favor of kernel presets.

**Success criteria**
- Every roofline dot and bottleneck verdict for the v1-covered workloads traces to a kernel formula; the two remaining constants are visibly labeled as placeholders. Zero hand-assigned AI constants remain once v1.5 lands.
- Unit tests: hand-computed FLOPs/bytes for ≥ 2 parameter sets per kernel.
- Convolution calculator output is bit-identical pre/post port (existing tests pass unmodified).

## Phase 2 — Task-centric comparison *(size: M)*

The "which GPU for this task, and why" view — the heart of the comparison goal.

**Deliverables**
- **Kernel Lab** (third view alongside Explorer/Learn): pick kernel + params + precision → for each selected GPU: predicted time `t = max(flops/peak, bytes/bw)`, both terms shown so the loser term is visible, bound-ness badge, achieved-vs-peak %, cost and energy per 10⁶ runs. Ranked, with a one-line generated explanation ("MI300X wins: memory-bound at AI=1.4 and it has 5.3 TB/s").
- **Crossover explorer:** sweep one parameter (conv kernel size K, stencil grid size, SpMV density; GEMM K / attention S / batch once v1.5 lands) → per-GPU time/throughput curves on one chart. Crossovers are the payoff: at 3×3 every GPU is memory-bound and the ranking is pure bandwidth — the RTX PRO 6000's 1,001 TFLOPS buy nothing over the L20; as K grows, each GPU flips to compute-bound at a different K and the ranking reorders.
- Explorer's bottleneck verdict row switches to the kernel engine (workload presets keep working).

**Success criteria**
- Any kernel + params produces a ranked GPU table with expandable math.
- At least one documented crossover scenario in the README reproducible in the UI.
- Time predictions labeled "speed-of-light (peak) estimate" until Phase 6 derating.

## Phase 3 — Execution mapping: grid → SMs → waves *(size: L, flagship)*

The missing master mental model, and the feature no accessible tool offers.

**Deliverables**
- Extend `GpuSpec` with per-SM execution limits: max threads/SM, max blocks/SM, register file, shared memory, warp size (32 vs AMD's 64-wide wavefronts on CDNA — a teaching moment by itself), boost clock. Per-architecture defaults in the data layer, like `memoryHierarchy.ts` does today.
- Occupancy engine: block size + regs/thread + smem/block → blocks resident per SM → waves = ceil(gridBlocks / (residentBlocks × SMs)); tail-effect % from the final partial wave. Replaces the linear toy model in `src/lib/occupancy.ts`; the WarpScheduler widget re-targets real GPUs.
- **Wave animation on the existing die diagram:** the kernel's blocks rain onto SM cells wave by wave; the last, partially-filled wave is highlighted with a "tail waste: N%" callout.
- **Side-by-side race:** same kernel on two GPUs — 132 SMs vs 96 CUs finish in different wave counts, animated concurrently.

**Success criteria**
- Occupancy results match published calculator values (e.g., CUDA occupancy calculator) for ≥ 3 known configs across H100 / MI300X / W7900.
- A grid that doesn't divide evenly by the SM count visibly shows the tail wave, and the predicted time in Kernel Lab includes the quantization penalty.

## Phase 4 — The memory story per kernel *(size: S–M)*

Deepen the "bytes" half of the roofline model.

**Deliverables**
- Per-kernel hierarchy flow: for the chosen kernel + cache model, a flow/Sankey diagram over the memory-hierarchy ladder showing bytes served at each level — e.g., tiled GEMM: "1× from HBM, 8× amplified from L2, 64× from shared memory." Derived from the same reuse math as `TilingDepth.tsx`.
- Coalescing widget links to real kernels ("elementwise stride-1 = coalesced; naive transpose = strided") instead of standing alone.

**Success criteria**
- Byte totals at the HBM level equal the kernel model's `bytes()` (asserted in tests).
- Toggling naive → tiled visibly collapses HBM traffic while FLOPs stay fixed — same lesson as conv, now universal.

## Phase 5 — Guided curriculum *(size: M)*

Sequence the widgets into a path; add the predict-then-reveal layer.

**Deliverables**
- "Course" mode ordering existing + new material: ① the die ② memory hierarchy ③ roofline & AI ④ grids, waves, occupancy ⑤ coalescing & tiling ⑥ precision & tensor cores ⑦ the compare exam.
- Each lesson ends with a checkpoint where the user predicts before the tool reveals ("Which GPU wins a 15×15 FP32 conv? Which wins 4096³ GEMM at FP16?").
- Progress persisted (localStorage).

**Success criteria:** a newcomer can go start-to-finish without external references; every checkpoint is answerable from prior lessons.

## Phase 6 — Honesty & breadth *(ongoing)*

- **Derating:** efficiency factors (achievable bandwidth ~80–90 %, tensor-core utilization by shape) with a "peak vs realistic" toggle; overlay published benchmark points where available, showing model error honestly.
- **More GPUs:** B200/GB200, MI325X/MI355X, consumer cards (4090/5090) for relatability; spec provenance links in `gpus.ts`.
- **Composite pipelines (stretch):** imaging pipeline first (conv chain + resize + reduction — v1 kernels only), then transformer layer (QKV GEMM + attention + MLP GEMMs + elementwise; needs v1.5). Stacked per-kernel time bars per GPU → "where does the time go, and does the ranking flip?"
- **WebGPU reality check (stretch):** run a tiny GEMM/memcpy in-browser on the user's own GPU and plot the *measured* point against a roofline — theory meets the laptop.

## Parked (deliberately out of scope)

- Cycle-accurate or instruction-level simulation.
- Multi-GPU, NVLink/IF scale-out, communication rooflines.
- Kernel source code generation or actual CUDA/HIP execution.
- Power modeling beyond TDP.

---

## Decisions (resolved 2026-07-06)

1. **Kernel priorities → HPC/imaging-first.** v1 ships Conv2D, stencil, SpMV, reduction, elementwise; GEMM + attention follow as v1.5. Consequence: the two AI workloads keep labeled placeholder constants until v1.5, and the transformer composite pipeline waits on v1.5.
2. **Kernel Lab → third view.** Explorer stays the spec-sheet, Learn stays concepts; task-centric comparison gets its own tab.
3. **Time predictions → peak, labeled.** Absolute ms shown from Phase 2, always tagged "speed-of-light (peak) estimate" until Phase 6 derating.
4. **Curriculum → full predict-then-reveal.** Phase 5 includes guess-before-you-see checkpoints, accepting the extra effort.
