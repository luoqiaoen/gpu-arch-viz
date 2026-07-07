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
const FP16_INFERENCE_REF: KernelBinding = { kernelId: 'attention', presetId: 'attn-4k', precision: 'fp16', cacheModel: 'naive' };
const MATMUL_TRAINING_REF: KernelBinding = { kernelId: 'gemm', presetId: 'gemm-4096', precision: 'fp16', cacheModel: 'tiled' };

export const WORKLOADS: Record<WorkloadId, Workload> = {
  'fp64-sim': {
    id: 'fp64-sim',
    label: 'FP64 Scientific Sim',
    description:
      'High-precision simulation (molecular dynamics, CFD, climate). Bottlenecked by FP64 vector throughput and memory bandwidth. Tensor Cores sit idle.',
    activeBlocks: ['compute-cluster', 'memCtrl', 'hbm', 'gddr', 'interconnect'],
    dominantPrecision: 'fp64',
    arithmeticIntensity: boundAI(FP64_SIM_REF),
    kernelRef: FP64_SIM_REF,
  },
  'fp32-imaging': {
    id: 'fp32-imaging',
    label: 'FP32 Image Processing',
    description:
      'Image filters, stencil kernels, signal processing. Highly bandwidth-bound — memory bandwidth dominates throughput.',
    activeBlocks: ['compute-cluster', 'memCtrl', 'hbm', 'gddr', 'l2'],
    dominantPrecision: 'fp32',
    arithmeticIntensity: boundAI(FP32_IMAGING_REF),
    kernelRef: FP32_IMAGING_REF,
  },
  'fp16-inference': {
    id: 'fp16-inference',
    label: 'FP16/BF16 AI Inference',
    description:
      'Transformer inference. Matrix-heavy: Tensor Cores (NVIDIA) and MFMA (AMD) are both engaged. Memory-bound at small batch. Modeled as naive (unfused) attention — flash attention is the tiled cache model.',
    activeBlocks: ['compute-cluster', 'tensor', 'memCtrl', 'hbm', 'gddr', 'l2'],
    dominantPrecision: 'fp16',
    arithmeticIntensity: boundAI(FP16_INFERENCE_REF),
    kernelRef: FP16_INFERENCE_REF,
  },
  'matmul-training': {
    id: 'matmul-training',
    label: 'Dense MatMul Training',
    description:
      'Large GEMM (transformer training). Highest arithmetic intensity; fully utilizes Tensor Cores / MFMA units. Compute-bound.',
    activeBlocks: ['compute-cluster', 'tensor', 'l2'],
    dominantPrecision: 'fp16',
    arithmeticIntensity: boundAI(MATMUL_TRAINING_REF),
    kernelRef: MATMUL_TRAINING_REF,
  },
};

function precisionThroughput(spec: GpuSpec, precision: Precision): number {
  switch (precision) {
    case 'fp64': return spec.throughput.fp64Vector;
    case 'fp32': return spec.throughput.fp32;
    case 'fp16': return spec.throughput.fp16Dense;
    case 'int8': return spec.throughput.int8Dense;
  }
}

export function computeUtilization(spec: GpuSpec, workloadId: WorkloadId): number {
  const precision = WORKLOADS[workloadId].dominantPrecision;
  const value = precisionThroughput(spec, precision);
  const max = Math.max(...GPU_SPECS.map((g) => precisionThroughput(g, precision)));
  return Math.round((value / max) * 100);
}

export function isBlockActive(kind: BlockKind, workloadId: WorkloadId): boolean {
  return WORKLOADS[workloadId].activeBlocks.includes(kind);
}
