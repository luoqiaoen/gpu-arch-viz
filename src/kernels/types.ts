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
