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
