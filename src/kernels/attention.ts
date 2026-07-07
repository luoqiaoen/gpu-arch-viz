// src/kernels/attention.ts
import { BPE, type CacheModel, type KernelModel, type Params, type Precision, type Traffic } from './types';

/** QKᵀ and A·V at 2·S²·d each; softmax FLOPs ignored (≪ the matmul terms). */
export function attentionFlops(p: Params): number {
  return 4 * p.H * p.S ** 2 * p.dHead;
}

/** tiled ≡ flash: Q/K/V read once, O written once — the S×S score matrix never touches DRAM.
 *  naive: scores written by QKᵀ, read+written by softmax, read by A·V → 4·S² score traffic. */
export function attentionBytes(p: Params, prec: Precision, cache: CacheModel): Traffic {
  const bpe = BPE[prec];
  const qkvo = 4 * p.S * p.dHead;
  const dramBytes =
    cache === 'tiled' ? p.H * qkvo * bpe : p.H * (4 * p.S ** 2 + qkvo) * bpe;
  return { dramBytes };
}

export const attention: KernelModel = {
  id: 'attention',
  label: 'Attention (flash vs naive)',
  description:
    'One forward attention pass over sequence length S with H heads of dimension d. Flash (tiled) keeps the S×S score matrix on-chip so AI grows as S/bpe; naive materializes it in DRAM four times over, capping AI near d/bpe no matter how long the sequence — the reason flash attention exists.',
  paramSpecs: [
    { key: 'S', label: 'Sequence length S', min: 128, max: 131072, step: 128, default: 4096, scale: 'log', unit: 'tokens' },
    { key: 'dHead', label: 'Head dim d', min: 64, max: 256, step: 64, default: 128, scale: 'linear' },
    { key: 'H', label: 'Heads H', min: 1, max: 128, step: 1, default: 32, scale: 'log' },
  ],
  presets: [{ id: 'attn-4k', label: 'Attn 4k', params: { S: 4096, dHead: 128, H: 32 }, rooflineDot: true }],
  supportedPrecisions: ['fp32', 'fp16'],
  defaultPrecision: 'fp16',
  flops: attentionFlops,
  bytes: attentionBytes,
  workItems: (p) => p.H * p.S * p.dHead,
};
