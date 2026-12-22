// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Convolution-augmented Transformer block (`Conformer`: macaron FFN + MHSA + Conv + macaron FFN).
pub struct Conformer {
  ffn1 : @nn.Linear
  attn : @attn.SelfAttn
  conv_proj : @nn.Linear
  ffn2 : @nn.Linear
  norm : @nn.LayerNorm
}

///|
/// Creates a `Conformer` speech encoder block of hidden width `dim`.
pub fn Conformer::new(
  dim : Int32,
  seed~ : UInt64 = 121UL,
) -> Conformer raise @jax_spec.Refused {
  {
    ffn1: @nn.Linear::new(dim, dim, seed=seed + 1UL),
    attn: @attn.SelfAttn::new(dim, seed=seed + 2UL),
    conv_proj: @nn.Linear::new(dim, dim, seed=seed + 3UL),
    ffn2: @nn.Linear::new(dim, dim, seed=seed + 4UL),
    norm: @nn.LayerNorm::new(dim),
  }
}

///|
/// Runs macaron residual Conformer forward pass on `[B, dim]` or `[T, dim]` acoustic frames.
pub fn Conformer::forward(
  self : Conformer,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let half = @jax_spec.Tensor::scalar(0.5)
  let h1 = x + half * @nn.silu(@dl_mod.Module::forward(self.ffn1, x))
  let h2 = h1 + @dl_mod.Module::forward(self.attn, h1)
  let h3 = h2 + @nn.silu(@dl_mod.Module::forward(self.conv_proj, h2))
  let h4 = h3 + half * @nn.silu(@dl_mod.Module::forward(self.ffn2, h3))
  @dl_mod.Module::forward(self.norm, h4)
}

///|
/// Compact encoder-decoder speech transcription backbone (`WhisperArch`).
pub struct WhisperArch {
  encoder : Conformer
  vocab_head : @nn.Linear
}

///|
/// Creates a `WhisperArch` projecting acoustic frames into `vocab_size` token logits.
pub fn WhisperArch::new(
  dim : Int32,
  vocab_size : Int32,
  seed~ : UInt64 = 131UL,
) -> WhisperArch raise @jax_spec.Refused {
  {
    encoder: Conformer::new(dim, seed~),
    vocab_head: @nn.Linear::new(dim, vocab_size, seed=seed + 10UL),
  }
}

///|
/// Encodes acoustic features and emits `[T, vocab_size]` logits.
pub fn WhisperArch::forward(
  self : WhisperArch,
  mel_feats : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = self.encoder.forward(mel_feats)
  @dl_mod.Module::forward(self.vocab_head, h)
}
