// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// `Bert` dual-head pretraining architecture (MLM token logits + NSP binary head).
pub struct Bert {
  encoder : @attn.SelfAttn
  norm : @nn.LayerNorm
  mlm_head : @nn.Linear
  nsp_head : @nn.Linear
}

///|
/// Creates a `Bert` encoder with MLM vocabulary projection and NSP classifier.
pub fn Bert::new(
  d_model : Int32,
  vocab_size : Int32,
  seed~ : UInt64 = 191UL,
) -> Bert raise @jax_spec.Refused {
  {
    encoder: @attn.SelfAttn::new(d_model, seed=seed + 1UL),
    norm: @nn.LayerNorm::new(d_model),
    mlm_head: @nn.Linear::new(d_model, vocab_size, seed=seed + 2UL),
    nsp_head: @nn.Linear::new(d_model, 2, seed=seed + 3UL),
  }
}

///|
/// Returns `(mlm_logits, nsp_logits)` for token representations `[B, d_model]`.
pub fn Bert::forward(
  self : Bert,
  x : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(
    self.norm,
    x + @dl_mod.Module::forward(self.encoder, x),
  )
  (
    @dl_mod.Module::forward(self.mlm_head, h),
    @dl_mod.Module::forward(self.nsp_head, h),
  )
}

///|
/// `Bidaf` extractive reading-comprehension span predictor returning `(start_logits, end_logits)`.
pub struct Bidaf {
  start_head : @nn.Linear
  end_head : @nn.Linear
}

///|
/// Creates a `Bidaf` span prediction head.
pub fn Bidaf::new(
  d_model : Int32,
  seed~ : UInt64 = 201UL,
) -> Bidaf raise @jax_spec.Refused {
  {
    start_head: @nn.Linear::new(d_model, 1, seed=seed + 1UL),
    end_head: @nn.Linear::new(d_model, 1, seed=seed + 2UL),
  }
}

///|
/// Returns `(start_logits, end_logits)` over sequence positions.
pub fn Bidaf::forward(
  self : Bidaf,
  ctx : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  (
    @dl_mod.Module::forward(self.start_head, ctx),
    @dl_mod.Module::forward(self.end_head, ctx),
  )
}
