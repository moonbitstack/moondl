// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Patch-based channel-independent time-series Transformer forecaster (`PatchTst`).
pub struct PatchTst {
  patch_proj : @nn.Linear
  attn : @attn.SelfAttn
  head : @nn.Linear
  pred_len : Int32
}

///|
/// Creates a `PatchTst` forecasting `pred_len` future steps from `seq_len` inputs.
pub fn PatchTst::new(
  seq_len : Int32,
  d_model : Int32,
  pred_len : Int32,
  seed~ : UInt64 = 81UL,
) -> PatchTst raise @jax_spec.Refused {
  {
    patch_proj: @nn.Linear::new(seq_len, d_model, seed=seed + 1UL),
    attn: @attn.SelfAttn::new(d_model, seed=seed + 2UL),
    head: @nn.Linear::new(d_model, pred_len, seed=seed + 3UL),
    pred_len,
  }
}

///|
/// Forecasts `[B, pred_len]` from input `[B, seq_len]`.
pub fn PatchTst::forward(
  self : PatchTst,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.patch_proj, x)
  let a = @dl_mod.Module::forward(self.attn, h)
  @dl_mod.Module::forward(self.head, h + a)
}

///|
/// Inverted multivariate Transformer (`ITransformer`) projecting each variate timeline into tokens.
pub struct ITransformer {
  embed : @nn.Linear
  proj : @nn.Linear
  norm : @nn.LayerNorm
}

///|
/// Creates an `ITransformer` mapping `[B, seq_len]` -> `[B, pred_len]`.
pub fn ITransformer::new(
  seq_len : Int32,
  d_model : Int32,
  pred_len : Int32,
  seed~ : UInt64 = 91UL,
) -> ITransformer raise @jax_spec.Refused {
  {
    embed: @nn.Linear::new(seq_len, d_model, seed=seed + 1UL),
    proj: @nn.Linear::new(d_model, pred_len, seed=seed + 2UL),
    norm: @nn.LayerNorm::new(d_model),
  }
}

///|
/// Runs inverted variate-token encoding and forecast projection.
pub fn ITransformer::forward(
  self : ITransformer,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @nn.gelu(
    @dl_mod.Module::forward(self.norm, @dl_mod.Module::forward(self.embed, x)),
  )
  @dl_mod.Module::forward(self.proj, h)
}

///|
/// Doubly-residual neural basis expansion forecaster (`NBeats`).
pub struct NBeats {
  fc1 : @nn.Linear
  fc2 : @nn.Linear
  backcast : @nn.Linear
  forecast : @nn.Linear
}

///|
/// Creates an `NBeats` block with backcast/forecast residual heads.
pub fn NBeats::new(
  seq_len : Int32,
  hidden : Int32,
  pred_len : Int32,
  seed~ : UInt64 = 101UL,
) -> NBeats raise @jax_spec.Refused {
  {
    fc1: @nn.Linear::new(seq_len, hidden, seed=seed + 1UL),
    fc2: @nn.Linear::new(hidden, hidden, seed=seed + 2UL),
    backcast: @nn.Linear::new(hidden, seq_len, seed=seed + 3UL),
    forecast: @nn.Linear::new(hidden, pred_len, seed=seed + 4UL),
  }
}

///|
/// Returns `(residual_backcast, forecast)` for input `[B, seq_len]`.
pub fn NBeats::forward(
  self : NBeats,
  x : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let h = @nn.relu(@dl_mod.Module::forward(self.fc1, x))
  let h2 = @nn.relu(@dl_mod.Module::forward(self.fc2, h))
  let bc = x - @dl_mod.Module::forward(self.backcast, h2)
  let fc = @dl_mod.Module::forward(self.forecast, h2)
  (bc, fc)
}

///|
/// Multi-period temporal block (`TimesNet`) extracting residual multi-scale patterns.
pub struct TimesNet {
  in_proj : @nn.Linear
  out_proj : @nn.Linear
}

///|
/// Creates a `TimesNet` forecasting block.
pub fn TimesNet::new(
  seq_len : Int32,
  pred_len : Int32,
  seed~ : UInt64 = 111UL,
) -> TimesNet raise @jax_spec.Refused {
  {
    in_proj: @nn.Linear::new(seq_len, seq_len, seed=seed + 1UL),
    out_proj: @nn.Linear::new(seq_len, pred_len, seed=seed + 2UL),
  }
}

///|
/// Runs residual temporal projection into `[B, pred_len]`.
pub fn TimesNet::forward(
  self : TimesNet,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = x + @nn.gelu(@dl_mod.Module::forward(self.in_proj, x))
  @dl_mod.Module::forward(self.out_proj, h)
}
