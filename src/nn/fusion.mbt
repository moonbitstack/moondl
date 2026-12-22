// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Open multi-branch feature fusion contract (`Add`, `Concat`, `Gated`, `BiFpn`).
pub(open) trait FeatureFusion {
  fn fuse(Self, Array[@jax_spec.Tensor]) -> @jax_spec.Tensor raise @jax_spec.Refused
}

///|
/// Fast normalized weighted BiFPN fusion (`sum(relu(w_i) * x_i) / (sum(relu(w_i)) + eps)`).
pub struct BiFpn {
  weights : @jax_spec.Tensor
  eps : Double
}

///|
/// Creates a `BiFpn` fusion node over `n_inputs` feature branches.
pub fn BiFpn::new(
  n_inputs : Int32,
  eps~ : Double = 1.0e-4,
) -> BiFpn raise @jax_spec.Refused {
  { weights: @jax_spec.Tensor::ones([n_inputs]), eps, }
}

///|
pub impl FeatureFusion for BiFpn with fn fuse(self, xs) {
  if xs.is_empty() {
    raise @jax_spec.InvalidArgument("BiFpn requires non-empty input list")
  }
  let pos = self.weights.relu()
  let denom = pos.sum() + @jax_spec.Tensor::scalar(self.eps)
  let mut acc = @jax_spec.Tensor::zeros(xs[0].shape(), dtype=xs[0].dtype())
  for i = 0; i < xs.length(); i = i + 1 {
    let wi = pos.slice_axis(start=i, end=i + 1, axis=0) / denom
    acc = acc + xs[i] * wi
  }
  acc
}

///|
/// Squeeze-and-Excitation channel attention block (`SeBlock`).
pub struct SeBlock {
  fc1 : Linear
  fc2 : Linear
}

///|
/// Creates an `SeBlock` recalibrating `channels` with bottleneck ratio `reduction`.
pub fn SeBlock::new(
  channels : Int32,
  reduction~ : Int32 = 4,
  seed~ : UInt64 = 141UL,
) -> SeBlock raise @jax_spec.Refused {
  let mid = if channels / reduction < 1 { 1 } else { channels / reduction }
  {
    fc1: Linear::new(channels, mid, seed=seed + 1UL),
    fc2: Linear::new(mid, channels, seed=seed + 2UL),
  }
}

///|
/// Applies channel recalibration `x * sigmoid(fc2(relu(fc1(x))))`.
pub fn SeBlock::forward(
  self : SeBlock,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = relu(@dl_mod.Module::forward(self.fc1, x))
  let gate = @dl_mod.Module::forward(self.fc2, h).sigmoid()
  x * gate
}

///|
pub impl @dl_mod.Module for SeBlock with fn forward(self, x) {
  self.forward(x)
}

///|
pub impl @dl_mod.Module for SeBlock with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  for k, s in @dl_mod.Module::split(self.fc1, prefix="\{prefix}.fc1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.fc2, prefix="\{prefix}.fc2").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for SeBlock with fn merge(self, sd, prefix~) {
  {
    fc1: @dl_mod.Module::merge(self.fc1, sd, prefix="\{prefix}.fc1"),
    fc2: @dl_mod.Module::merge(self.fc2, sd, prefix="\{prefix}.fc2"),
  }
}

///|
pub impl @dl_mod.Module for SeBlock with fn summary_name(_self) {
  "SeBlock"
}

///|
/// Efficient Channel Attention (`Eca`) using a lightweight 1D gate projection.
pub struct Eca {
  scale : @jax_spec.Tensor
}

///|
/// Creates an `Eca` module of width `channels`.
pub fn Eca::new(channels : Int32) -> Eca raise @jax_spec.Refused {
  { scale: @jax_spec.Tensor::ones([channels]), }
}

///|
/// Applies sigmoid channel gating `x * sigmoid(scale * x)`.
pub fn Eca::forward(
  self : Eca,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  x * (x * self.scale).sigmoid()
}

///|
/// Convolutional Block Attention Module (`Cbam`: channel + spatial attention).
pub struct Cbam {
  channel : SeBlock
  spatial_gate : Linear
}

///|
/// Creates a `Cbam` recalibration block.
pub fn Cbam::new(
  channels : Int32,
  reduction~ : Int32 = 4,
  seed~ : UInt64 = 151UL,
) -> Cbam raise @jax_spec.Refused {
  {
    channel: SeBlock::new(channels, reduction~, seed~),
    spatial_gate: Linear::new(channels, channels, seed=seed + 5UL),
  }
}

///|
/// Applies sequential channel then spatial attention gating.
pub fn Cbam::forward(
  self : Cbam,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let hc = self.channel.forward(x)
  hc * @dl_mod.Module::forward(self.spatial_gate, hc).sigmoid()
}
