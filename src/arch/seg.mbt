// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Minimal encoder-decoder `UNet` segmentation block with skip concatenation.
pub struct UNet {
  enc1 : @nn.Linear
  bottleneck : @nn.Linear
  dec1 : @nn.Linear
  head : @nn.Linear
}

///|
/// Creates a `UNet` operating on feature maps `[N, in_dim]`.
pub fn UNet::new(
  in_dim : Int32,
  hidden_dim : Int32,
  num_classes : Int32,
  seed~ : UInt64 = 31UL,
) -> UNet raise @jax_spec.Refused {
  {
    enc1: @nn.Linear::new(in_dim, hidden_dim, seed=seed + 1UL),
    bottleneck: @nn.Linear::new(hidden_dim, hidden_dim, seed=seed + 2UL),
    dec1: @nn.Linear::new(hidden_dim * 2, hidden_dim, seed=seed + 3UL),
    head: @nn.Linear::new(hidden_dim, num_classes, seed=seed + 4UL),
  }
}

///|
/// Runs encoder -> bottleneck -> skip concat -> decoder -> class logits.
pub fn UNet::forward(
  self : UNet,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let s1 = @nn.relu(@dl_mod.Module::forward(self.enc1, x))
  let b = @nn.relu(@dl_mod.Module::forward(self.bottleneck, s1))
  let cat = @jax_spec.concat([b, s1], axis=-1)
  let d = @nn.relu(@dl_mod.Module::forward(self.dec1, cat))
  @dl_mod.Module::forward(self.head, d)
}

///|
/// Dual-branch real-time semantic segmentation `BiSeNet` (detail branch + context branch + fusion).
pub struct BiSeNet {
  detail : @nn.Linear
  context : @nn.Linear
  fuse : @nn.Linear
}

///|
/// Creates a `BiSeNet` head projecting dual branches into `num_classes`.
pub fn BiSeNet::new(
  in_dim : Int32,
  hidden_dim : Int32,
  num_classes : Int32,
  seed~ : UInt64 = 41UL,
) -> BiSeNet raise @jax_spec.Refused {
  {
    detail: @nn.Linear::new(in_dim, hidden_dim, seed=seed + 1UL),
    context: @nn.Linear::new(in_dim, hidden_dim, seed=seed + 2UL),
    fuse: @nn.Linear::new(hidden_dim * 2, num_classes, seed=seed + 3UL),
  }
}

///|
/// Runs bilateral detail/context feature extraction and guided fusion.
pub fn BiSeNet::forward(
  self : BiSeNet,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let fd = @nn.relu(@dl_mod.Module::forward(self.detail, x))
  let fc = @nn.silu(@dl_mod.Module::forward(self.context, x))
  let merged = @jax_spec.concat([fd, fc], axis=-1)
  @dl_mod.Module::forward(self.fuse, merged)
}
