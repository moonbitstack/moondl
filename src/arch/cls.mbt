// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Classic `LeNet5` compact classifier head.
pub struct LeNet5 {
  fc1 : @nn.Linear
  fc2 : @nn.Linear
  head : @nn.Linear
}

///|
/// Creates a `LeNet5` classifier mapping flattened images `[B, in_dim]` to `num_classes`.
pub fn LeNet5::new(
  in_dim : Int32,
  num_classes : Int32,
  seed~ : UInt64 = 161UL,
) -> LeNet5 raise @jax_spec.Refused {
  {
    fc1: @nn.Linear::new(in_dim, 120, seed=seed + 1UL),
    fc2: @nn.Linear::new(120, 84, seed=seed + 2UL),
    head: @nn.Linear::new(84, num_classes, seed=seed + 3UL),
  }
}

///|
/// Runs `LeNet5` forward pass.
pub fn LeNet5::forward(
  self : LeNet5,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h1 = @nn.relu(@dl_mod.Module::forward(self.fc1, x))
  let h2 = @nn.relu(@dl_mod.Module::forward(self.fc2, h1))
  @dl_mod.Module::forward(self.head, h2)
}

///|
/// Modern `ConvNeXtV2` block with inverted bottleneck, GELU, and Global Response Normalization (`GRN`).
pub struct ConvNeXtV2 {
  dw : @nn.Linear
  pw1 : @nn.Linear
  pw2 : @nn.Linear
  gamma : @jax_spec.Tensor
  beta : @jax_spec.Tensor
}

///|
/// Creates a `ConvNeXtV2` residual block of width `dim`.
pub fn ConvNeXtV2::new(
  dim : Int32,
  expand~ : Int32 = 4,
  seed~ : UInt64 = 171UL,
) -> ConvNeXtV2 raise @jax_spec.Refused {
  {
    dw: @nn.Linear::new(dim, dim, seed=seed + 1UL),
    pw1: @nn.Linear::new(dim, dim * expand, seed=seed + 2UL),
    pw2: @nn.Linear::new(dim * expand, dim, seed=seed + 3UL),
    gamma: @jax_spec.Tensor::zeros([dim]),
    beta: @jax_spec.Tensor::zeros([dim]),
  }
}

///|
/// Runs `ConvNeXtV2` block with `GRN` feature calibration.
pub fn ConvNeXtV2::forward(
  self : ConvNeXtV2,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.dw, x)
  let e = @nn.gelu(@dl_mod.Module::forward(self.pw1, h))
  let g = global_response_norm(
    e,
    self.gamma.mean().item(),
    self.beta.mean().item(),
  )
  x + @dl_mod.Module::forward(self.pw2, g)
}

///|
/// `MobileNetV4` Universal Inverted Bottleneck (`UIB`) block.
pub struct MobileNetV4 {
  expand : @nn.Linear
  project : @nn.Linear
}

///|
/// Creates a `MobileNetV4` UIB block.
pub fn MobileNetV4::new(
  dim : Int32,
  expand_ratio~ : Int32 = 2,
  seed~ : UInt64 = 181UL,
) -> MobileNetV4 raise @jax_spec.Refused {
  {
    expand: @nn.Linear::new(dim, dim * expand_ratio, seed=seed + 1UL),
    project: @nn.Linear::new(dim * expand_ratio, dim, seed=seed + 2UL),
  }
}

///|
/// Runs UIB residual forward pass.
pub fn MobileNetV4::forward(
  self : MobileNetV4,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @nn.relu(@dl_mod.Module::forward(self.expand, x))
  x + @dl_mod.Module::forward(self.project, h)
}
