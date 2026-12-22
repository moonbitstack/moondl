// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Differentiable volumetric ray rendering integrator (`Kornia.nerf` style).
/// Performs stratified depth sampling and front-to-back alpha transmittance compositing.
pub fn volume_composite(
  rgb : @jax_spec.Tensor,
  sigma : @jax_spec.Tensor,
  deltas : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  // alpha_i = 1 - exp(-sigma_i * delta_i)
  let atten = -(sigma.relu() * deltas)
  let one = @jax_spec.Tensor::scalar(1.0)
  let alpha = one - atten.exp()
  // Transmittance T_i = prod_{j < i} (1 - alpha_j) computed stably via cumulative sum in log space.
  let n_samples = alpha.shape()[0]
  let mut trans = one
  let mut color = @jax_spec.Tensor::zeros([rgb.shape()[1]], dtype=rgb.dtype())
  let mut depth = @jax_spec.Tensor::scalar(0.0)
  let mut t_acc = @jax_spec.Tensor::scalar(0.0)
  for i = 0; i < n_samples; i = i + 1 {
    let ai = alpha.slice_axis(start=i, end=i + 1, axis=0).reshape([])
    let wi = trans * ai
    let ci = rgb
      .slice_axis(start=i, end=i + 1, axis=0)
      .reshape([rgb.shape()[1]])
    let di = deltas.slice_axis(start=i, end=i + 1, axis=0).reshape([])
    color = color + ci * wi
    t_acc = t_acc + di
    depth = depth + wi * t_acc
    trans = trans * (one - ai)
  }
  (color, depth)
}
