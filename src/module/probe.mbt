// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Path-integral attribution (`Captum` Integrated Gradients).
/// Satisfies the completeness axiom: `sum(IG(x)) ~= f(x) - f(baseline)`.
pub fn integrated_grads(
  f : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  x : @jax_spec.Tensor,
  baseline : @jax_spec.Tensor,
  steps~ : Int32 = 32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let delta = x - baseline
  let mut acc = @jax_spec.Tensor::zeros(x.shape(), dtype=x.dtype())
  for i = 0; i < steps; i = i + 1 {
    // Midpoint Riemann rule achieves O(1/steps^2) completeness convergence.
    let alpha = (i.to_double() + 0.5) / steps.to_double()
    let xi = baseline + delta * @jax_spec.Tensor::scalar(alpha)
    let g = @jax_trace.grad(f, xi)
    acc = acc + g
  }
  delta * (acc / @jax_spec.Tensor::scalar(steps.to_double()))
}

///|
/// Spatial Grad-CAM importance map weighting `activations` by mean pooled `gradients`.
pub fn grad_cam(
  activations : @jax_spec.Tensor,
  gradients : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = activations.shape()
  if sh.length() == 4 {
    let weights = gradients.mean(axis=3).mean(axis=2)
    let w_b = weights.reshape([sh[0], sh[1], 1, 1]).broadcast_to(sh)
    (activations * w_b).sum(axis=1).relu()
  } else {
    (activations * gradients).relu()
  }
}

///|
/// Causal activation patching intervention replacing selected tensor entries with `patch_val`.
pub fn patch_act(
  act : @jax_spec.Tensor,
  mask : @jax_spec.Tensor,
  patch_val : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @jax_spec.select(mask, patch_val, act)
}
