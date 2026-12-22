// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Clips a single per-sample gradient tensor so its L2 norm never exceeds `max_norm`.
pub fn clip_sample_grad(
  g : @jax_spec.Tensor,
  max_norm : Double,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let ds = g.to_doubles()
  let mut sq = 0.0
  for v in ds {
    sq = sq + v * v
  }
  let norm = sq.sqrt()
  if norm <= max_norm || norm == 0.0 {
    g
  } else {
    g * @jax_spec.Tensor::scalar(max_norm / norm)
  }
}

///|
/// Differentially private SGD step (`Opacus` DP-SGD): clips each per-sample gradient to `max_norm`,
/// averages across batch, and adds isotropic Gaussian noise `N(0, (noise_mult * max_norm / B)^2)`.
pub fn dp_sgd_step(
  per_sample_grads : Array[@jax_spec.Tensor],
  max_norm~ : Double = 1.0,
  noise_mult~ : Double = 0.5,
  noise_sample? : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if per_sample_grads.is_empty() {
    raise @jax_spec.InvalidArgument("dp_sgd_step requires non-empty batch")
  }
  let sh = per_sample_grads[0].shape()
  let mut acc = @jax_spec.Tensor::zeros(sh, dtype=per_sample_grads[0].dtype())
  for g in per_sample_grads {
    acc = acc + clip_sample_grad(g, max_norm)
  }
  let b = per_sample_grads.length().to_double()
  let avg = acc / @jax_spec.Tensor::scalar(b)
  match noise_sample {
    Some(n) => avg + n * @jax_spec.Tensor::scalar(noise_mult * max_norm / b)
    None => avg
  }
}

///|
/// Rényi Differential Privacy (RDP) budget accountant tracking `(alpha, epsilon)` composition.
pub struct RdpAccountant {
  alpha : Double
  mut rdp_sum : Double
  mut steps : Int32
}

///|
/// Creates an `RdpAccountant` for Rényi order `alpha > 1`.
pub fn RdpAccountant::new(alpha~ : Double = 2.0) -> RdpAccountant {
  { alpha, rdp_sum: 0.0, steps: 0, }
}

///|
/// Records one subsampled Gaussian mechanism step.
pub fn RdpAccountant::step(
  self : RdpAccountant,
  sample_rate : Double,
  noise_mult : Double,
) -> Unit {
  if noise_mult > 0.0 {
    let eps_step = self.alpha *
      sample_rate *
      sample_rate /
      (2.0 * noise_mult * noise_mult)
    self.rdp_sum = self.rdp_sum + eps_step
  }
  self.steps = self.steps + 1
}

///|
/// Converts accumulated RDP bound into `(epsilon, delta)`-DP guarantee.
pub fn RdpAccountant::epsilon(
  self : RdpAccountant,
  delta~ : Double = 1.0e-5,
) -> Double {
  self.rdp_sum + @math.ln(1.0 / delta) / (self.alpha - 1.0)
}

///|
/// Federated Averaging (`FedAvg`): sample-count weighted average of client parameter tensors.
pub fn fed_avg(
  client_params : Array[@jax_spec.Tensor],
  weights : Array[Double],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if client_params.is_empty() || client_params.length() != weights.length() {
    raise @jax_spec.InvalidArgument("fed_avg client/weight length mismatch")
  }
  let mut wsum = 0.0
  for w in weights {
    wsum = wsum + w
  }
  let mut acc = @jax_spec.Tensor::zeros(
    client_params[0].shape(),
    dtype=client_params[0].dtype(),
  )
  for i = 0; i < client_params.length(); i = i + 1 {
    acc = acc + client_params[i] * @jax_spec.Tensor::scalar(weights[i] / wsum)
  }
  acc
}

///|
/// FedProx proximal penalty term `(mu / 2) * ||w - w_global||^2` stabilizing non-IID clients.
pub fn fed_prox_penalty(
  local_w : @jax_spec.Tensor,
  global_w : @jax_spec.Tensor,
  mu~ : Double = 0.01,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let diff = local_w - global_w
  (diff * diff).sum() * @jax_spec.Tensor::scalar(0.5 * mu)
}
