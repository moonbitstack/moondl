// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Differentiable Charbonnier robust L1 loss `mean(sqrt((pred - target)^2 + eps^2))`.
pub fn charbonnier_loss(
  pred : @jax_spec.Tensor,
  target : @jax_spec.Tensor,
  eps~ : Double = 1.0e-3,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let d = pred - target
  (d * d + @jax_spec.Tensor::scalar(eps * eps)).sqrt().mean()
}

///|
/// Anisotropic Total Variation regularization loss encouraging spatial smoothness.
pub fn tv_loss(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = x.shape()[0]
  if n <= 1 {
    return @jax_spec.Tensor::scalar(0.0)
  }
  let diff = x.slice_axis(start=1, end=n, axis=0) -
    x.slice_axis(start=0, end=n - 1, axis=0)
  diff.abs().mean()
}

///|
/// Binary Focal Loss down-weighting easy examples with factor `(1 - p_t)^gamma`.
pub fn focal_loss(
  logits : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
  gamma~ : Double = 2.0,
  alpha~ : Double = 0.25,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let p = logits.sigmoid()
  let eps = @jax_spec.Tensor::scalar(1.0e-7)
  let one = @jax_spec.Tensor::scalar(1.0)
  let pt = targets * p + (one - targets) * (one - p)
  let weight = (one - pt).pow_scalar(gamma)
  let bce = -(targets * (p + eps).log() +
    (one - targets) * (one - p + eps).log())
  (@jax_spec.Tensor::scalar(alpha) * weight * bce).mean()
}

///|
/// Soft Sørensen-Dice segmentation loss `1 - (2*I + smooth) / (|P| + |T| + smooth)`.
pub fn dice_loss(
  probs : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
  smooth~ : Double = 1.0e-5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let s = @jax_spec.Tensor::scalar(smooth)
  let inter = (probs * targets).sum()
  let denom = probs.sum() + targets.sum() + s
  @jax_spec.Tensor::scalar(1.0) -
  (@jax_spec.Tensor::scalar(2.0) * inter + s) / denom
}

///|
/// Asymmetric Tversky segmentation loss weighting false positives (`alpha`) vs false negatives (`beta`).
pub fn tversky_loss(
  probs : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
  alpha~ : Double = 0.5,
  beta~ : Double = 0.5,
  smooth~ : Double = 1.0e-5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let one = @jax_spec.Tensor::scalar(1.0)
  let tp = (probs * targets).sum()
  let fp = (probs * (one - targets)).sum()
  let fn_ = ((one - probs) * targets).sum()
  let s = @jax_spec.Tensor::scalar(smooth)
  one -
  (tp + s) /
  (
    tp +
    @jax_spec.Tensor::scalar(alpha) * fp +
    @jax_spec.Tensor::scalar(beta) * fn_ +
    s
  )
}

///|
/// Symmetric InfoNCE contrastive loss over similarity matrix `[N, N]`.
pub fn info_nce_loss(
  sim_matrix : @jax_spec.Tensor,
  temp~ : Double = 0.07,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = sim_matrix.shape()[0]
  let scaled = sim_matrix / @jax_spec.Tensor::scalar(temp)
  let log_probs = @nn.log_softmax(scaled)
  let eye = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    eye[i * n + i] = 1.0
  }
  let target = @jax_spec.Tensor::from_array(eye, shape=[n, n])
  -(target * log_probs).sum() / @jax_spec.Tensor::scalar(n.to_double())
}

///|
/// Kahneman-Tversky Optimization (`KTO`) unpaired preference alignment loss.
pub fn kto_loss(
  log_pi : @jax_spec.Tensor,
  log_ref : @jax_spec.Tensor,
  desirable : Bool,
  beta~ : Double = 0.1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let margin = @jax_spec.Tensor::scalar(beta) * (log_pi - log_ref)
  let signed = if desirable { margin } else { -margin }
  (@jax_spec.Tensor::scalar(1.0) - signed.sigmoid()).mean()
}
