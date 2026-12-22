// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Elastic Weight Consolidation (EWC) continual learning regularizer.
/// Anchors parameters important to previous tasks via diagonal empirical Fisher weights.
pub struct Ewc {
  anchor : @jax_spec.Tensor
  fisher : @jax_spec.Tensor
  lambda : Double
}

///|
/// Creates an `Ewc` penalty anchored at `anchor` with diagonal importance `fisher`.
pub fn Ewc::new(
  anchor : @jax_spec.Tensor,
  fisher : @jax_spec.Tensor,
  lambda~ : Double = 100.0,
) -> Ewc {
  { anchor, fisher, lambda, }
}

///|
/// Evaluates quadratic EWC consolidation loss `(lambda / 2) * sum(F_i * (w_i - w*_i)^2)`.
pub fn Ewc::penalty(
  self : Ewc,
  params : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let diff = params - self.anchor
  (self.fisher * diff * diff).sum() *
  @jax_spec.Tensor::scalar(0.5 * self.lambda)
}

///|
/// Learning without Forgetting (LwF) knowledge distillation loss preserving old-task logits.
pub fn lwf_loss(
  student_logits : @jax_spec.Tensor,
  teacher_logits : @jax_spec.Tensor,
  temp~ : Double = 2.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let t = @jax_spec.Tensor::scalar(temp)
  let p_t = @nn.softmax(teacher_logits / t)
  let log_p_s = @nn.log_softmax(student_logits / t)
  -(p_t * log_p_s).sum() * @jax_spec.Tensor::scalar(temp * temp)
}
