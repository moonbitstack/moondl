///|
/// Magnitude-based unstructured pruning zeroing entries below threshold.
pub fn magnitude_prune(
  x : @jax_spec.Tensor,
  threshold~ : Double,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let d = x
    .to_doubles()
    .map(fn(v) { if v.abs() < threshold { 0.0 } else { v } })
  @jax_spec.Tensor::from_array(d, shape=x.shape())
}

///|
/// Activation-weighted Wanda pruning (`|W_ij| * |a_j|`).
pub fn wanda_prune(
  weight : @jax_spec.Tensor,
  act_norms : Array[Double],
  threshold~ : Double,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let (r, c) = (weight.shape()[0], weight.shape()[1])
  let wd = weight.to_doubles()
  let out = Array::makei(r * c, fn(idx) {
    let j = idx % c
    let an = if j < act_norms.length() { act_norms[j].abs() } else { 1.0 }
    if wd[idx].abs() * an < threshold {
      0.0
    } else {
      wd[idx]
    }
  })
  @jax_spec.Tensor::from_array(out, shape=[r, c])
}

///|
/// Semi-structured 2:4 sparsity pruning keeping at most 2 largest-magnitude elements per 4-element block.
pub fn prune_2_4(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let d = x.to_doubles().copy()
  let mut b = 0
  while b + 4 <= d.length() {
    let order = [b, b + 1, b + 2, b + 3]
    order.sort_by(fn(i, j) {
      let ai = d[i].abs()
      let aj = d[j].abs()
      if aj < ai {
        -1
      } else if aj > ai {
        1
      } else {
        0
      }
    })
    d[order[2]] = 0.0
    d[order[3]] = 0.0
    b = b + 4
  }
  @jax_spec.Tensor::from_array(d, shape=x.shape())
}

///|
/// Knowledge distillation KL loss with temperature scaling `T^2 * KL(softmax(t/T) || softmax(s/T))`.
pub fn distill_kl_loss(
  student_logits : @jax_spec.Tensor,
  teacher_logits : @jax_spec.Tensor,
  temperature~ : Double = 2.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let inv_t = @jax_spec.Tensor::scalar(1.0 / temperature)
  let t_logp = @jax_spec.logsumexp(
    teacher_logits * inv_t,
    axis=teacher_logits.ndim() - 1,
  )
  let s_logp = @jax_spec.logsumexp(
    student_logits * inv_t,
    axis=student_logits.ndim() - 1,
  )
  let t_p = (teacher_logits * inv_t -
  t_logp.reshape([teacher_logits.shape()[0], 1])).exp()
  let s_lp = student_logits * inv_t -
    s_logp.reshape([student_logits.shape()[0], 1])
  let t_lp = teacher_logits * inv_t -
    t_logp.reshape([teacher_logits.shape()[0], 1])
  (t_p * (t_lp - s_lp)).sum() *
  @jax_spec.Tensor::scalar(
    temperature * temperature / teacher_logits.shape()[0].to_double(),
  )
}
