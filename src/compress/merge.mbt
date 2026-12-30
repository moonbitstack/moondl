///|
/// Linear interpolation weight merge `(1 - t) * a + t * b`.
pub fn linear_merge(
  a : @jax_spec.Tensor,
  b : @jax_spec.Tensor,
  t~ : Double = 0.5,
) -> @jax_spec.Tensor {
  a * @jax_spec.Tensor::scalar(1.0 - t) + b * @jax_spec.Tensor::scalar(t)
}

///|
/// Spherical linear interpolation (SLERP) weight merge preserving hypersphere norms.
pub fn slerp_merge(
  a : @jax_spec.Tensor,
  b : @jax_spec.Tensor,
  t~ : Double = 0.5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let mut na = 0.0
  let mut nb = 0.0
  let mut dot = 0.0
  for i = 0; i < ad.length(); i = i + 1 {
    na = na + ad[i] * ad[i]
    nb = nb + bd[i] * bd[i]
    dot = dot + ad[i] * bd[i]
  }
  na = na.sqrt()
  nb = nb.sqrt()
  if na < 1.0e-12 || nb < 1.0e-12 {
    return linear_merge(a, b, t~)
  }
  let mut cos_v = dot / (na * nb)
  if cos_v > 1.0 {
    cos_v = 1.0
  }
  if cos_v < -1.0 {
    cos_v = -1.0
  }
  let omega = @math.acos(cos_v)
  let sin_o = @math.sin(omega)
  if sin_o.abs() < 1.0e-6 {
    return linear_merge(a, b, t~)
  }
  let wa = @math.sin((1.0 - t) * omega) / sin_o
  let wb = @math.sin(t * omega) / sin_o
  let out = Array::makei(ad.length(), fn(i) { wa * ad[i] + wb * bd[i] })
  @jax_spec.Tensor::from_array(out, shape=a.shape())
}

///|
/// Task arithmetic merge `base + sum_i scale * (task_i - base)`.
pub fn task_arithmetic(
  base : @jax_spec.Tensor,
  tasks : Array[@jax_spec.Tensor],
  scale~ : Double = 1.0,
) -> @jax_spec.Tensor {
  let mut acc = base
  let s = @jax_spec.Tensor::scalar(scale)
  for t in tasks {
    acc = acc + (t - base) * s
  }
  acc
}

///|
/// TIES sign-consensus merge resolving conflicting parameter delta signs before averaging.
pub fn ties_merge(
  base : @jax_spec.Tensor,
  tasks : Array[@jax_spec.Tensor],
  density~ : Double = 0.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let bd = base.to_doubles()
  let n = bd.length()
  let tds = tasks.map(fn(t) { t.to_doubles() catch { _ => [] } })
  let out = bd.copy()
  for i = 0; i < n; i = i + 1 {
    let mut sum_s = 0.0
    for td in tds {
      let delta = td[i] - bd[i]
      if delta.abs() >= density {
        sum_s = sum_s + delta
      }
    }
    let maj = if sum_s >= 0.0 { 1.0 } else { -1.0 }
    let mut acc = 0.0
    let mut cnt = 0.0
    for td in tds {
      let delta = td[i] - bd[i]
      if delta.abs() >= density && delta * maj >= 0.0 {
        acc = acc + delta
        cnt = cnt + 1.0
      }
    }
    if cnt > 0.0 {
      out[i] = bd[i] + acc / cnt
    }
  }
  @jax_spec.Tensor::from_array(out, shape=base.shape())
}

///|
/// DARE random-drop and rescale delta merge.
pub fn dare_merge(
  base : @jax_spec.Tensor,
  task : @jax_spec.Tensor,
  drop_rate~ : Double = 0.2,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let bd = base.to_doubles()
  let td = task.to_doubles()
  let sb = Bytes::makei(8, fn(i) { ((seed >> (i * 8)) & 0xFFUL).to_byte() })
  let rng = @moonrand.seeded(sb)
  let scale = 1.0 / (1.0 - drop_rate)
  let out = Array::makei(bd.length(), fn(i) {
    if @moonrand.random(rng) < drop_rate {
      bd[i]
    } else {
      bd[i] + (td[i] - bd[i]) * scale
    }
  })
  @jax_spec.Tensor::from_array(out, shape=base.shape())
}

///|
/// Uniform Model Soup averaging a non-empty array of checkpoint tensors.
pub fn model_soup_uniform(
  models : ArrayView[@jax_spec.Tensor],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if models.is_empty() {
    raise @jax_spec.InvalidArgument(
      "model_soup_uniform: require at least one checkpoint",
    )
  }
  let mut acc = models[0]
  for i = 1; i < models.length(); i = i + 1 {
    acc = acc + models[i]
  }
  acc * @jax_spec.Tensor::scalar(1.0 / models.length().to_double())
}
