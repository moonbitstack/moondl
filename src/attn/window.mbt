///|
/// Kernelized linear attention `phi(Q)(phi(K)^T V) / (phi(Q) sum(phi(K)))` with `phi(x) = elu(x) + 1`.
pub fn linear_attn(
  q : @jax_spec.Tensor,
  k : @jax_spec.Tensor,
  v : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let qp = @nn.elu(q) + @jax_spec.Tensor::scalar(1.0)
  let kp = @nn.elu(k) + @jax_spec.Tensor::scalar(1.0)
  let kv = kp.transpose().matmul(v)
  let num = qp.matmul(kv)
  let ks = kp.sum(axis=0).reshape([k.shape()[1], 1])
  let den = qp.matmul(ks) + @jax_spec.Tensor::scalar(1.0e-6)
  num / den
}

///|
/// Bidirectional Attention Flow (BiDAF) context-to-query & query-to-context fusion.
pub fn bidaf_attn(
  context : @jax_spec.Tensor,
  query : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let c2q = scaled_dot_product_attn(context, query, query, causal=false)
  let q2c = scaled_dot_product_attn(query, context, context, causal=false).mean(
    axis=0,
  )
  let bcast = q2c.reshape([1, context.shape()[1]]).broadcast_to(context.shape())
  @jax_spec.concat([context, c2q, context * c2q, context * bcast], axis=1)
}

///|
/// Partitioned 1D window attention (W-MSA / SW-MSA style).
pub fn window_attn_1d(
  x : @jax_spec.Tensor,
  window_size~ : Int32 = 4,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let t = x.shape()[0]
  let chunks : Array[@jax_spec.Tensor] = []
  let mut s = 0
  while s < t {
    let e = if s + window_size < t { s + window_size } else { t }
    let w = x.slice_axis(start=s, end=e, axis=0)
    chunks.push(scaled_dot_product_attn(w, w, w, causal=false))
    s = s + window_size
  }
  @jax_spec.concat(chunks, axis=0)
}
