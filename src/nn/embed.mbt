///|
/// Embedding lookup table mapping integer token ids to dense vectors.
pub struct Embedding {
  num_embeddings : Int32
  dim : Int32
  weight : @jax_spec.Tensor
}

///|
/// Create an embedding table with `num_embeddings` rows of width `dim`.
pub fn Embedding::new(
  num_embeddings : Int32,
  dim : Int32,
  seed~ : UInt64 = 42UL,
) -> Embedding raise @jax_spec.Refused {
  { num_embeddings, dim, weight: xavier_uniform(num_embeddings, dim, seed~), }
}

///|
/// Look up a batch of token ids returning `[len(ids), dim]`.
pub fn Embedding::lookup(
  self : Embedding,
  ids : Array[Int32],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let wv = self.weight.to_doubles()
  let d = self.dim.to_int()
  let out : Array[Double] = []
  for id in ids {
    let base = id.to_int() * d
    for j = 0; j < d; j = j + 1 {
      out.push(wv[base + j])
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[ids.length(), self.dim])
}

///|
/// Rotary Positional Embedding (RoPE) applied over `[seq_len, dim]` tensors
/// (interleaved pairs `(2i, 2i+1)`).
pub fn apply_rope(
  x : @jax_spec.Tensor,
  base~ : Double = 10000.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 2 || sh[1] % 2 != 0 {
    raise @jax_spec.InvalidArgument(
      "apply_rope: expected 2D [seq_len, even_dim] tensor",
    )
  }
  let seq_len = sh[0].to_int()
  let dim = sh[1].to_int()
  let xv = x.to_doubles()
  let out = Array::make(seq_len * dim, 0.0)
  for pos = 0; pos < seq_len; pos = pos + 1 {
    let row = pos * dim
    let mut i = 0
    while i < dim {
      let theta = pos.to_double() /
        @math.pow(base, i.to_double() / dim.to_double())
      let cos_t = @math.cos(theta)
      let sin_t = @math.sin(theta)
      let x0 = xv[row + i]
      let x1 = xv[row + i + 1]
      out[row + i] = x0 * cos_t - x1 * sin_t
      out[row + i + 1] = x0 * sin_t + x1 * cos_t
      i = i + 2
    }
  }
  @jax_spec.Tensor::from_array(out, shape=sh)
}

///|
/// YaRN NTK-by-parts rotary embedding with logarithmic temperature scaling for long-context extrapolation.
pub fn apply_yarn_rope(
  x : @jax_spec.Tensor,
  scale~ : Double = 1.0,
  base~ : Double = 10000.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 2 || sh[1] % 2 != 0 || scale <= 0.0 {
    raise @jax_spec.InvalidArgument(
      "apply_yarn_rope: expected 2D [seq_len, even_dim] and scale > 0",
    )
  }
  let seq_len = sh[0].to_int()
  let dim = sh[1].to_int()
  let mscale = if scale > 1.0 { 0.1 * @math.ln(scale) + 1.0 } else { 1.0 }
  let xv = x.to_doubles()
  let out = Array::make(seq_len * dim, 0.0)
  for pos = 0; pos < seq_len; pos = pos + 1 {
    let row = pos * dim
    let mut i = 0
    while i < dim {
      let inv_freq = 1.0 /
        (@math.pow(base, i.to_double() / dim.to_double()) * scale)
      let theta = pos.to_double() * inv_freq
      let cos_t = @math.cos(theta) * mscale
      let sin_t = @math.sin(theta) * mscale
      let x0 = xv[row + i]
      let x1 = xv[row + i + 1]
      out[row + i] = x0 * cos_t - x1 * sin_t
      out[row + i + 1] = x0 * sin_t + x1 * cos_t
      i = i + 2
    }
  }
  @jax_spec.Tensor::from_array(out, shape=sh)
}

///|
/// Multimodal 3D rotary position embedding (`M-RoPE`) partitioning channels across `(t, h, w)` axes.
/// Reduces exactly to standard 1D `apply_rope` when `pos_t == pos_h == pos_w`.
pub fn apply_mrope(
  x : @jax_spec.Tensor,
  pos_t : ArrayView[Int32],
  pos_h : ArrayView[Int32],
  pos_w : ArrayView[Int32],
  base~ : Double = 10000.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 2 || sh[1] % 2 != 0 {
    raise @jax_spec.InvalidArgument(
      "apply_mrope: expected 2D [seq_len, even_dim]",
    )
  }
  let seq_len = sh[0].to_int()
  let dim = sh[1].to_int()
  if pos_t.length() != seq_len ||
    pos_h.length() != seq_len ||
    pos_w.length() != seq_len {
    raise @jax_spec.ShapeMismatch(
      "apply_mrope: position arrays must match seq_len",
    )
  }
  let pairs = dim / 2
  let t_end = pairs / 3
  let h_end = t_end + pairs / 3
  let xv = x.to_doubles()
  let out = Array::make(seq_len * dim, 0.0)
  for pos = 0; pos < seq_len; pos = pos + 1 {
    let row = pos * dim
    for p = 0; p < pairs; p = p + 1 {
      let coord = if p < t_end {
        pos_t[pos]
      } else if p < h_end {
        pos_h[pos]
      } else {
        pos_w[pos]
      }
      let i = p * 2
      let theta = coord.to_double() /
        @math.pow(base, i.to_double() / dim.to_double())
      let cos_t = @math.cos(theta)
      let sin_t = @math.sin(theta)
      let x0 = xv[row + i]
      let x1 = xv[row + i + 1]
      out[row + i] = x0 * cos_t - x1 * sin_t
      out[row + i + 1] = x0 * sin_t + x1 * cos_t
    }
  }
  @jax_spec.Tensor::from_array(out, shape=sh)
}
