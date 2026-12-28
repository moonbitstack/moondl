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
/// Grouped-Query Attention (GQA) with optional causal masking over `[seq_len, dim]`.
pub struct GroupedQueryAttn {
  dim : Int32
  num_heads : Int32
  num_kv_heads : Int32
  causal : Bool
  wq : Linear
  wk : Linear
  wv : Linear
  wo : Linear
}

///|
/// Create a grouped-query attention layer with `num_heads` query heads and `num_kv_heads` key/value heads.
pub fn GroupedQueryAttn::new(
  dim : Int32,
  num_heads~ : Int32 = 4,
  num_kv_heads~ : Int32 = 2,
  causal~ : Bool = false,
  seed~ : UInt64 = 42UL,
) -> GroupedQueryAttn raise @jax_spec.Refused {
  if dim <= 0 || num_heads <= 0 || num_kv_heads <= 0 {
    raise @jax_spec.InvalidArgument("GroupedQueryAttn: dimensions must be > 0")
  }
  if dim % num_heads != 0 || num_heads % num_kv_heads != 0 {
    raise @jax_spec.InvalidArgument(
      "GroupedQueryAttn: require dim % num_heads == 0 and num_heads % num_kv_heads == 0",
    )
  }
  let head_dim = dim / num_heads
  let kv_dim = num_kv_heads * head_dim
  {
    dim,
    num_heads,
    num_kv_heads,
    causal,
    wq: Linear::new(dim, dim, bias=false, seed~),
    wk: Linear::new(dim, kv_dim, bias=false, seed=seed + 1UL),
    wv: Linear::new(dim, kv_dim, bias=false, seed=seed + 2UL),
    wo: Linear::new(dim, dim, bias=false, seed=seed + 3UL),
  }
}

///|
pub impl @dl_mod.Module for GroupedQueryAttn with fn forward(self, x) {
  let sh = x.shape()
  if x.aval().shape.length() != 2 || sh[1] != self.dim {
    return x
  }
  let seq_len = sh[0].to_int()
  let d = self.dim.to_int()
  let nh = self.num_heads.to_int()
  let nkv = self.num_kv_heads.to_int()
  let hd = d / nh
  let group = nh / nkv
  let kv_dim = nkv * hd
  let qv = @dl_mod.Module::forward(self.wq, x).to_doubles()
  let kv_k = @dl_mod.Module::forward(self.wk, x).to_doubles()
  let kv_v = @dl_mod.Module::forward(self.wv, x).to_doubles()
  let scale = 1.0 / hd.to_double().sqrt()
  let ctx = Array::make(seq_len * d, 0.0)
  for h = 0; h < nh; h = h + 1 {
    let kvh = h / group
    for qi = 0; qi < seq_len; qi = qi + 1 {
      let max_k = if self.causal { qi + 1 } else { seq_len }
      let scores = Array::make(max_k, 0.0)
      let mut max_s = -1.0e300
      for ki = 0; ki < max_k; ki = ki + 1 {
        let mut dot = 0.0
        for j = 0; j < hd; j = j + 1 {
          dot = dot + qv[qi * d + h * hd + j] * kv_k[ki * kv_dim + kvh * hd + j]
        }
        let s = dot * scale
        scores[ki] = s
        if s > max_s {
          max_s = s
        }
      }
      let mut sum_e = 0.0
      for ki = 0; ki < max_k; ki = ki + 1 {
        let e = @math.exp(scores[ki] - max_s)
        scores[ki] = e
        sum_e = sum_e + e
      }
      for j = 0; j < hd; j = j + 1 {
        let mut acc = 0.0
        for ki = 0; ki < max_k; ki = ki + 1 {
          acc = acc + scores[ki] / sum_e * kv_v[ki * kv_dim + kvh * hd + j]
        }
        ctx[qi * d + h * hd + j] = acc
      }
    }
  }
  let ctx_t = @jax_spec.Tensor::from_array(ctx, shape=[seq_len, d])
  @dl_mod.Module::forward(self.wo, ctx_t)
}

///|
pub impl @dl_mod.Module for GroupedQueryAttn with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  for k, s in @dl_mod.Module::split(self.wq, prefix="\{p}wq").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.wk, prefix="\{p}wk").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.wv, prefix="\{p}wv").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.wo, prefix="\{p}wo").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for GroupedQueryAttn with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    dim: self.dim,
    num_heads: self.num_heads,
    num_kv_heads: self.num_kv_heads,
    causal: self.causal,
    wq: @dl_mod.Module::merge(self.wq, sd, prefix="\{p}wq"),
    wk: @dl_mod.Module::merge(self.wk, sd, prefix="\{p}wk"),
    wv: @dl_mod.Module::merge(self.wv, sd, prefix="\{p}wv"),
    wo: @dl_mod.Module::merge(self.wo, sd, prefix="\{p}wo"),
  }
}

///|
pub impl @dl_mod.Module for GroupedQueryAttn with fn summary_name(self) {
  "GroupedQueryAttn(\{self.dim}, q=\{self.num_heads}, kv=\{self.num_kv_heads})"
}
