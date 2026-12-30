///|
/// Self-attention projection module (bidirectional or causal).
pub struct SelfAttn {
  dim : Int32
  causal : Bool
  wq : @nn.Linear
  wk : @nn.Linear
  wv : @nn.Linear
  wo : @nn.Linear
}

///|
/// Create a self-attention block over `dim` features.
pub fn SelfAttn::new(
  dim : Int32,
  causal~ : Bool = false,
  seed~ : UInt64 = 42UL,
) -> SelfAttn raise @jax_spec.Refused {
  {
    dim,
    causal,
    wq: @nn.Linear::new(dim, dim, bias=false, seed=seed + 1UL),
    wk: @nn.Linear::new(dim, dim, bias=false, seed=seed + 2UL),
    wv: @nn.Linear::new(dim, dim, bias=false, seed=seed + 3UL),
    wo: @nn.Linear::new(dim, dim, bias=false, seed=seed + 4UL),
  }
}

///|
pub impl @dl_mod.Module for SelfAttn with fn forward(self, x) {
  let q = @dl_mod.Module::forward(self.wq, x)
  let k = @dl_mod.Module::forward(self.wk, x)
  let v = @dl_mod.Module::forward(self.wv, x)
  let a = scaled_dot_product_attn(q, k, v, causal=self.causal)
  @dl_mod.Module::forward(self.wo, a)
}

///|
pub impl @dl_mod.Module for SelfAttn with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  for
    pair in [("wq", self.wq), ("wk", self.wk), ("wv", self.wv), ("wo", self.wo)] {
    for
      k, s in @dl_mod.Module::split(pair.1, prefix="\{prefix}.\{pair.0}").entries {
      sd.entries[k] = s
    }
  }
  sd
}

///|
pub impl @dl_mod.Module for SelfAttn with fn merge(self, sd, prefix~) {
  {
    dim: self.dim,
    causal: self.causal,
    wq: @dl_mod.Module::merge(self.wq, sd, prefix="\{prefix}.wq"),
    wk: @dl_mod.Module::merge(self.wk, sd, prefix="\{prefix}.wk"),
    wv: @dl_mod.Module::merge(self.wv, sd, prefix="\{prefix}.wv"),
    wo: @dl_mod.Module::merge(self.wo, sd, prefix="\{prefix}.wo"),
  }
}

///|
pub impl @dl_mod.Module for SelfAttn with fn summary_name(_self) {
  "SelfAttn"
}

///|
/// Cross-attention over query `q` and key/value context `kv`.
pub struct CrossAttn {
  wq : @nn.Linear
  wk : @nn.Linear
  wv : @nn.Linear
  wo : @nn.Linear
}

///|
/// Create a cross-attention block with separate query and key/value widths.
pub fn CrossAttn::new(
  dim : Int32,
  seed~ : UInt64 = 100UL,
) -> CrossAttn raise @jax_spec.Refused {
  {
    wq: @nn.Linear::new(dim, dim, bias=false, seed=seed + 1UL),
    wk: @nn.Linear::new(dim, dim, bias=false, seed=seed + 2UL),
    wv: @nn.Linear::new(dim, dim, bias=false, seed=seed + 3UL),
    wo: @nn.Linear::new(dim, dim, bias=false, seed=seed + 4UL),
  }
}

///|
/// Attend from query features to key/value context features.
pub fn CrossAttn::forward_cross(
  self : CrossAttn,
  q_in : @jax_spec.Tensor,
  kv_in : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let q = @dl_mod.Module::forward(self.wq, q_in)
  let k = @dl_mod.Module::forward(self.wk, kv_in)
  let v = @dl_mod.Module::forward(self.wv, kv_in)
  let a = scaled_dot_product_attn(q, k, v, causal=false)
  @dl_mod.Module::forward(self.wo, a)
}

///|
/// Low-rank Multi-Head Latent Attention (MLA) compressing KV cache into latent dimension `latent_dim`.
pub struct MultiHeadLatentAttn {
  wq : @nn.Linear
  w_kv_down : @nn.Linear
  wk_up : @nn.Linear
  wv_up : @nn.Linear
  wo : @nn.Linear
}

///|
/// Create a multi-head latent attention block with compressed projections.
pub fn MultiHeadLatentAttn::new(
  dim : Int32,
  latent_dim~ : Int32,
  seed~ : UInt64 = 200UL,
) -> MultiHeadLatentAttn raise @jax_spec.Refused {
  {
    wq: @nn.Linear::new(dim, dim, bias=false, seed=seed + 1UL),
    w_kv_down: @nn.Linear::new(dim, latent_dim, bias=false, seed=seed + 2UL),
    wk_up: @nn.Linear::new(latent_dim, dim, bias=false, seed=seed + 3UL),
    wv_up: @nn.Linear::new(latent_dim, dim, bias=false, seed=seed + 4UL),
    wo: @nn.Linear::new(dim, dim, bias=false, seed=seed + 5UL),
  }
}

///|
/// Run multi-head latent attention on query and latent inputs.
pub fn MultiHeadLatentAttn::forward_mla(
  self : MultiHeadLatentAttn,
  x : @jax_spec.Tensor,
  causal~ : Bool = true,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let q = @dl_mod.Module::forward(self.wq, x)
  let c = @dl_mod.Module::forward(self.w_kv_down, x)
  let k = @dl_mod.Module::forward(self.wk_up, c)
  let v = @dl_mod.Module::forward(self.wv_up, c)
  let a = scaled_dot_product_attn(q, k, v, causal~)
  @dl_mod.Module::forward(self.wo, a)
}

///|
/// Decoupled-RoPE Multi-Head Latent Attention (`MLA`): compresses content KV into `latent_dim`
/// while carrying rotary positional information in a separate even-dimensional `rope_dim` bypass.
pub struct Mla {
  dim : Int32
  latent_dim : Int32
  rope_dim : Int32
  wq_c : @nn.Linear
  wq_r : @nn.Linear
  w_kv_down : @nn.Linear
  wk_up : @nn.Linear
  wk_r : @nn.Linear
  wv_up : @nn.Linear
  wo : @nn.Linear
}

///|
/// Create a decoupled-RoPE `Mla` layer. Requires even `rope_dim >= 2`.
pub fn Mla::new(
  dim : Int32,
  latent_dim~ : Int32,
  rope_dim~ : Int32 = 4,
  seed~ : UInt64 = 250UL,
) -> Mla raise @jax_spec.Refused {
  if rope_dim < 2 || rope_dim % 2 != 0 || latent_dim <= 0 || dim <= 0 {
    raise @jax_spec.InvalidArgument(
      "Mla::new: require dim > 0, latent_dim > 0 and even rope_dim >= 2",
    )
  }
  {
    dim,
    latent_dim,
    rope_dim,
    wq_c: @nn.Linear::new(dim, dim, bias=false, seed=seed + 1UL),
    wq_r: @nn.Linear::new(dim, rope_dim, bias=false, seed=seed + 2UL),
    w_kv_down: @nn.Linear::new(dim, latent_dim, bias=false, seed=seed + 3UL),
    wk_up: @nn.Linear::new(latent_dim, dim, bias=false, seed=seed + 4UL),
    wk_r: @nn.Linear::new(dim, rope_dim, bias=false, seed=seed + 5UL),
    wv_up: @nn.Linear::new(latent_dim, dim, bias=false, seed=seed + 6UL),
    wo: @nn.Linear::new(dim, dim, bias=false, seed=seed + 7UL),
  }
}

///|
/// Forward decoupled-RoPE `Mla` returning `(output, compressed_kv_latent, rope_k)`.
pub fn Mla::forward_decoupled(
  self : Mla,
  x : @jax_spec.Tensor,
  causal~ : Bool = true,
) -> (@jax_spec.Tensor, @jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let qc = @dl_mod.Module::forward(self.wq_c, x)
  let qr = @nn.apply_rope(@dl_mod.Module::forward(self.wq_r, x))
  let c_kv = @dl_mod.Module::forward(self.w_kv_down, x)
  let kc = @dl_mod.Module::forward(self.wk_up, c_kv)
  let kr = @nn.apply_rope(@dl_mod.Module::forward(self.wk_r, x))
  let v = @dl_mod.Module::forward(self.wv_up, c_kv)
  let q = @jax_spec.concat([qc, qr], axis=1)
  let k = @jax_spec.concat([kc, kr], axis=1)
  let a = scaled_dot_product_attn(q, k, v, causal~)
  (@dl_mod.Module::forward(self.wo, a), c_kv, kr)
}

///|
/// Multi-head self-attention with query, key, value and output projections.
pub struct MultiHeadAttn {
  dim : Int32
  num_heads : Int32
  wq : @nn.Linear
  wk : @nn.Linear
  wv : @nn.Linear
  wo : @nn.Linear
}

///|
/// Create multi-head self-attention over `dim` features.
pub fn MultiHeadAttn::new(
  dim : Int32,
  num_heads~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> MultiHeadAttn raise @jax_spec.Refused {
  {
    dim,
    num_heads,
    wq: @nn.Linear::new(dim, dim, bias=false, seed~),
    wk: @nn.Linear::new(dim, dim, bias=false, seed=seed + 1UL),
    wv: @nn.Linear::new(dim, dim, bias=false, seed=seed + 2UL),
    wo: @nn.Linear::new(dim, dim, bias=false, seed=seed + 3UL),
  }
}

///|
pub impl @dl_mod.Module for MultiHeadAttn with fn forward(self, x) {
  let q = @dl_mod.Module::forward(self.wq, x)
  let k = @dl_mod.Module::forward(self.wk, x)
  let v = @dl_mod.Module::forward(self.wv, x)
  let scale = @jax_spec.Tensor::scalar(1.0 / self.dim.to_double().sqrt())
  let attn = @nn.softmax(q.matmul(k.transpose()) * scale)
  @dl_mod.Module::forward(self.wo, attn.matmul(v))
}

///|
pub impl @dl_mod.Module for MultiHeadAttn with fn split(self, prefix~) {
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
pub impl @dl_mod.Module for MultiHeadAttn with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    dim: self.dim,
    num_heads: self.num_heads,
    wq: @dl_mod.Module::merge(self.wq, sd, prefix="\{p}wq"),
    wk: @dl_mod.Module::merge(self.wk, sd, prefix="\{p}wk"),
    wv: @dl_mod.Module::merge(self.wv, sd, prefix="\{p}wv"),
    wo: @dl_mod.Module::merge(self.wo, sd, prefix="\{p}wo"),
  }
}

///|
pub impl @dl_mod.Module for MultiHeadAttn with fn summary_name(self) {
  "MultiHeadAttn(\{self.dim}, heads=\{self.num_heads})"
}

///|
/// Grouped-Query Attention (GQA) with optional causal masking over `[seq_len, dim]`.
pub struct GroupedQueryAttn {
  dim : Int32
  num_heads : Int32
  num_kv_heads : Int32
  causal : Bool
  wq : @nn.Linear
  wk : @nn.Linear
  wv : @nn.Linear
  wo : @nn.Linear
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
    wq: @nn.Linear::new(dim, dim, bias=false, seed~),
    wk: @nn.Linear::new(dim, kv_dim, bias=false, seed=seed + 1UL),
    wv: @nn.Linear::new(dim, kv_dim, bias=false, seed=seed + 2UL),
    wo: @nn.Linear::new(dim, dim, bias=false, seed=seed + 3UL),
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
