///|
/// Standard scaled dot-product attention with optional causal mask and KV scaling.
pub fn scaled_dot_product_attn(
  q : @jax_spec.Tensor,
  k : @jax_spec.Tensor,
  v : @jax_spec.Tensor,
  causal~ : Bool = false,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let qsh = q.shape()
  let ksh = k.shape()
  if qsh.length() != 2 || ksh.length() != 2 {
    raise @jax_spec.RankMismatch("attention expects 2D [T, D] tensors")
  }
  let (tq, d) = (qsh[0], qsh[1])
  let tk = ksh[0]
  let scale = 1.0 / d.to_double().sqrt()
  let scores = q.matmul(k.transpose()) * @jax_spec.Tensor::scalar(scale)
  let s_data = scores.to_doubles()
  if causal {
    for i = 0; i < tq; i = i + 1 {
      for j = 0; j < tk; j = j + 1 {
        if j > i {
          s_data[i * tk + j] = -1.0e30
        }
      }
    }
  }
  let out = Array::make(tq * v.shape()[1], 0.0)
  let dv = v.shape()[1]
  let vd = v.to_doubles()
  for i = 0; i < tq; i = i + 1 {
    let mut m = -1.0e308
    for j = 0; j < tk; j = j + 1 {
      let val = s_data[i * tk + j]
      if val > m {
        m = val
      }
    }
    let mut sum_e = 0.0
    let probs = Array::make(tk, 0.0)
    for j = 0; j < tk; j = j + 1 {
      let e = @math.exp(s_data[i * tk + j] - m)
      probs[j] = e
      sum_e = sum_e + e
    }
    for j = 0; j < tk; j = j + 1 {
      let w = probs[j] / sum_e
      for c = 0; c < dv; c = c + 1 {
        out[i * dv + c] = out[i * dv + c] + w * vd[j * dv + c]
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[tq, dv])
}

///|
/// Tiled online-softmax FlashAttention matching dense `scaled_dot_product_attn` to machine precision.
pub fn flash_attn_tiled(
  q : @jax_spec.Tensor,
  k : @jax_spec.Tensor,
  v : @jax_spec.Tensor,
  block_size~ : Int32 = 4,
  causal~ : Bool = false,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let (tq, d) = (q.shape()[0], q.shape()[1])
  let tk = k.shape()[0]
  let dv = v.shape()[1]
  let scale = 1.0 / d.to_double().sqrt()
  let qd = q.to_doubles()
  let kd = k.to_doubles()
  let vd = v.to_doubles()
  let out = Array::make(tq * dv, 0.0)
  let bs = if block_size < 1 { 1 } else { block_size }
  for i = 0; i < tq; i = i + 1 {
    let mut m_prev = -1.0e308
    let mut l_prev = 0.0
    let acc = Array::make(dv, 0.0)
    let mut start = 0
    while start < tk {
      let end = if start + bs < tk { start + bs } else { tk }
      let mut m_blk = m_prev
      let s_blk = Array::make(end - start, -1.0e30)
      for j = start; j < end; j = j + 1 {
        if causal && j > i {
          continue
        }
        let mut dot = 0.0
        for p = 0; p < d; p = p + 1 {
          dot = dot + qd[i * d + p] * kd[j * d + p]
        }
        let sc = dot * scale
        s_blk[j - start] = sc
        if sc > m_blk {
          m_blk = sc
        }
      }
      let rescale = if l_prev == 0.0 { 0.0 } else { @math.exp(m_prev - m_blk) }
      let mut l_new = l_prev * rescale
      for c = 0; c < dv; c = c + 1 {
        acc[c] = acc[c] * rescale
      }
      for j = start; j < end; j = j + 1 {
        if causal && j > i {
          continue
        }
        let p = @math.exp(s_blk[j - start] - m_blk)
        l_new = l_new + p
        for c = 0; c < dv; c = c + 1 {
          acc[c] = acc[c] + p * vd[j * dv + c]
        }
      }
      m_prev = m_blk
      l_prev = l_new
      start = start + bs
    }
    for c = 0; c < dv; c = c + 1 {
      out[i * dv + c] = if l_prev > 0.0 { acc[c] / l_prev } else { 0.0 }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[tq, dv])
}

///|
/// Build a `@moontile/kernel.KernelSpec` descriptor for tiled FlashAttention.
pub fn flash_attn_tile_spec(
  seq_len~ : Int32,
  head_dim~ : Int32,
  staged~ : Bool = true,
) -> @tile_kernel.KernelSpec {
  @tile_kernel.flash_attn_spec(
    "moondl_flash_attn",
    seq_len~,
    head_dim~,
    staged~,
  )
}

///|
/// Construct a swizzled shared-memory tile layout cube for FlashAttention blocks.
pub fn flash_attn_shared_cube(
  block_rows~ : Int32,
  head_dim~ : Int32,
  swizzle_bits~ : Int32 = 3,
) -> @tile_layout.Cube {
  @tile_layout.Cube::new(
    @tile_layout.compact([block_rows, head_dim]),
    swizzle=@tile_layout.Swizzle::new(swizzle_bits, 0, 3),
  )
}

///|
/// Verify shared-memory bank-conflict freedom for a swizzled FlashAttention tile via `@moontile/layout`.
pub fn verify_flash_tile_bank_free(
  block_rows~ : Int32,
  head_dim~ : Int32,
  banks~ : Int32 = 32,
) -> Bool raise @jax_spec.Refused {
  @tile_layout.verify_bank_conflict_free(
    flash_attn_shared_cube(block_rows~, head_dim~),
    banks~,
  ) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
}

///|
/// Execute tiled online-softmax FlashAttention and return the matching `@moontile/kernel.KernelSpec`.
pub fn flash_attn_fused(
  q : @jax_spec.Tensor,
  k : @jax_spec.Tensor,
  v : @jax_spec.Tensor,
  block_size~ : Int32 = 4,
  causal~ : Bool = false,
) -> (@jax_spec.Tensor, @tile_kernel.KernelSpec) raise @jax_spec.Refused {
  let out = flash_attn_tiled(q, k, v, block_size~, causal~)
  let spec = flash_attn_tile_spec(
    seq_len=q.shape()[0],
    head_dim=q.shape()[1],
    staged=true,
  )
  (out, spec)
}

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
/// Partitioned 2D window attention (W-MSA / SW-MSA style).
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

///|
/// Transformer encoder layer (Pre-LN self-attention + SwiGLU-style FFN).
pub struct TransformerEncoderLayer {
  ln1 : @nn.LayerNorm
  attn : SelfAttn
  ln2 : @nn.LayerNorm
  ff1 : @nn.Linear
  ff2 : @nn.Linear
}

///|
/// Create a post-norm Transformer encoder layer.
pub fn TransformerEncoderLayer::new(
  dim : Int32,
  ff_dim~ : Int32,
  seed~ : UInt64 = 300UL,
) -> TransformerEncoderLayer raise @jax_spec.Refused {
  {
    ln1: @nn.LayerNorm::new(dim),
    attn: SelfAttn::new(dim, causal=false, seed~),
    ln2: @nn.LayerNorm::new(dim),
    ff1: @nn.Linear::new(dim, ff_dim, seed=seed + 10UL),
    ff2: @nn.Linear::new(ff_dim, dim, seed=seed + 20UL),
  }
}

///|
pub impl @dl_mod.Module for TransformerEncoderLayer with fn forward(self, x) {
  let h1 = x +
    @dl_mod.Module::forward(self.attn, @dl_mod.Module::forward(self.ln1, x))
  let f = @nn.gelu(
    @dl_mod.Module::forward(self.ff1, @dl_mod.Module::forward(self.ln2, h1)),
  )
  h1 + @dl_mod.Module::forward(self.ff2, f)
}

///|
pub impl @dl_mod.Module for TransformerEncoderLayer with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  for k, s in @dl_mod.Module::split(self.ln1, prefix="\{prefix}.ln1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.attn, prefix="\{prefix}.attn").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ln2, prefix="\{prefix}.ln2").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ff1, prefix="\{prefix}.ff1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ff2, prefix="\{prefix}.ff2").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for TransformerEncoderLayer with fn merge(
  self,
  sd,
  prefix~,
) {
  {
    ln1: @dl_mod.Module::merge(self.ln1, sd, prefix="\{prefix}.ln1"),
    attn: @dl_mod.Module::merge(self.attn, sd, prefix="\{prefix}.attn"),
    ln2: @dl_mod.Module::merge(self.ln2, sd, prefix="\{prefix}.ln2"),
    ff1: @dl_mod.Module::merge(self.ff1, sd, prefix="\{prefix}.ff1"),
    ff2: @dl_mod.Module::merge(self.ff2, sd, prefix="\{prefix}.ff2"),
  }
}

///|
pub impl @dl_mod.Module for TransformerEncoderLayer with fn summary_name(_self) {
  "TransformerEncoderLayer"
}
