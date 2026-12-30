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
/// Variable-length block-diagonal FlashAttention driven by cumulative sequence offsets `cu_seqlens`.
/// Strictly isolates each packed segment `[cu_seqlens[i], cu_seqlens[i+1])` with zero cross-segment leakage.
pub fn flash_attn_varlen(
  q : @jax_spec.Tensor,
  k : @jax_spec.Tensor,
  v : @jax_spec.Tensor,
  cu_seqlens : ArrayView[Int32],
  block_size~ : Int32 = 4,
  causal~ : Bool = true,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if cu_seqlens.length() < 2 || cu_seqlens[0] != 0 {
    raise @jax_spec.InvalidArgument(
      "flash_attn_varlen: cu_seqlens must start at 0 with >= 2 entries",
    )
  }
  let total = q.shape()[0]
  if cu_seqlens[cu_seqlens.length() - 1] != total {
    raise @jax_spec.ShapeMismatch(
      "flash_attn_varlen: final cu_seqlens entry must match sequence length",
    )
  }
  let segs : Array[@jax_spec.Tensor] = []
  for i = 0; i + 1 < cu_seqlens.length(); i = i + 1 {
    let s = cu_seqlens[i]
    let e = cu_seqlens[i + 1]
    if e < s {
      raise @jax_spec.InvalidArgument(
        "flash_attn_varlen: cu_seqlens must be non-decreasing",
      )
    }
    if e > s {
      let qs = q.slice_axis(start=s, end=e, axis=0)
      let ks = k.slice_axis(start=s, end=e, axis=0)
      let vs = v.slice_axis(start=s, end=e, axis=0)
      segs.push(flash_attn_tiled(qs, ks, vs, block_size~, causal~))
    }
  }
  @jax_spec.concat(segs, axis=0)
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
