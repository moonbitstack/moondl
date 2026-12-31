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
