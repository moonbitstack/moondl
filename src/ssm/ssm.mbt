///|
/// Selective State Space Sequence block (Mamba-style scan over `@moonjax.scan`).
pub struct MambaBlock {
  dim : Int32
  state_dim : Int32
  a_log : @jax_spec.Tensor
  b_proj : @jax_spec.Tensor
  c_proj : @jax_spec.Tensor
  d_skip : @jax_spec.Tensor
}

///|
pub fn MambaBlock::new(
  dim : Int32,
  state_dim~ : Int32 = 4,
) -> MambaBlock raise @jax_spec.Refused {
  {
    dim,
    state_dim,
    a_log: @jax_spec.Tensor::from_array(Array::make(dim.to_int(), -1.0), shape=[
      1, dim,
    ]),
    b_proj: @jax_spec.Tensor::from_array(Array::make(dim.to_int(), 0.2), shape=[
      1, dim,
    ]),
    c_proj: @jax_spec.Tensor::from_array(Array::make(dim.to_int(), 0.5), shape=[
      1, dim,
    ]),
    d_skip: @jax_spec.Tensor::ones([1, dim]),
  }
}

///|
pub fn MambaBlock::forward_seq(
  self : MambaBlock,
  seq_xs : Array[@jax_spec.Tensor],
) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused {
  let a_decay = (-self.a_log.exp()).exp()
  let init_h = @jax_spec.Tensor::zeros([1, self.dim])
  let (_, ys) = @moonjax.scan(
    (h, x_t) => {
      let nh = h * a_decay + x_t * self.b_proj
      let yt = nh * self.c_proj + x_t * self.d_skip
      (nh, yt)
    },
    init_h,
    seq_xs,
  )
  ys
}

///|
pub impl @dl_mod.Module for MambaBlock with fn forward(self, x) {
  let ys = self.forward_seq([x])
  ys[0]
}

///|
pub impl @dl_mod.Module for MambaBlock with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  sd.insert("\{p}a_log", @dl_mod.Param, self.a_log)
  sd.insert("\{p}b_proj", @dl_mod.Param, self.b_proj)
  sd.insert("\{p}c_proj", @dl_mod.Param, self.c_proj)
  sd.insert("\{p}d_skip", @dl_mod.Param, self.d_skip)
  sd
}

///|
pub impl @dl_mod.Module for MambaBlock with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    dim: self.dim,
    state_dim: self.state_dim,
    a_log: sd.get("\{p}a_log").unwrap_or(self.a_log),
    b_proj: sd.get("\{p}b_proj").unwrap_or(self.b_proj),
    c_proj: sd.get("\{p}c_proj").unwrap_or(self.c_proj),
    d_skip: sd.get("\{p}d_skip").unwrap_or(self.d_skip),
  }
}

///|
pub impl @dl_mod.Module for MambaBlock with fn summary_name(self) {
  "MambaBlock(\{self.dim}, state=\{self.state_dim})"
}
