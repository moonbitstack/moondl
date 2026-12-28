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
/// Create a selective state-space block over `dim` features with state width `state_dim`.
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
/// Run the recurrence over a sequence of step tensors and return outputs.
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

///|
/// Input-dependent selective SSM block projecting `dt`, `B`, and `C` from each input step.
pub struct SelectiveSsm {
  dim : Int32
  a_log : @jax_spec.Tensor
  w_dt : @jax_spec.Tensor
  w_b : @jax_spec.Tensor
  w_c : @jax_spec.Tensor
  d_skip : @jax_spec.Tensor
}

///|
/// Create a selective state-space model over `dim` features with state width `state_dim`.
pub fn SelectiveSsm::new(dim : Int32) -> SelectiveSsm raise @jax_spec.Refused {
  if dim <= 0 {
    raise @jax_spec.InvalidArgument("SelectiveSsm: dim must be > 0")
  }
  {
    dim,
    a_log: @jax_spec.Tensor::from_array(Array::make(dim.to_int(), -1.0), shape=[
      1, dim,
    ]),
    w_dt: @jax_spec.Tensor::from_array(Array::make(dim.to_int(), 0.1), shape=[
      1, dim,
    ]),
    w_b: @jax_spec.Tensor::from_array(Array::make(dim.to_int(), 0.2), shape=[
      1, dim,
    ]),
    w_c: @jax_spec.Tensor::from_array(Array::make(dim.to_int(), 0.5), shape=[
      1, dim,
    ]),
    d_skip: @jax_spec.Tensor::ones([1, dim]),
  }
}

///|
/// Run the selective recurrence over a sequence of step tensors.
pub fn SelectiveSsm::forward_seq(
  self : SelectiveSsm,
  seq_xs : Array[@jax_spec.Tensor],
) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused {
  let a_neg = -self.a_log.exp()
  let init_h = @jax_spec.Tensor::zeros([1, self.dim])
  let (_, ys) = @moonjax.scan(
    (h, x_t) => {
      let dt = (x_t * self.w_dt).sigmoid()
      let b_t = x_t * self.w_b
      let c_t = x_t * self.w_c
      let decay = (dt * a_neg).exp()
      let nh = h * decay + dt * b_t * x_t
      let yt = nh * c_t + x_t * self.d_skip
      (nh, yt)
    },
    init_h,
    seq_xs,
  )
  ys
}

///|
pub impl @dl_mod.Module for SelectiveSsm with fn forward(self, x) {
  let ys = self.forward_seq([x])
  ys[0]
}

///|
pub impl @dl_mod.Module for SelectiveSsm with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  sd.insert("\{p}a_log", @dl_mod.Param, self.a_log)
  sd.insert("\{p}w_dt", @dl_mod.Param, self.w_dt)
  sd.insert("\{p}w_b", @dl_mod.Param, self.w_b)
  sd.insert("\{p}w_c", @dl_mod.Param, self.w_c)
  sd.insert("\{p}d_skip", @dl_mod.Param, self.d_skip)
  sd
}

///|
pub impl @dl_mod.Module for SelectiveSsm with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    dim: self.dim,
    a_log: sd.get("\{p}a_log").unwrap_or(self.a_log),
    w_dt: sd.get("\{p}w_dt").unwrap_or(self.w_dt),
    w_b: sd.get("\{p}w_b").unwrap_or(self.w_b),
    w_c: sd.get("\{p}w_c").unwrap_or(self.w_c),
    d_skip: sd.get("\{p}d_skip").unwrap_or(self.d_skip),
  }
}

///|
pub impl @dl_mod.Module for SelectiveSsm with fn summary_name(self) {
  "SelectiveSsm(\{self.dim})"
}
