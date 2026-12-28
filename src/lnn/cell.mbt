///|
/// Closed-form Continuous-depth Liquid Neural Network cell (CfC).
pub struct CfcCell {
  in_features : Int32
  hidden_dim : Int32
  w_f : @jax_spec.Tensor
  w_h : @jax_spec.Tensor
}

///|
/// Create a closed-form liquid cell mapping `in_features` to `hidden_dim`.
pub fn CfcCell::new(
  in_features : Int32,
  hidden_dim : Int32,
) -> CfcCell raise @jax_spec.Refused {
  {
    in_features,
    hidden_dim,
    w_f: @jax_spec.Tensor::from_array(
      Array::make((in_features * hidden_dim).to_int(), 0.1),
      shape=[in_features, hidden_dim],
    ),
    w_h: @jax_spec.Tensor::from_array(
      Array::make((in_features * hidden_dim).to_int(), 0.2),
      shape=[in_features, hidden_dim],
    ),
  }
}

///|
/// Advance one liquid step from `h_prev` with input `x` and time step `dt`.
pub fn CfcCell::step(
  self : CfcCell,
  x : @jax_spec.Tensor,
  h_prev : @jax_spec.Tensor,
  dt~ : Double = 0.1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let gate = (x.matmul(self.w_f) * @jax_spec.Tensor::scalar(dt)).sigmoid()
  let cand = x.matmul(self.w_h).tanh()
  let one = @jax_spec.Tensor::scalar(1.0)
  gate * cand + (one - gate) * h_prev
}

///|
pub impl @dl_mod.Module for CfcCell with fn forward(self, x) {
  let h0 = @jax_spec.Tensor::zeros([x.shape()[0], self.hidden_dim])
  self.step(x, h0)
}

///|
pub impl @dl_mod.Module for CfcCell with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  sd.insert("\{p}w_f", @dl_mod.Param, self.w_f)
  sd.insert("\{p}w_h", @dl_mod.Param, self.w_h)
  sd
}

///|
pub impl @dl_mod.Module for CfcCell with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    in_features: self.in_features,
    hidden_dim: self.hidden_dim,
    w_f: sd.get("\{p}w_f").unwrap_or(self.w_f),
    w_h: sd.get("\{p}w_h").unwrap_or(self.w_h),
  }
}

///|
pub impl @dl_mod.Module for CfcCell with fn summary_name(self) {
  "CfcCell(\{self.in_features} -> \{self.hidden_dim})"
}

///|
/// Unroll a `CfcCell` across a sequence of inputs.
pub fn CfcCell::forward_seq(
  self : CfcCell,
  seq_xs : Array[@jax_spec.Tensor],
  dt~ : Double = 0.1,
) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused {
  if seq_xs.length() == 0 {
    return []
  }
  let mut h = @jax_spec.Tensor::zeros([seq_xs[0].shape()[0], self.hidden_dim])
  let outs : Array[@jax_spec.Tensor] = []
  for x in seq_xs {
    h = self.step(x, h, dt~)
    outs.push(h)
  }
  outs
}

///|
/// Liquid Time-Constant (LTC) cell advancing hidden state with an adaptive ODE Euler step.
pub struct LtcCell {
  in_features : Int32
  hidden_dim : Int32
  w_in : @jax_spec.Tensor
  w_rec : @jax_spec.Tensor
  tau_log : @jax_spec.Tensor
}

///|
/// Create a liquid time-constant cell mapping `in_features` to `hidden_dim`.
pub fn LtcCell::new(
  in_features : Int32,
  hidden_dim : Int32,
) -> LtcCell raise @jax_spec.Refused {
  if in_features <= 0 || hidden_dim <= 0 {
    raise @jax_spec.InvalidArgument("LtcCell::new: dimensions must be > 0")
  }
  {
    in_features,
    hidden_dim,
    w_in: @jax_spec.Tensor::from_array(
      Array::make((in_features * hidden_dim).to_int(), 0.15),
      shape=[in_features, hidden_dim],
    ),
    w_rec: @jax_spec.Tensor::from_array(
      Array::make((hidden_dim * hidden_dim).to_int(), 0.05),
      shape=[hidden_dim, hidden_dim],
    ),
    tau_log: @jax_spec.Tensor::zeros([1, hidden_dim]),
  }
}

///|
/// Advance one liquid time-constant step with input `x` and step size `dt`.
pub fn LtcCell::step(
  self : LtcCell,
  x : @jax_spec.Tensor,
  h_prev : @jax_spec.Tensor,
  dt~ : Double = 0.05,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let tau = self.tau_log.exp().broadcast_to(h_prev.shape())
  let syn = (x.matmul(self.w_in) + h_prev.matmul(self.w_rec)).tanh()
  let dh = -h_prev / tau + syn * (@jax_spec.Tensor::scalar(1.0) - h_prev)
  h_prev + dh * @jax_spec.Tensor::scalar(dt)
}

///|
pub impl @dl_mod.Module for LtcCell with fn forward(self, x) {
  let h0 = @jax_spec.Tensor::zeros([x.shape()[0], self.hidden_dim])
  self.step(x, h0)
}

///|
pub impl @dl_mod.Module for LtcCell with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  sd.insert("\{p}w_in", @dl_mod.Param, self.w_in)
  sd.insert("\{p}w_rec", @dl_mod.Param, self.w_rec)
  sd.insert("\{p}tau_log", @dl_mod.Param, self.tau_log)
  sd
}

///|
pub impl @dl_mod.Module for LtcCell with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    in_features: self.in_features,
    hidden_dim: self.hidden_dim,
    w_in: sd.get("\{p}w_in").unwrap_or(self.w_in),
    w_rec: sd.get("\{p}w_rec").unwrap_or(self.w_rec),
    tau_log: sd.get("\{p}tau_log").unwrap_or(self.tau_log),
  }
}

///|
pub impl @dl_mod.Module for LtcCell with fn summary_name(self) {
  "LtcCell(\{self.in_features} -> \{self.hidden_dim})"
}
