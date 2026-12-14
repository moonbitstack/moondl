///|
/// Closed-form Continuous-depth Liquid Neural Network cell (CfC).
pub struct CfcCell {
  in_features : Int32
  hidden_dim : Int32
  w_f : @jax_spec.Tensor
  w_h : @jax_spec.Tensor
}

///|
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
