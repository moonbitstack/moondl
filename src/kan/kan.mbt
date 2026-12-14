///|
/// Kolmogorov-Arnold Network layer using Chebyshev polynomial basis `T_k(tanh(x))`.
pub struct KanLinear {
  in_features : Int32
  out_features : Int32
  degree : Int32
  coeffs : @jax_spec.Tensor
}

///|
pub fn KanLinear::new(
  in_features : Int32,
  out_features : Int32,
  degree~ : Int32 = 4,
) -> KanLinear raise @jax_spec.Refused {
  let n = in_features * (degree + 1)
  {
    in_features,
    out_features,
    degree,
    coeffs: @jax_spec.Tensor::from_array(
      Array::make((n * out_features).to_int(), 0.1),
      shape=[n, out_features],
    ),
  }
}

///|
pub impl @dl_mod.Module for KanLinear with fn forward(self, x) {
  let z = x.tanh()
  let n = x.shape()[0]
  let mut t_prev = @jax_spec.Tensor::ones([n, self.in_features])
  let mut t_curr = z
  let bases : Array[@jax_spec.Tensor] = [t_prev]
  if self.degree >= 1 {
    bases.push(t_curr)
  }
  let two = @jax_spec.Tensor::scalar(2.0)
  for _k = 2; _k <= self.degree.to_int(); _k = _k + 1 {
    let t_next = two * z * t_curr - t_prev
    bases.push(t_next)
    t_prev = t_curr
    t_curr = t_next
  }
  let mut acc = @jax_spec.Tensor::zeros([n, self.out_features])
  let cw = self.coeffs.to_doubles()
  let d_step = self.in_features.to_int()
  let out_f = self.out_features.to_int()
  for k = 0; k < bases.length(); k = k + 1 {
    let slice_vals : Array[Double] = []
    let base_off = k * d_step * out_f
    for i = 0; i < d_step * out_f; i = i + 1 {
      slice_vals.push(cw[base_off + i])
    }
    let w_k = @jax_spec.Tensor::from_array(slice_vals, shape=[
      self.in_features,
      self.out_features,
    ])
    acc = acc + bases[k].matmul(w_k)
  }
  acc
}

///|
pub impl @dl_mod.Module for KanLinear with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "coeffs" } else { "\{prefix}.coeffs" }
  sd.insert(p, @dl_mod.Param, self.coeffs)
  sd
}

///|
pub impl @dl_mod.Module for KanLinear with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "coeffs" } else { "\{prefix}.coeffs" }
  {
    in_features: self.in_features,
    out_features: self.out_features,
    degree: self.degree,
    coeffs: sd.get(p).unwrap_or(self.coeffs),
  }
}

///|
pub impl @dl_mod.Module for KanLinear with fn summary_name(self) {
  "KanLinear(\{self.in_features} -> \{self.out_features}, deg=\{self.degree})"
}
