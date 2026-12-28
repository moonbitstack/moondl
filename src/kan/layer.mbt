///|
/// Kolmogorov-Arnold Network layer using Chebyshev polynomial basis `T_k(tanh(x))`.
pub struct KanLinear {
  in_features : Int32
  out_features : Int32
  degree : Int32
  coeffs : @jax_spec.Tensor
}

///|
/// Create a KAN layer with Chebyshev polynomial edges of the given `degree`.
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
  // Build the full basis matrix with tensor operations so gradients flow into
  // both the input and the coefficients without materialising traced values.
  let total = self.in_features * (self.degree + 1)
  let shape3 : Array[Int32] = [n, self.degree + 1, self.in_features]
  let mut phi = @jax_spec.Tensor::zeros([n, total])
  let in_f = self.in_features.to_int()
  let basis_count = self.degree.to_int() + 1
  for k = 0; k < bases.length(); k = k + 1 {
    // The mask spans [1, basis, in] so only the batch axis is broadcast; this
    // keeps the reverse pass well-formed for both input and coefficient grads.
    let mask_vals : Array[Double] = Array::makei(basis_count * in_f, idx => {
      if idx / in_f == k {
        1.0
      } else {
        0.0
      }
    })
    let mask = @jax_spec.Tensor::from_array(mask_vals, shape=[
      1,
      self.degree + 1,
      self.in_features,
    ])
    let expanded = bases[k]
      .reshape([n, 1, self.in_features])
      .broadcast_to(shape3) *
      mask
    phi = phi + expanded.reshape([n, total])
  }
  phi.matmul(self.coeffs)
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

///|
/// Grid-based B-spline KAN layer combining SiLU base residual with hat/cubic B-spline basis functions.
pub struct BSplineKanLinear {
  in_features : Int32
  out_features : Int32
  grid_size : Int32
  grid_min : Double
  grid_max : Double
  base_weight : @jax_spec.Tensor
  spline_weight : @jax_spec.Tensor
}

///|
/// Create a B-spline KAN layer with the given grid range and size.
pub fn BSplineKanLinear::new(
  in_features : Int32,
  out_features : Int32,
  grid_size~ : Int32 = 5,
  grid_min~ : Double = -2.0,
  grid_max~ : Double = 2.0,
) -> BSplineKanLinear raise @jax_spec.Refused {
  if in_features <= 0 ||
    out_features <= 0 ||
    grid_size <= 0 ||
    grid_min >= grid_max {
    raise @jax_spec.InvalidArgument("BSplineKanLinear::new: invalid config")
  }
  let n_basis = in_features * grid_size
  {
    in_features,
    out_features,
    grid_size,
    grid_min,
    grid_max,
    base_weight: @jax_spec.Tensor::from_array(
      Array::make((in_features * out_features).to_int(), 0.1),
      shape=[in_features, out_features],
    ),
    spline_weight: @jax_spec.Tensor::from_array(
      Array::make((n_basis * out_features).to_int(), 0.05),
      shape=[n_basis, out_features],
    ),
  }
}

///|
fn cubic_bspline_basis(u : Double) -> Double {
  let a = u.abs()
  if a < 1.0 {
    2.0 / 3.0 - a * a + 0.5 * a * a * a
  } else if a < 2.0 {
    let t = 2.0 - a
    t * t * t / 6.0
  } else {
    0.0
  }
}

///|
pub impl @dl_mod.Module for BSplineKanLinear with fn forward(self, x) {
  let sh = x.shape()
  if sh.length() != 2 || sh[1] != self.in_features {
    return x
  }
  let n = sh[0].to_int()
  let d = self.in_features.to_int()
  let out_f = self.out_features.to_int()
  let gs = self.grid_size.to_int()
  let step = if gs > 1 {
    (self.grid_max - self.grid_min) / (gs - 1).to_double()
  } else {
    1.0
  }
  let base_out = (x * x.sigmoid()).matmul(self.base_weight).to_doubles()
  let xv = x.to_doubles()
  let sw = self.spline_weight.to_doubles()
  let out = Array::make(n * out_f, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for of_ = 0; of_ < out_f; of_ = of_ + 1 {
      let mut acc = base_out[bi * out_f + of_]
      for j = 0; j < d; j = j + 1 {
        let v = xv[bi * d + j]
        for gi = 0; gi < gs; gi = gi + 1 {
          let center = self.grid_min + gi.to_double() * step
          let bval = cubic_bspline_basis((v - center) / step)
          let w_idx = (j * gs + gi) * out_f + of_
          acc = acc + bval * sw[w_idx]
        }
      }
      out[bi * out_f + of_] = acc
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, out_f])
}

///|
pub impl @dl_mod.Module for BSplineKanLinear with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  sd.insert("\{p}base_weight", @dl_mod.Param, self.base_weight)
  sd.insert("\{p}spline_weight", @dl_mod.Param, self.spline_weight)
  sd
}

///|
pub impl @dl_mod.Module for BSplineKanLinear with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    in_features: self.in_features,
    out_features: self.out_features,
    grid_size: self.grid_size,
    grid_min: self.grid_min,
    grid_max: self.grid_max,
    base_weight: sd.get("\{p}base_weight").unwrap_or(self.base_weight),
    spline_weight: sd.get("\{p}spline_weight").unwrap_or(self.spline_weight),
  }
}

///|
pub impl @dl_mod.Module for BSplineKanLinear with fn summary_name(self) {
  "BSplineKanLinear(\{self.in_features} -> \{self.out_features}, grid=\{self.grid_size})"
}
