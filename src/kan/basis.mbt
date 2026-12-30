///|
/// Trainable orthogonal basis family for generalized KAN layers.
pub(all) enum BasisKind {
  Chebyshev
  FastRbf
  Fourier
  Wavelet
}

///|
/// Generalized basis KAN linear layer supporting Chebyshev/RBF/Fourier/Wavelet bases.
pub struct BasisKanLinear {
  in_features : Int32
  out_features : Int32
  degree : Int32
  basis : BasisKind
  coeffs : @jax_spec.Tensor
}

///|
/// Create a KAN layer using the given basis family and grid settings.
pub fn BasisKanLinear::new(
  in_features : Int32,
  out_features : Int32,
  degree~ : Int32 = 3,
  basis~ : BasisKind = Chebyshev,
) -> BasisKanLinear raise @jax_spec.Refused {
  let coeffs = @jax_spec.Tensor::zeros([out_features, in_features, degree + 1])
  { in_features, out_features, degree, basis, coeffs, }
}

///|
fn eval_basis(kind : BasisKind, x : Double, k : Int32) -> Double {
  match kind {
    Chebyshev =>
      if k == 0 {
        1.0
      } else if k == 1 {
        x
      } else {
        @math.cos(
          k.to_double() *
          @math.acos(if x < -1.0 { -1.0 } else if x > 1.0 { 1.0 } else { x }),
        )
      }
    FastRbf => {
      let c = -1.0 + 2.0 * k.to_double() / 3.0
      let d = x - c
      @math.exp(-d * d)
    }
    Fourier =>
      if k == 0 {
        1.0
      } else if k % 2 == 1 {
        @math.sin(((k + 1) / 2).to_double() * x)
      } else {
        @math.cos((k / 2).to_double() * x)
      }
    Wavelet => {
      let t = x - k.to_double() * 0.5
      (1.0 - t * t) * @math.exp(-0.5 * t * t)
    }
  }
}

///|
/// Evaluate the layer output for an input batch.
pub fn BasisKanLinear::eval(
  self : BasisKanLinear,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let xd = x.to_doubles()
  let cd = self.coeffs.to_doubles()
  let n = self.degree + 1
  let out = Array::make(self.out_features, 0.0)
  for o = 0; o < self.out_features; o = o + 1 {
    let mut s = 0.0
    for i = 0; i < self.in_features; i = i + 1 {
      for k = 0; k <= self.degree; k = k + 1 {
        let w = cd[(o * self.in_features + i) * n + k]
        s = s + w * eval_basis(self.basis, xd[i], k)
      }
    }
    out[o] = s
  }
  @jax_spec.Tensor::from_array(out, shape=[self.out_features])
}
