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

///|
/// Distill a trained polynomial `KanLinear` directly into `@moonsym/expr` closed-form symbolic AST nodes.
pub fn distill_symbolic(
  kan : KanLinear,
  var_names~ : Array[String],
) -> (@symexpr.SymArena, Array[@symexpr.ExprId]) {
  let arena = @symexpr.SymArena::new()
  let cd = kan.coeffs.to_doubles() catch { _ => [] }
  let deg1 = kan.degree + 1
  let exprs : Array[@symexpr.ExprId] = []
  for o = 0; o < kan.out_features; o = o + 1 {
    let mut acc = arena.rat(0L, 1L)
    for i = 0; i < kan.in_features; i = i + 1 {
      let xsym = arena.sym(
        if i < var_names.length() {
          var_names[i]
        } else {
          "x\{i}"
        },
      )
      for k = 0; k <= kan.degree; k = k + 1 {
        let idx = (o * kan.in_features + i) * deg1 + k
        let w = if idx < cd.length() { cd[idx] } else { 0.0 }
        if w.abs() > 1.0e-8 {
          let w_rat = arena.rat((w * 1000000.0).round().to_int64(), 1000000L)
          let term = if k == 0 {
            w_rat
          } else {
            arena.mul(w_rat, arena.pow(xsym, k))
          }
          acc = arena.add(acc, term)
        }
      }
    }
    exprs.push(acc)
  }
  (arena, exprs)
}
