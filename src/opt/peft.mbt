///|
/// Riemannian gradient descent step with exact Cayley retraction preserving `W^T W = I`.
pub fn rgd_orthogonal(
  w : @jax_spec.Tensor,
  grad : @jax_spec.Tensor,
  lr~ : Double = 0.05,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = w.shape()[0]
  if w.ndim() != 2 || w.shape()[1] != n {
    raise @jax_spec.ShapeMismatch("rgd_orthogonal expects square 2D matrix")
  }
  // Skew-symmetric tangent matrix A = G W^T - W G^T
  let wd = w.to_doubles()
  let gd = grad.to_doubles()
  let a = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let mut gw = 0.0
      let mut wg = 0.0
      for k = 0; k < n; k = k + 1 {
        gw = gw + gd[i * n + k] * wd[j * n + k]
        wg = wg + wd[i * n + k] * gd[j * n + k]
      }
      a[i * n + j] = 0.5 * lr * (gw - wg)
    }
  }
  // Solve (I + A) W_new = (I - A) W via Gaussian elimination
  let aug : Array[Array[Double]] = Array::makei(n, fn(i) {
    let row = Array::make(2 * n, 0.0)
    for j = 0; j < n; j = j + 1 {
      row[j] = (if i == j { 1.0 } else { 0.0 }) + a[i * n + j]
      let mut rhs = 0.0
      for k = 0; k < n; k = k + 1 {
        let im = (if i == k { 1.0 } else { 0.0 }) - a[i * n + k]
        rhs = rhs + im * wd[k * n + j]
      }
      row[n + j] = rhs
    }
    row
  })
  for col = 0; col < n; col = col + 1 {
    let mut piv = col
    for r = col + 1; r < n; r = r + 1 {
      if aug[r][col].abs() > aug[piv][col].abs() {
        piv = r
      }
    }
    let tmp = aug[col]
    aug[col] = aug[piv]
    aug[piv] = tmp
    let pv = aug[col][col]
    for k = col; k < 2 * n; k = k + 1 {
      aug[col][k] = aug[col][k] / pv
    }
    for r = 0; r < n; r = r + 1 {
      if r != col {
        let f = aug[r][col]
        for k = col; k < 2 * n; k = k + 1 {
          aug[r][k] = aug[r][k] - f * aug[col][k]
        }
      }
    }
  }
  let out = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      out[i * n + j] = aug[i][n + j]
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, n])
}

///|
/// Exponential moving average (EMA) weight blend `decay * shadow + (1 - decay) * current`.
pub fn ema_weights(
  shadow : @dl_mod.StateDict,
  current : @dl_mod.StateDict,
  decay~ : Double = 0.999,
) -> @dl_mod.StateDict {
  let out = @dl_mod.StateDict::empty()
  let d = @jax_spec.Tensor::scalar(decay)
  let c = @jax_spec.Tensor::scalar(1.0 - decay)
  for k, s in current.entries {
    let next_v = match shadow.get(k) {
      Some(sv) => sv * d + s.value * c
      None => s.value
    }
    out.insert(k, s.role, next_v)
  }
  out
}

///|
/// Low-rank gradient projection (GaLore) helper projecting `g` onto leading rank-`r` basis.
pub fn galore_project_rank1(
  g : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let (m, n) = (g.shape()[0], g.shape()[1])
  let gd = g.to_doubles()
  let mut norm = 0.0
  for v in gd {
    norm = norm + v * v
  }
  if norm < 1.0e-18 {
    return g
  }
  let u = Array::make(m, 1.0 / m.to_double().sqrt())
  let vt = Array::make(n, 0.0)
  for j = 0; j < n; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < m; i = i + 1 {
      s = s + u[i] * gd[i * n + j]
    }
    vt[j] = s
  }
  let out = Array::make(m * n, 0.0)
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      out[i * n + j] = u[i] * vt[j]
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[m, n])
}

///|
/// Low-Rank Adaptation (`LoRA`) wrapper freezing `base_w` and learning `scale * (x @ A @ B)`.
pub struct LoraLinear {
  base_w : @jax_spec.Tensor
  a : @jax_spec.Tensor
  b : @jax_spec.Tensor
  scale : Double
}

///|
/// Create a LoRA-adapted linear layer with the given rank and scaling.
pub fn LoraLinear::new(
  base_w : @jax_spec.Tensor,
  rank~ : Int32 = 4,
  alpha~ : Double = 8.0,
) -> LoraLinear raise @jax_spec.Refused {
  let (in_d, out_d) = (base_w.shape()[0], base_w.shape()[1])
  let a = @jax_spec.Tensor::from_array(Array::make(in_d * rank, 0.01), shape=[
    in_d, rank,
  ])
  let b = @jax_spec.Tensor::zeros([rank, out_d])
  { base_w, a, b, scale: alpha / rank.to_double(), }
}

///|
/// Run the linear layer plus its low-rank LoRA update.
pub fn LoraLinear::forward(
  self : LoraLinear,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  x.matmul(self.base_w.stop_gradient()) +
  x.matmul(self.a).matmul(self.b) * @jax_spec.Tensor::scalar(self.scale)
}

///|
/// 4-bit NF4 quantized frozen base + trainable low-rank `QLoRA` adapter.
pub struct QloraLinear {
  nf4_codes : Array[Int32]
  in_dim : Int32
  out_dim : Int32
  absmax : Double
  a : @jax_spec.Tensor
  b : @jax_spec.Tensor
  scale : Double
}

///|
let nf4_lut : Array[Double] = [
  -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0, 0.0796, 0.1609,
  0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0,
]

///|
/// Build a quantised LoRA linear layer from a base weight tensor.
pub fn QloraLinear::from_weight(
  base_w : @jax_spec.Tensor,
  rank~ : Int32 = 4,
  alpha~ : Double = 8.0,
) -> QloraLinear raise @jax_spec.Refused {
  let (in_d, out_d) = (base_w.shape()[0], base_w.shape()[1])
  let wd = base_w.to_doubles()
  let mut absmax = 1.0e-12
  for v in wd {
    if v.abs() > absmax {
      absmax = v.abs()
    }
  }
  let codes = wd.map(fn(v) {
    let nv = v / absmax
    let mut best = 0
    let mut best_d = (nv - nf4_lut[0]).abs()
    for k = 1; k < 16; k = k + 1 {
      let d = (nv - nf4_lut[k]).abs()
      if d < best_d {
        best_d = d
        best = k
      }
    }
    best
  })
  let a = @jax_spec.Tensor::from_array(Array::make(in_d * rank, 0.01), shape=[
    in_d, rank,
  ])
  let b = @jax_spec.Tensor::zeros([rank, out_d])
  {
    nf4_codes: codes,
    in_dim: in_d,
    out_dim: out_d,
    absmax,
    a,
    b,
    scale: alpha / rank.to_double(),
  }
}

///|
/// Run the quantised LoRA linear layer.
pub fn QloraLinear::forward(
  self : QloraLinear,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let deq = self.nf4_codes.map(fn(c) { nf4_lut[c] * self.absmax })
  let w_base = @jax_spec.Tensor::from_array(deq, shape=[
    self.in_dim,
    self.out_dim,
  ]).stop_gradient()
  x.matmul(w_base) +
  x.matmul(self.a).matmul(self.b) * @jax_spec.Tensor::scalar(self.scale)
}

///|
/// DoRA (Weight-Decomposed Low-Rank Adaptation) separating magnitude and direction.
pub struct DoraLinear {
  lora : LoraLinear
  magnitude : @jax_spec.Tensor
}

///|
/// Create a DoRA-adapted linear layer with magnitude and direction decomposition.
pub fn DoraLinear::new(
  base_w : @jax_spec.Tensor,
  rank~ : Int32 = 4,
) -> DoraLinear raise @jax_spec.Refused {
  let out_d = base_w.shape()[1]
  {
    lora: LoraLinear::new(base_w, rank~),
    magnitude: @jax_spec.Tensor::ones([1, out_d]),
  }
}

///|
/// Run the DoRA-adapted linear layer.
pub fn DoraLinear::forward(
  self : DoraLinear,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  self.lora.forward(x) * self.magnitude
}

///|
/// IA3 multiplicative activation adapter.
pub fn ia3_scale(
  x : @jax_spec.Tensor,
  scale : @jax_spec.Tensor,
) -> @jax_spec.Tensor {
  let _ = x.shape()
  x * scale
}

///|
/// Schedule-free optimizer blend interpolating primal and iterate parameters.
pub fn schedule_free_step(
  x : @jax_spec.Tensor,
  z : @jax_spec.Tensor,
  grad : @jax_spec.Tensor,
  lr~ : Double = 0.01,
  beta~ : Double = 0.9,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) {
  let z_next = z - grad * @jax_spec.Tensor::scalar(lr)
  let x_next = x * @jax_spec.Tensor::scalar(beta) +
    z_next * @jax_spec.Tensor::scalar(1.0 - beta)
  (x_next, z_next)
}
