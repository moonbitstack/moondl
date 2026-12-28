///|
/// Composable sequence of gradient transformations applied left-to-right.
pub struct Chain {
  steps : Array[&GradTransform]
}

///|
/// Compose two gradient transforms into a single sequential transform.
pub fn chain(steps : Array[&GradTransform]) -> Chain {
  { steps, }
}

///|
pub impl GradTransform for Chain with fn update(self, grads, params, state) {
  let mut cur = grads
  for step in self.steps {
    cur = step.update(cur, params, state)
  }
  cur
}

///|
/// FreezeMask zeros out gradients for parameter paths matching any prefix.
pub struct FreezeMask {
  prefixes : Array[String]
}

///|
/// Create a transform that zeroes updates for parameters matching the given path prefixes.
pub fn freeze_prefixes(prefixes : Array[String]) -> FreezeMask {
  { prefixes, }
}

///|
pub impl GradTransform for FreezeMask with fn update(
  self,
  grads,
  _params,
  _state,
) {
  let out : Map[String, @jax_spec.Tensor] = Map([])
  for k, g in grads {
    let mut frozen = false
    for p in self.prefixes {
      if k.has_prefix(p) {
        frozen = true
      }
    }
    if frozen {
      out[k] = @jax_spec.Tensor::zeros(g.shape())
    } else {
      out[k] = g
    }
  }
  out
}

///|
/// Sign-momentum optimizer (Lion).
pub struct Lion {
  lr : Double
  beta1 : Double
  beta2 : Double
  weight_decay : Double
}

///|
/// Create a Lion optimizer transform with the given learning rate and weight decay.
pub fn lion(
  lr~ : Double = 0.001,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.99,
  weight_decay~ : Double = 0.0,
) -> Lion {
  { lr, beta1, beta2, weight_decay, }
}

///|
pub impl GradTransform for Lion with fn update(self, grads, params, state) {
  state.step = state.step + 1
  let updates : Map[String, @jax_spec.Tensor] = Map([])
  for k, g in grads {
    let gv = g.to_doubles()
    let m0 = state.m
      .get(k)
      .unwrap_or(@jax_spec.Tensor::zeros(g.shape()))
      .to_doubles()
    let pv : Array[Double]? = match params.get(k) {
      Some(p) => Some(p.to_doubles())
      None => None
    }
    let u = Array::make(gv.length(), 0.0)
    let m1 = Array::make(gv.length(), 0.0)
    for i = 0; i < gv.length(); i = i + 1 {
      let c = self.beta1 * m0[i] + (1.0 - self.beta1) * gv[i]
      let sgn = if c > 0.0 { 1.0 } else if c < 0.0 { -1.0 } else { 0.0 }
      let wd = match pv {
        Some(arr) => self.weight_decay * arr[i]
        None => 0.0
      }
      u[i] = -self.lr * (sgn + wd)
      m1[i] = self.beta2 * m0[i] + (1.0 - self.beta2) * gv[i]
    }
    state.m[k] = @jax_spec.Tensor::from_array(m1, shape=g.shape())
    updates[k] = @jax_spec.Tensor::from_array(u, shape=g.shape())
  }
  updates
}

///|
fn newton_schulz_5(
  mat : Array[Double],
  rows : Int32,
  cols : Int32,
  steps : Int32,
) -> Array[Double] {
  let r = rows.to_int()
  let c = cols.to_int()
  let mut norm_sq = 0.0
  for v in mat {
    norm_sq = norm_sq + v * v
  }
  let norm = norm_sq.sqrt() + 1.0e-7
  let x = Array::makei(r * c, i => mat[i] / norm)
  let a_c = 3.4445
  let b_c = -4.7750
  let c_c = 2.0315
  let mut cur = x
  for _s = 0; _s < steps.to_int(); _s = _s + 1 {
    // a = cur @ cur^T (r x r)
    let a = Array::make(r * r, 0.0)
    for i = 0; i < r; i = i + 1 {
      for j = 0; j < r; j = j + 1 {
        let mut s = 0.0
        for k = 0; k < c; k = k + 1 {
          s = s + cur[i * c + k] * cur[j * c + k]
        }
        a[i * r + j] = s
      }
    }
    // b = b_c * a + c_c * (a @ a)
    let b = Array::make(r * r, 0.0)
    for i = 0; i < r; i = i + 1 {
      for j = 0; j < r; j = j + 1 {
        let mut aa = 0.0
        for k = 0; k < r; k = k + 1 {
          aa = aa + a[i * r + k] * a[k * r + j]
        }
        b[i * r + j] = b_c * a[i * r + j] + c_c * aa
      }
    }
    // next = a_c * cur + b @ cur
    let next = Array::make(r * c, 0.0)
    for i = 0; i < r; i = i + 1 {
      for j = 0; j < c; j = j + 1 {
        let mut bc = 0.0
        for k = 0; k < r; k = k + 1 {
          bc = bc + b[i * r + k] * cur[k * c + j]
        }
        next[i * c + j] = a_c * cur[i * c + j] + bc
      }
    }
    cur = next
  }
  cur
}

///|
/// Muon optimizer applying Newton-Schulz orthogonalization to 2D momentum updates.
pub struct Muon {
  lr : Double
  momentum : Double
  ns_steps : Int32
}

///|
/// Create a Muon optimizer transform for matrix-shaped parameters.
pub fn muon(
  lr~ : Double = 0.02,
  momentum~ : Double = 0.95,
  ns_steps~ : Int32 = 5,
) -> Muon {
  { lr, momentum, ns_steps, }
}

///|
pub impl GradTransform for Muon with fn update(self, grads, _params, state) {
  state.step = state.step + 1
  let updates : Map[String, @jax_spec.Tensor] = Map([])
  let mu = @jax_spec.Tensor::scalar(self.momentum)
  for k, g in grads {
    let prev = state.m.get(k).unwrap_or(@jax_spec.Tensor::zeros(g.shape()))
    let mom = prev * mu + g
    state.m[k] = mom
    let sh = g.shape()
    if sh.length() == 2 && sh[0] > 1 && sh[1] > 1 {
      let ortho = newton_schulz_5(mom.to_doubles(), sh[0], sh[1], self.ns_steps)
      let scale = -self.lr *
        (sh[0].to_double() / sh[1].to_double()).max(1.0).sqrt()
      updates[k] = @jax_spec.Tensor::from_array(ortho, shape=sh) *
        @jax_spec.Tensor::scalar(scale)
    } else {
      updates[k] = mom * @jax_spec.Tensor::scalar(-self.lr)
    }
  }
  updates
}
