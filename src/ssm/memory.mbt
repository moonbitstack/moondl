///|
/// Matrix-memory LSTM cell (`mLSTM` from `xLSTM`) storing key-value outer-product covariance `C`
/// and normalizer vector `n` for $O(d^2)$ associative recall per step.
pub struct MLstmState {
  c : Array[Double]
  n : Array[Double]
  m : Double
}

///|
/// Create an empty `MLstmState` of dimension `dim`.
pub fn MLstmState::zero(dim : Int32) -> MLstmState {
  let d = dim.to_int()
  { c: Array::make(d * d, 0.0), n: Array::make(d, 0.0), m: 0.0, }
}

///|
/// Execute one stabilized exponential-gated `mLSTM` matrix-memory update step.
pub fn mlstm_step(
  state : MLstmState,
  q : ArrayView[Double],
  k : ArrayView[Double],
  v : ArrayView[Double],
  i_gate : Double,
  f_gate : Double,
) -> (Array[Double], MLstmState) raise @jax_spec.Refused {
  let d = q.length()
  if k.length() != d || v.length() != d || state.n.length() != d {
    raise @jax_spec.ShapeMismatch("mlstm_step: dimension mismatch")
  }
  let m_next = if f_gate + state.m > i_gate { f_gate + state.m } else { i_gate }
  let f_s = @math.exp(f_gate + state.m - m_next)
  let i_s = @math.exp(i_gate - m_next)
  let c_next = Array::make(d * d, 0.0)
  let n_next = Array::make(d, 0.0)
  for r = 0; r < d; r = r + 1 {
    n_next[r] = f_s * state.n[r] + i_s * k[r]
    for col = 0; col < d; col = col + 1 {
      c_next[r * d + col] = f_s * state.c[r * d + col] + i_s * v[r] * k[col]
    }
  }
  let mut denom = 0.0
  for col = 0; col < d; col = col + 1 {
    denom = denom + n_next[col] * q[col]
  }
  let scale = if denom.abs() > 1.0 { denom.abs() } else { 1.0 }
  let out = Array::make(d, 0.0)
  for r = 0; r < d; r = r + 1 {
    let mut acc = 0.0
    for col = 0; col < d; col = col + 1 {
      acc = acc + c_next[r * d + col] * q[col]
    }
    out[r] = acc / scale
  }
  (out, { c: c_next, n: n_next, m: m_next, })
}

///|
/// Generalized delta-rule state evolution step (`RWKV-7` style):
/// `S_t = S_{t-1} * (diag(w_t) - k_t^T (a_t * k_t)) + v_t^T k_t`.
pub fn rwkv7_step(
  state : Array[Double],
  dim : Int32,
  w : ArrayView[Double],
  a : ArrayView[Double],
  k : ArrayView[Double],
  v : ArrayView[Double],
  r : ArrayView[Double],
) -> (Array[Double], Array[Double]) raise @jax_spec.Refused {
  let d = dim.to_int()
  if state.length() != d * d ||
    w.length() != d ||
    a.length() != d ||
    k.length() != d ||
    v.length() != d ||
    r.length() != d {
    raise @jax_spec.ShapeMismatch("rwkv7_step: dimension mismatch")
  }
  let next = Array::make(d * d, 0.0)
  let out = Array::make(d, 0.0)
  for row = 0; row < d; row = row + 1 {
    let mut sk = 0.0
    for col = 0; col < d; col = col + 1 {
      sk = sk + state[row * d + col] * k[col]
    }
    let mut acc = 0.0
    for col = 0; col < d; col = col + 1 {
      let s_ij = state[row * d + col] * w[col] -
        sk * (a[col] * k[col]) +
        v[row] * k[col]
      next[row * d + col] = s_ij
      acc = acc + s_ij * r[col]
    }
    out[row] = acc
  }
  (out, next)
}
