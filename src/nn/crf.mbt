///|
/// Exact forward-partition log-likelihood and Viterbi decoding for Linear-Chain CRF.
pub struct LinearChainCrf {
  num_tags : Int32
  transitions : Array[Double]
}

///|
/// Create a linear-chain conditional random field over `num_tags` labels.
pub fn LinearChainCrf::new(
  num_tags : Int32,
  transitions : Array[Double],
) -> LinearChainCrf raise @jax_spec.Refused {
  if num_tags <= 0 || transitions.length() != num_tags * num_tags {
    raise @jax_spec.ShapeMismatch("LinearChainCrf transitions must be [T, T]")
  }
  { num_tags, transitions: transitions.copy(), }
}

///|
fn lse_slice(xs : Array[Double]) -> Double {
  let mut m = -1.0e308
  for v in xs {
    if v > m {
      m = v
    }
  }
  let mut s = 0.0
  for v in xs {
    s = s + @math.exp(v - m)
  }
  m + @math.ln(s)
}

///|
/// Compute exact log partition function `log Z(emissions)` via forward dynamic programming.
pub fn LinearChainCrf::log_partition(
  self : LinearChainCrf,
  emissions : Array[Array[Double]],
) -> Double {
  let t_len = emissions.length()
  let k = self.num_tags
  let mut alpha = emissions[0].copy()
  for t = 1; t < t_len; t = t + 1 {
    let next = Array::make(k, 0.0)
    for j = 0; j < k; j = j + 1 {
      let cands = Array::makei(k, fn(i) {
        alpha[i] + self.transitions[i * k + j]
      })
      next[j] = emissions[t][j] + lse_slice(cands)
    }
    alpha = next
  }
  lse_slice(alpha)
}

///|
/// Decode highest-scoring tag sequence and score via Viterbi dynamic programming.
pub fn LinearChainCrf::viterbi_decode(
  self : LinearChainCrf,
  emissions : Array[Array[Double]],
) -> (Array[Int32], Double) {
  let t_len = emissions.length()
  let k = self.num_tags
  let mut dp = emissions[0].copy()
  let back : Array[Array[Int32]] = []
  for t = 1; t < t_len; t = t + 1 {
    let next = Array::make(k, -1.0e308)
    let bp = Array::make(k, 0)
    for j = 0; j < k; j = j + 1 {
      for i = 0; i < k; i = i + 1 {
        let sc = dp[i] + self.transitions[i * k + j]
        if sc > next[j] {
          next[j] = sc
          bp[j] = i
        }
      }
      next[j] = next[j] + emissions[t][j]
    }
    dp = next
    back.push(bp)
  }
  let mut best_tag = 0
  let mut best_score = dp[0]
  for j = 1; j < k; j = j + 1 {
    if dp[j] > best_score {
      best_score = dp[j]
      best_tag = j
    }
  }
  let path = Array::make(t_len, 0)
  path[t_len - 1] = best_tag
  let mut t = t_len - 2
  while t >= 0 {
    path[t] = back[t][path[t + 1]]
    t = t - 1
  }
  (path, best_score)
}
