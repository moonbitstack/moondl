///|
/// SwiGLU gated feed-forward activation block (`silu(x @ W_g) * (x @ W_v)`).
pub struct SwiGLU {
  w_gate : Linear
  w_val : Linear
  w_out : Linear
}

///|
pub fn SwiGLU::new(
  dim : Int32,
  hidden_dim~ : Int32,
  seed~ : UInt64 = 42UL,
) -> SwiGLU raise @jax_spec.Refused {
  {
    w_gate: Linear::new(dim, hidden_dim, bias=false, seed=seed + 1UL),
    w_val: Linear::new(dim, hidden_dim, bias=false, seed=seed + 2UL),
    w_out: Linear::new(hidden_dim, dim, bias=false, seed=seed + 3UL),
  }
}

///|
pub impl @dl_mod.Module for SwiGLU with fn forward(self, x) {
  let g = silu(@dl_mod.Module::forward(self.w_gate, x))
  let v = @dl_mod.Module::forward(self.w_val, x)
  @dl_mod.Module::forward(self.w_out, g * v)
}

///|
pub impl @dl_mod.Module for SwiGLU with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  for k, s in @dl_mod.Module::split(self.w_gate, prefix="\{prefix}.wg").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.w_val, prefix="\{prefix}.wv").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.w_out, prefix="\{prefix}.wo").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for SwiGLU with fn merge(self, sd, prefix~) {
  {
    w_gate: @dl_mod.Module::merge(self.w_gate, sd, prefix="\{prefix}.wg"),
    w_val: @dl_mod.Module::merge(self.w_val, sd, prefix="\{prefix}.wv"),
    w_out: @dl_mod.Module::merge(self.w_out, sd, prefix="\{prefix}.wo"),
  }
}

///|
pub impl @dl_mod.Module for SwiGLU with fn summary_name(_self) {
  "SwiGLU"
}

///|
/// Depthwise separable 1D convolution (`groups=C_in` followed by `1x1` pointwise conv).
pub struct DepthwiseSeparableConv1d {
  dw_w : @jax_spec.Tensor
  pw_w : @jax_spec.Tensor
  stride : Int32
  padding : Int32
}

///|
pub fn DepthwiseSeparableConv1d::new(
  in_ch : Int32,
  out_ch : Int32,
  kernel~ : Int32 = 3,
  stride~ : Int32 = 1,
  padding~ : Int32 = 1,
  seed~ : UInt64 = 11UL,
) -> DepthwiseSeparableConv1d raise @jax_spec.Refused {
  let dw_w = xavier_uniform(in_ch, kernel, seed~).reshape([in_ch, 1, kernel])
  let pw_w = xavier_uniform(out_ch, in_ch, seed=seed + 7UL).reshape([
    out_ch, in_ch, 1,
  ])
  { dw_w, pw_w, stride, padding, }
}

///|
pub fn DepthwiseSeparableConv1d::forward_3d(
  self : DepthwiseSeparableConv1d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let c = self.dw_w.shape()[0]
  let h = @jax_spec.conv1d_general(
    x,
    self.dw_w,
    stride=self.stride,
    padding=self.padding,
    groups=c,
  )
  @jax_spec.conv1d_general(h, self.pw_w, stride=1, padding=0, groups=1)
}

///|
/// Structural re-parameterization `RepConv`: fuses parallel `3x3`-style + `1x1` + identity branches at deploy time.
pub struct RepConv {
  w3 : @jax_spec.Tensor
  w1 : @jax_spec.Tensor
  has_id : Bool
}

///|
pub fn RepConv::new(
  channels : Int32,
  seed~ : UInt64 = 33UL,
) -> RepConv raise @jax_spec.Refused {
  let w3 = xavier_uniform(channels, channels * 3, seed~).reshape([
    channels, channels, 3,
  ])
  let w1 = xavier_uniform(channels, channels, seed=seed + 5UL).reshape([
    channels, channels, 1,
  ])
  { w3, w1, has_id: true, }
}

///|
pub fn RepConv::forward_train(
  self : RepConv,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let y3 = @jax_spec.conv1d_general(x, self.w3, stride=1, padding=1)
  let y1 = @jax_spec.conv1d_general(x, self.w1, stride=1, padding=0)
  if self.has_id {
    y3 + y1 + x
  } else {
    y3 + y1
  }
}

///|
/// Fuse `3x1 + 1x1 + identity` branches into a single deploy kernel identical to `forward_train`.
pub fn RepConv::fuse_to_deploy(
  self : RepConv,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let c = self.w3.shape()[0]
  let k3 = self.w3.to_doubles().copy()
  let k1 = self.w1.to_doubles()
  for oc = 0; oc < c; oc = oc + 1 {
    for ic = 0; ic < c; ic = ic + 1 {
      let mid = (oc * c + ic) * 3 + 1
      k3[mid] = k3[mid] + k1[oc * c + ic]
      if self.has_id && oc == ic {
        k3[mid] = k3[mid] + 1.0
      }
    }
  }
  @jax_spec.Tensor::from_array(k3, shape=[c, c, 3])
}

///|
pub fn max_pool_1d(
  x : @jax_spec.Tensor,
  window~ : Int32 = 2,
  stride~ : Int32 = 2,
  padding~ : Int32 = 0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @jax_spec.reduce_window_1d(x, kind=Max, window~, stride~, padding~)
}

///|
pub fn avg_pool_1d(
  x : @jax_spec.Tensor,
  window~ : Int32 = 2,
  stride~ : Int32 = 2,
  padding~ : Int32 = 0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @jax_spec.reduce_window_1d(x, kind=Avg, window~, stride~, padding~)
}

///|
pub fn global_avg_pool_1d(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  x.mean(axis=x.ndim() - 1)
}

///|
/// Squeeze-and-Excitation channel recalibration block.
pub struct SeBlock {
  fc1 : Linear
  fc2 : Linear
}

///|
pub fn SeBlock::new(
  channels : Int32,
  reduction~ : Int32 = 2,
  seed~ : UInt64 = 55UL,
) -> SeBlock raise @jax_spec.Refused {
  let hid = if channels / reduction < 1 { 1 } else { channels / reduction }
  {
    fc1: Linear::new(channels, hid, seed=seed + 1UL),
    fc2: Linear::new(hid, channels, seed=seed + 2UL),
  }
}

///|
pub impl @dl_mod.Module for SeBlock with fn forward(self, x) {
  let g = relu(@dl_mod.Module::forward(self.fc1, x))
  let s = @dl_mod.Module::forward(self.fc2, g).sigmoid()
  x * s
}

///|
pub impl @dl_mod.Module for SeBlock with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  for k, s in @dl_mod.Module::split(self.fc1, prefix="\{prefix}.fc1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.fc2, prefix="\{prefix}.fc2").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for SeBlock with fn merge(self, sd, prefix~) {
  {
    fc1: @dl_mod.Module::merge(self.fc1, sd, prefix="\{prefix}.fc1"),
    fc2: @dl_mod.Module::merge(self.fc2, sd, prefix="\{prefix}.fc2"),
  }
}

///|
pub impl @dl_mod.Module for SeBlock with fn summary_name(_self) {
  "SeBlock"
}

///|
/// Open multi-modal / multi-branch feature fusion modes.
pub(all) enum FeatureFusionKind {
  Sum
  Concat
  Hadamard
  Gated
  CrossGate
  Custom(
    (@jax_spec.Tensor, @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  )
}

///|
pub fn fuse_features(
  a : @jax_spec.Tensor,
  b : @jax_spec.Tensor,
  kind~ : FeatureFusionKind = Sum,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  match kind {
    Sum => a + b
    Concat => @jax_spec.concat([a, b], axis=a.ndim() - 1)
    Hadamard => a * b
    Gated => {
      let g = b.sigmoid()
      a * g + b * (@jax_spec.Tensor::scalar(1.0) - g)
    }
    CrossGate => a * b.sigmoid() + b * a.sigmoid()
    Custom(f) => f(a, b)
  }
}

///|
/// Sinusoidal positional encoding matrix `[seq_len, dim]`.
pub fn sinusoidal_pos_encoding(
  seq_len : Int32,
  dim : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let out = Array::make(seq_len * dim, 0.0)
  for pos = 0; pos < seq_len; pos = pos + 1 {
    for i = 0; i < dim; i = i + 1 {
      let pair = i / 2 * 2
      let div = @math.pow(10000.0, pair.to_double() / dim.to_double())
      let ang = pos.to_double() / div
      out[pos * dim + i] = if i % 2 == 0 {
        @math.sin(ang)
      } else {
        @math.cos(ang)
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[seq_len, dim])
}

///|
/// Random Fourier feature encoding `[sin(x @ B), cos(x @ B)]`.
pub fn fourier_feature_encode(
  x : @jax_spec.Tensor,
  basis : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let proj = x.matmul(basis) * @jax_spec.Tensor::scalar(2.0 * @math.PI)
  @jax_spec.concat([proj.sin(), proj.cos()], axis=proj.ndim() - 1)
}

///|
/// GRU recurrent cell implementing `@dl_mod.SequenceLayer`.
pub struct GruCell {
  in_dim : Int32
  hid_dim : Int32
  w_z : Linear
  w_r : Linear
  w_h : Linear
}

///|
pub fn GruCell::new(
  in_dim : Int32,
  hid_dim : Int32,
  seed~ : UInt64 = 77UL,
) -> GruCell raise @jax_spec.Refused {
  {
    in_dim,
    hid_dim,
    w_z: Linear::new(in_dim + hid_dim, hid_dim, seed=seed + 1UL),
    w_r: Linear::new(in_dim + hid_dim, hid_dim, seed=seed + 2UL),
    w_h: Linear::new(in_dim + hid_dim, hid_dim, seed=seed + 3UL),
  }
}

///|
pub impl @dl_mod.SequenceLayer for GruCell with fn init_state(self, batch) {
  @jax_spec.Tensor::zeros([batch, self.hid_dim])
}

///|
pub impl @dl_mod.SequenceLayer for GruCell with fn step(self, x, state) {
  let cat = @jax_spec.concat([x, state], axis=x.ndim() - 1)
  let z = @dl_mod.Module::forward(self.w_z, cat).sigmoid()
  let r = @dl_mod.Module::forward(self.w_r, cat).sigmoid()
  let cand_in = @jax_spec.concat([x, r * state], axis=x.ndim() - 1)
  let h_tilde = @dl_mod.Module::forward(self.w_h, cand_in).tanh()
  let h_next = (@jax_spec.Tensor::scalar(1.0) - z) * state + z * h_tilde
  (h_next, h_next)
}

///|
pub impl @dl_mod.SequenceLayer for GruCell with fn forward_seq(self, xs, init) {
  let mut st = init
  let outs : Array[@jax_spec.Tensor] = []
  for x in xs {
    let (y, next) = @dl_mod.SequenceLayer::step(self, x, st)
    outs.push(y)
    st = next
  }
  (outs, st)
}

///|
/// Exact forward-partition log-likelihood and Viterbi decoding for Linear-Chain CRF.
pub struct LinearChainCrf {
  num_tags : Int32
  transitions : Array[Double]
}

///|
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
