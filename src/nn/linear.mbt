///|
/// Return a Xavier-uniform weight tensor of shape `[rows, cols]`.
pub fn xavier_uniform(
  rows : Int32,
  cols : Int32,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let limit = (6.0 / (rows + cols).to_double()).sqrt()
  let vals : Array[Double] = []
  let n = rows.to_int() * cols.to_int()
  for _i = 0; _i < n; _i = _i + 1 {
    let u = @moonrand.random(rng) * 2.0 - 1.0
    vals.push(u * limit)
  }
  @jax_spec.Tensor::from_array(vals, shape=[rows, cols])
}

///|
/// Return a Kaiming-normal weight tensor of shape `[rows, cols]`.
pub fn kaiming_normal(
  rows : Int32,
  cols : Int32,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let std = (2.0 / rows.to_double()).sqrt()
  let vals : Array[Double] = []
  let n = rows.to_int() * cols.to_int()
  for _i = 0; _i < n; _i = _i + 1 {
    vals.push(@moonrand.gauss(rng, mu=0.0, sigma=std))
  }
  @jax_spec.Tensor::from_array(vals, shape=[rows, cols])
}

///|
/// Element-wise rectified linear unit.
pub fn relu(x : @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused {
  x.relu()
}

///|
/// Element-wise Gaussian error linear unit.
pub fn gelu(x : @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let c = @jax_spec.Tensor::scalar(0.044715)
  let k = @jax_spec.Tensor::scalar((2.0 / @math.PI).sqrt())
  let half = @jax_spec.Tensor::scalar(0.5)
  let one = @jax_spec.Tensor::scalar(1.0)
  let x3 = x * x * x
  let inner = k * (x + c * x3)
  half * x * (one + inner.tanh())
}

///|
/// Element-wise sigmoid linear unit (`x * sigmoid(x)`).
pub fn silu(x : @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused {
  x * x.sigmoid()
}

///|
/// Numerically stable log-softmax over the last dimension.
pub fn log_softmax(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() == 2 {
    let c = sh[1]
    let out = x.exp()
    let row_sum = out.matmul(@jax_spec.Tensor::ones([c, 1])).broadcast_to(sh)
    (out / row_sum).log()
  } else {
    let out = x.exp()
    let s = out.sum().broadcast_to(sh)
    (out / s).log()
  }
}

///|
/// Softmax over the last dimension.
pub fn softmax(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  log_softmax(x).exp()
}

///|
/// Affine layer `x * weight + bias` with optional bias.
pub struct Linear {
  in_features : Int32
  out_features : Int32
  weight : @jax_spec.Tensor
  bias : @jax_spec.Tensor?
}

///|
/// Create a linear layer with Xavier-initialised weights and optional zero bias.
pub fn Linear::new(
  in_features : Int32,
  out_features : Int32,
  bias~ : Bool = true,
  seed~ : UInt64 = 42UL,
) -> Linear raise @jax_spec.Refused {
  let weight = xavier_uniform(in_features, out_features, seed~)
  let b : @jax_spec.Tensor? = if bias {
    Some(@jax_spec.Tensor::zeros([1, out_features]))
  } else {
    None
  }
  { in_features, out_features, weight, bias: b, }
}

///|
/// Build a linear layer from explicit weight and optional bias tensors.
pub fn Linear::from_weights(
  weight : @jax_spec.Tensor,
  bias? : @jax_spec.Tensor,
) -> Linear {
  let sh = weight.shape()
  { in_features: sh[0], out_features: sh[1], weight, bias, }
}

///|
pub impl @dl_mod.Module for Linear with fn forward(self, x) {
  let y = x.matmul(self.weight)
  match self.bias {
    Some(b) => y + b.reshape([1, self.out_features]).broadcast_to(y.shape())
    None => y
  }
}

///|
pub impl @dl_mod.Module for Linear with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let wp = if prefix.length() == 0 { "weight" } else { "\{prefix}.weight" }
  sd.insert(wp, @dl_mod.Param, self.weight)
  match self.bias {
    Some(b) => {
      let bp = if prefix.length() == 0 { "bias" } else { "\{prefix}.bias" }
      sd.insert(bp, @dl_mod.Param, b)
    }
    None => ()
  }
  sd
}

///|
pub impl @dl_mod.Module for Linear with fn merge(self, sd, prefix~) {
  let wp = if prefix.length() == 0 { "weight" } else { "\{prefix}.weight" }
  let w = sd.get(wp).unwrap_or(self.weight)
  let b = match self.bias {
    Some(old_b) => {
      let bp = if prefix.length() == 0 { "bias" } else { "\{prefix}.bias" }
      Some(sd.get(bp).unwrap_or(old_b))
    }
    None => None
  }
  {
    in_features: self.in_features,
    out_features: self.out_features,
    weight: w,
    bias: b,
  }
}

///|
pub impl @dl_mod.Module for Linear with fn summary_name(self) {
  "Linear(\{self.in_features} -> \{self.out_features})"
}

///|
/// Layer normalisation with learnable scale and shift.
pub struct LayerNorm {
  dim : Int32
  eps : Double
  gamma : @jax_spec.Tensor
  beta : @jax_spec.Tensor
}

///|
/// Create a layer norm over `dim` features.
pub fn LayerNorm::new(
  dim : Int32,
  eps~ : Double = 1.0e-5,
) -> LayerNorm raise @jax_spec.Refused {
  {
    dim,
    eps,
    gamma: @jax_spec.Tensor::ones([1, dim]),
    beta: @jax_spec.Tensor::zeros([1, dim]),
  }
}

///|
pub impl @dl_mod.Module for LayerNorm with fn forward(self, x) {
  let sh = x.shape()
  if x.aval().shape.length() == 2 && sh[0] > 0 {
    let d = sh[1]
    let ones_col = @jax_spec.Tensor::ones([d, 1])
    let inv_d = @jax_spec.Tensor::scalar(1.0 / d.to_double())
    let m = (x.matmul(ones_col) * inv_d).broadcast_to(sh)
    let diff = x - m
    let var_t = ((diff * diff).matmul(ones_col) * inv_d).broadcast_to(sh)
    let denom = (var_t + @jax_spec.Tensor::scalar(self.eps)).sqrt()
    let norm = diff / denom
    norm * self.gamma.broadcast_to(sh) + self.beta.broadcast_to(sh)
  } else {
    x
  }
}

///|
pub impl @dl_mod.Module for LayerNorm with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let gp = if prefix.length() == 0 { "gamma" } else { "\{prefix}.gamma" }
  let bp = if prefix.length() == 0 { "beta" } else { "\{prefix}.beta" }
  sd.insert(gp, @dl_mod.Param, self.gamma)
  sd.insert(bp, @dl_mod.Param, self.beta)
  sd
}

///|
pub impl @dl_mod.Module for LayerNorm with fn merge(self, sd, prefix~) {
  let gp = if prefix.length() == 0 { "gamma" } else { "\{prefix}.gamma" }
  let bp = if prefix.length() == 0 { "beta" } else { "\{prefix}.beta" }
  {
    dim: self.dim,
    eps: self.eps,
    gamma: sd.get(gp).unwrap_or(self.gamma),
    beta: sd.get(bp).unwrap_or(self.beta),
  }
}

///|
pub impl @dl_mod.Module for LayerNorm with fn summary_name(self) {
  "LayerNorm(\{self.dim})"
}

///|
/// Root-mean-square normalisation with a learnable scale.
pub struct RmsNorm {
  dim : Int32
  eps : Double
  gamma : @jax_spec.Tensor
}

///|
/// Create an RMS norm over `dim` features.
pub fn RmsNorm::new(
  dim : Int32,
  eps~ : Double = 1.0e-6,
) -> RmsNorm raise @jax_spec.Refused {
  { dim, eps, gamma: @jax_spec.Tensor::ones([1, dim]), }
}

///|
pub impl @dl_mod.Module for RmsNorm with fn forward(self, x) {
  let sh = x.shape()
  if sh.length() == 2 && sh[0] > 0 {
    let n = sh[0]
    let ms = (x * x).mean(axis=1).reshape([n, 1]).broadcast_to(sh)
    let inv = @jax_spec.Tensor::scalar(1.0) /
      (ms + @jax_spec.Tensor::scalar(self.eps)).sqrt()
    x * inv * self.gamma.broadcast_to(sh)
  } else {
    x
  }
}

///|
pub impl @dl_mod.Module for RmsNorm with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let gp = if prefix.length() == 0 { "gamma" } else { "\{prefix}.gamma" }
  sd.insert(gp, @dl_mod.Param, self.gamma)
  sd
}

///|
pub impl @dl_mod.Module for RmsNorm with fn merge(self, sd, prefix~) {
  let gp = if prefix.length() == 0 { "gamma" } else { "\{prefix}.gamma" }
  { dim: self.dim, eps: self.eps, gamma: sd.get(gp).unwrap_or(self.gamma), }
}

///|
pub impl @dl_mod.Module for RmsNorm with fn summary_name(self) {
  "RmsNorm(\{self.dim})"
}

///|
/// 2D convolution layer with square kernels, stride and padding.
pub struct Conv2d {
  in_ch : Int32
  out_ch : Int32
  kh : Int32
  kw : Int32
  stride : Int32
  pad : Int32
  weight : @jax_spec.Tensor
}

///|
/// Build a 2D convolution from a `[out_ch, in_ch, kh, kw]` kernel tensor.
pub fn Conv2d::from_weight(
  weight : @jax_spec.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
) -> Conv2d {
  let sh = weight.shape()
  { out_ch: sh[0], in_ch: sh[1], kh: sh[2], kw: sh[3], stride, pad, weight, }
}

///|
/// Convolve a `[batch, in_ch, height, width]` tensor.
pub fn Conv2d::forward_4d(
  self : Conv2d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  let n = sh[0].to_int()
  let c_in = sh[1].to_int()
  let h = sh[2].to_int()
  let w = sh[3].to_int()
  let kh = self.kh.to_int()
  let kw = self.kw.to_int()
  let st = self.stride.to_int()
  let pd = self.pad.to_int()
  let oh = (h + 2 * pd - kh) / st + 1
  let ow = (w + 2 * pd - kw) / st + 1
  let c_out = self.out_ch.to_int()
  let xv = x.to_doubles()
  let kv = self.weight.to_doubles()
  let out = Array::make(n * c_out * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      for oy = 0; oy < oh; oy = oy + 1 {
        for ox = 0; ox < ow; ox = ox + 1 {
          let mut acc = 0.0
          for ic = 0; ic < c_in; ic = ic + 1 {
            for ky = 0; ky < kh; ky = ky + 1 {
              let iy = oy * st - pd + ky
              if iy >= 0 && iy < h {
                for kx = 0; kx < kw; kx = kx + 1 {
                  let ix = ox * st - pd + kx
                  if ix >= 0 && ix < w {
                    let x_idx = ((bi * c_in + ic) * h + iy) * w + ix
                    let k_idx = ((oc * c_in + ic) * kh + ky) * kw + kx
                    acc = acc + xv[x_idx] * kv[k_idx]
                  }
                }
              }
            }
          }
          out[((bi * c_out + oc) * oh + oy) * ow + ox] = acc
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c_out, oh, ow])
}

///|
/// Inverted-scale dropout layer; identity when `training` is false.
pub struct Dropout {
  rate : Double
  training : Bool
}

///|
/// Create dropout with rate and training flag.
pub fn Dropout::new(rate~ : Double = 0.1, training~ : Bool = false) -> Dropout {
  { rate, training, }
}

///|
pub impl @dl_mod.Module for Dropout with fn forward(self, x) {
  if !self.training || self.rate <= 0.0 {
    x
  } else {
    x * @jax_spec.Tensor::scalar(1.0 - self.rate)
  }
}

///|
pub impl @dl_mod.Module for Dropout with fn split(_self, prefix~) {
  let _ = prefix
  @dl_mod.StateDict::empty()
}

///|
pub impl @dl_mod.Module for Dropout with fn merge(self, _sd, prefix~) {
  let _ = prefix
  self
}

///|
pub impl @dl_mod.Module for Dropout with fn summary_name(self) {
  "Dropout(\{self.rate})"
}

///|
/// Embedding lookup table mapping integer token ids to dense vectors.
pub struct Embedding {
  num_embeddings : Int32
  dim : Int32
  weight : @jax_spec.Tensor
}

///|
/// Create an embedding table with `num_embeddings` rows of width `dim`.
pub fn Embedding::new(
  num_embeddings : Int32,
  dim : Int32,
  seed~ : UInt64 = 42UL,
) -> Embedding raise @jax_spec.Refused {
  { num_embeddings, dim, weight: xavier_uniform(num_embeddings, dim, seed~), }
}

///|
/// Look up a batch of token ids returning `[len(ids), dim]`.
pub fn Embedding::lookup(
  self : Embedding,
  ids : Array[Int32],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let wv = self.weight.to_doubles()
  let d = self.dim.to_int()
  let out : Array[Double] = []
  for id in ids {
    let base = id.to_int() * d
    for j = 0; j < d; j = j + 1 {
      out.push(wv[base + j])
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[ids.length(), self.dim])
}

///|
/// Multi-head self-attention with query, key, value and output projections.
pub struct MultiHeadAttn {
  dim : Int32
  num_heads : Int32
  wq : Linear
  wk : Linear
  wv : Linear
  wo : Linear
}

///|
/// Create multi-head self-attention over `dim` features.
pub fn MultiHeadAttn::new(
  dim : Int32,
  num_heads~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> MultiHeadAttn raise @jax_spec.Refused {
  {
    dim,
    num_heads,
    wq: Linear::new(dim, dim, bias=false, seed~),
    wk: Linear::new(dim, dim, bias=false, seed=seed + 1UL),
    wv: Linear::new(dim, dim, bias=false, seed=seed + 2UL),
    wo: Linear::new(dim, dim, bias=false, seed=seed + 3UL),
  }
}

///|
pub impl @dl_mod.Module for MultiHeadAttn with fn forward(self, x) {
  let q = @dl_mod.Module::forward(self.wq, x)
  let k = @dl_mod.Module::forward(self.wk, x)
  let v = @dl_mod.Module::forward(self.wv, x)
  let scale = @jax_spec.Tensor::scalar(1.0 / self.dim.to_double().sqrt())
  let attn = softmax(q.matmul(k.transpose()) * scale)
  @dl_mod.Module::forward(self.wo, attn.matmul(v))
}

///|
pub impl @dl_mod.Module for MultiHeadAttn with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  for k, s in @dl_mod.Module::split(self.wq, prefix="\{p}wq").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.wk, prefix="\{p}wk").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.wv, prefix="\{p}wv").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.wo, prefix="\{p}wo").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for MultiHeadAttn with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    dim: self.dim,
    num_heads: self.num_heads,
    wq: @dl_mod.Module::merge(self.wq, sd, prefix="\{p}wq"),
    wk: @dl_mod.Module::merge(self.wk, sd, prefix="\{p}wk"),
    wv: @dl_mod.Module::merge(self.wv, sd, prefix="\{p}wv"),
    wo: @dl_mod.Module::merge(self.wo, sd, prefix="\{p}wo"),
  }
}

///|
pub impl @dl_mod.Module for MultiHeadAttn with fn summary_name(self) {
  "MultiHeadAttn(\{self.dim}, heads=\{self.num_heads})"
}

///|
/// Pre-norm Transformer block: attention, residual, feed-forward and residual.
pub struct TransformerBlock {
  ln1 : LayerNorm
  attn : MultiHeadAttn
  ln2 : LayerNorm
  ff1 : Linear
  ff2 : Linear
}

///|
/// Create a Transformer block over `dim` features.
pub fn TransformerBlock::new(
  dim : Int32,
  num_heads~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> TransformerBlock raise @jax_spec.Refused {
  {
    ln1: LayerNorm::new(dim),
    attn: MultiHeadAttn::new(dim, num_heads~, seed~),
    ln2: LayerNorm::new(dim),
    ff1: Linear::new(dim, dim * 4, seed=seed + 10UL),
    ff2: Linear::new(dim * 4, dim, seed=seed + 11UL),
  }
}

///|
pub impl @dl_mod.Module for TransformerBlock with fn forward(self, x) {
  let h = x +
    @dl_mod.Module::forward(self.attn, @dl_mod.Module::forward(self.ln1, x))
  let f = @dl_mod.Module::forward(
    self.ff2,
    gelu(
      @dl_mod.Module::forward(self.ff1, @dl_mod.Module::forward(self.ln2, h)),
    ),
  )
  h + f
}

///|
pub impl @dl_mod.Module for TransformerBlock with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  for k, s in @dl_mod.Module::split(self.ln1, prefix="\{p}ln1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.attn, prefix="\{p}attn").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ln2, prefix="\{p}ln2").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ff1, prefix="\{p}ff1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ff2, prefix="\{p}ff2").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for TransformerBlock with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    ln1: @dl_mod.Module::merge(self.ln1, sd, prefix="\{p}ln1"),
    attn: @dl_mod.Module::merge(self.attn, sd, prefix="\{p}attn"),
    ln2: @dl_mod.Module::merge(self.ln2, sd, prefix="\{p}ln2"),
    ff1: @dl_mod.Module::merge(self.ff1, sd, prefix="\{p}ff1"),
    ff2: @dl_mod.Module::merge(self.ff2, sd, prefix="\{p}ff2"),
  }
}

///|
pub impl @dl_mod.Module for TransformerBlock with fn summary_name(_self) {
  "TransformerBlock"
}

///|
/// Sparse mixture-of-experts block with a gate and parallel expert projections.
pub struct SparseMoE {
  gate : Linear
  experts : Array[Linear]
}

///|
/// Create a sparse MoE block with `num_experts` experts.
pub fn SparseMoE::new(
  dim : Int32,
  num_experts~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> SparseMoE raise @jax_spec.Refused {
  let experts : Array[Linear] = []
  for i = 0; i < num_experts.to_int(); i = i + 1 {
    experts.push(Linear::new(dim, dim, seed=seed + i.to_uint64() + 1UL))
  }
  { gate: Linear::new(dim, num_experts, bias=false, seed~), experts, }
}

///|
pub impl @dl_mod.Module for SparseMoE with fn forward(self, x) {
  let weights = softmax(@dl_mod.Module::forward(self.gate, x))
  let wv = weights.to_doubles()
  let n_exp = self.experts.length()
  let mut acc = @jax_spec.Tensor::zeros(x.shape())
  for e = 0; e < n_exp; e = e + 1 {
    let gw = @jax_spec.Tensor::scalar(wv[e])
    acc = acc + @dl_mod.Module::forward(self.experts[e], x) * gw
  }
  acc
}

///|
pub impl @dl_mod.Module for SparseMoE with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  for k, s in @dl_mod.Module::split(self.gate, prefix="\{p}gate").entries {
    sd.entries[k] = s
  }
  for i = 0; i < self.experts.length(); i = i + 1 {
    for
      k, s in @dl_mod.Module::split(self.experts[i], prefix="\{p}exp.\{i}").entries {
      sd.entries[k] = s
    }
  }
  sd
}

///|
pub impl @dl_mod.Module for SparseMoE with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  let next : Array[Linear] = []
  for i = 0; i < self.experts.length(); i = i + 1 {
    next.push(@dl_mod.Module::merge(self.experts[i], sd, prefix="\{p}exp.\{i}"))
  }
  {
    gate: @dl_mod.Module::merge(self.gate, sd, prefix="\{p}gate"),
    experts: next,
  }
}

///|
pub impl @dl_mod.Module for SparseMoE with fn summary_name(self) {
  "SparseMoE(experts=\{self.experts.length()})"
}
