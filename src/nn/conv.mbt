///|
/// Element-wise leaky ReLU with the given negative slope.
pub fn leaky_relu(
  x : @jax_spec.Tensor,
  negative_slope~ : Double = 0.01,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let pos = x.relu()
  let neg = (-x).relu() * @jax_spec.Tensor::scalar(-negative_slope)
  pos + neg
}

///|
/// Element-wise exponential linear unit.
pub fn elu(
  x : @jax_spec.Tensor,
  alpha~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let vals = x.to_doubles()
  let out : Array[Double] = []
  for v in vals {
    if v > 0.0 {
      out.push(v)
    } else {
      out.push(alpha * (@math.exp(v) - 1.0))
    }
  }
  @jax_spec.Tensor::from_array(out, shape=x.shape())
}

///|
/// Element-wise numerically stable softplus.
pub fn softplus(
  x : @jax_spec.Tensor,
  beta~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let vals = x.to_doubles()
  let out : Array[Double] = []
  for v in vals {
    let bx = beta * v
    if bx > 20.0 {
      out.push(v)
    } else {
      out.push(@math.ln(1.0 + @math.exp(bx)) / beta)
    }
  }
  @jax_spec.Tensor::from_array(out, shape=x.shape())
}

///|
/// Create a 2D convolution with the given kernel size, stride and padding.
pub fn Conv2d::new(
  in_ch : Int32,
  out_ch : Int32,
  kh : Int32,
  kw : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  seed~ : UInt64 = 42UL,
) -> Conv2d raise @jax_spec.Refused {
  if in_ch <= 0 || out_ch <= 0 || kh <= 0 || kw <= 0 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("Conv2d::new: invalid dimensions")
  }
  let fan_in = in_ch * kh * kw
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let std = (2.0 / fan_in.to_double()).sqrt()
  let total = (out_ch * in_ch * kh * kw).to_int()
  let vals : Array[Double] = []
  for _i = 0; _i < total; _i = _i + 1 {
    vals.push(@moonrand.gauss(rng, mu=0.0, sigma=std))
  }
  let weight = @jax_spec.Tensor::from_array(vals, shape=[out_ch, in_ch, kh, kw])
  { out_ch, in_ch, kh, kw, stride, pad, weight, }
}

///|
/// 1D convolution layer operating on `[N, C_in, L]` tensors.
pub struct Conv1d {
  in_ch : Int32
  out_ch : Int32
  kernel_size : Int32
  stride : Int32
  pad : Int32
  weight : @jax_spec.Tensor
  bias : @jax_spec.Tensor?
}

///|
/// Create a 1D convolution with the given kernel size, stride and padding.
pub fn Conv1d::new(
  in_ch : Int32,
  out_ch : Int32,
  kernel_size : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  bias~ : Bool = true,
  seed~ : UInt64 = 42UL,
) -> Conv1d raise @jax_spec.Refused {
  if in_ch <= 0 || out_ch <= 0 || kernel_size <= 0 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("Conv1d::new: invalid dimensions")
  }
  let fan_in = in_ch * kernel_size
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let std = (2.0 / fan_in.to_double()).sqrt()
  let total = (out_ch * in_ch * kernel_size).to_int()
  let vals : Array[Double] = []
  for _i = 0; _i < total; _i = _i + 1 {
    vals.push(@moonrand.gauss(rng, mu=0.0, sigma=std))
  }
  let weight = @jax_spec.Tensor::from_array(vals, shape=[
    out_ch, in_ch, kernel_size,
  ])
  let b : @jax_spec.Tensor? = if bias {
    Some(@jax_spec.Tensor::zeros([out_ch]))
  } else {
    None
  }
  { in_ch, out_ch, kernel_size, stride, pad, weight, bias: b, }
}

///|
/// Build a 1D convolution from an explicit `[out_ch, in_ch, kernel]` weight tensor.
pub fn Conv1d::from_weight(
  weight : @jax_spec.Tensor,
  bias? : @jax_spec.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
) -> Conv1d raise @jax_spec.Refused {
  let sh = weight.shape()
  if sh.length() != 3 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("Conv1d::from_weight: expected 3D kernel")
  }
  {
    out_ch: sh[0],
    in_ch: sh[1],
    kernel_size: sh[2],
    stride,
    pad,
    weight,
    bias,
  }
}

///|
/// Convolve a `[batch, in_ch, length]` tensor.
pub fn Conv1d::forward_3d(
  self : Conv1d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 3 || sh[1] != self.in_ch {
    raise @jax_spec.ShapeMismatch("Conv1d::forward_3d: expected [N, C_in, L]")
  }
  let n = sh[0].to_int()
  let c_in = sh[1].to_int()
  let l_in = sh[2].to_int()
  let k = self.kernel_size.to_int()
  let st = self.stride.to_int()
  let pd = self.pad.to_int()
  if l_in + 2 * pd < k {
    raise @jax_spec.ShapeMismatch(
      "Conv1d::forward_3d: input shorter than kernel",
    )
  }
  let l_out = (l_in + 2 * pd - k) / st + 1
  let c_out = self.out_ch.to_int()
  let xv = x.to_doubles()
  let kv = self.weight.to_doubles()
  let bv : Array[Double]? = match self.bias {
    Some(b) => Some(b.to_doubles())
    None => None
  }
  let out = Array::make(n * c_out * l_out, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      let bias_v = match bv {
        Some(arr) => arr[oc]
        None => 0.0
      }
      for ol = 0; ol < l_out; ol = ol + 1 {
        let mut acc = bias_v
        for ic = 0; ic < c_in; ic = ic + 1 {
          for ki = 0; ki < k; ki = ki + 1 {
            let il = ol * st - pd + ki
            if il >= 0 && il < l_in {
              let x_idx = (bi * c_in + ic) * l_in + il
              let k_idx = (oc * c_in + ic) * k + ki
              acc = acc + xv[x_idx] * kv[k_idx]
            }
          }
        }
        out[(bi * c_out + oc) * l_out + ol] = acc
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c_out, l_out])
}

///|
/// 1D Batch Normalization with trainable `gamma`/`beta` (`Param`) and
/// `running_mean`/`running_var` (`State`).
pub struct BatchNorm1d {
  num_features : Int32
  eps : Double
  momentum : Double
  training : Bool
  gamma : @jax_spec.Tensor
  beta : @jax_spec.Tensor
  mut running_mean : @jax_spec.Tensor
  mut running_var : @jax_spec.Tensor
}

///|
/// Create a 1D batch normalisation layer over `dim` features.
pub fn BatchNorm1d::new(
  num_features : Int32,
  eps~ : Double = 1.0e-5,
  momentum~ : Double = 0.1,
  training~ : Bool = true,
) -> BatchNorm1d raise @jax_spec.Refused {
  if num_features <= 0 {
    raise @jax_spec.InvalidArgument("BatchNorm1d: num_features must be > 0")
  }
  {
    num_features,
    eps,
    momentum,
    training,
    gamma: @jax_spec.Tensor::ones([1, num_features]),
    beta: @jax_spec.Tensor::zeros([1, num_features]),
    running_mean: @jax_spec.Tensor::zeros([1, num_features]),
    running_var: @jax_spec.Tensor::ones([1, num_features]),
  }
}

///|
pub impl @dl_mod.Module for BatchNorm1d with fn forward(self, x) {
  let sh = x.shape()
  if x.aval().shape.length() != 2 || sh[1] != self.num_features {
    return x
  }
  let n = sh[0].to_int()
  let d = sh[1].to_int()
  let xv = x.to_doubles()
  let gv = self.gamma.to_doubles()
  let bv = self.beta.to_doubles()
  let rm = self.running_mean.to_doubles()
  let rv = self.running_var.to_doubles()
  let mean = Array::make(d, 0.0)
  let var_arr = Array::make(d, 0.0)
  if self.training && n > 0 {
    for j = 0; j < d; j = j + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s = s + xv[i * d + j]
      }
      let m = s / n.to_double()
      mean[j] = m
      let mut vs = 0.0
      for i = 0; i < n; i = i + 1 {
        let diff = xv[i * d + j] - m
        vs = vs + diff * diff
      }
      let v_biased = vs / n.to_double()
      let v_unbiased = if n > 1 { vs / (n - 1).to_double() } else { v_biased }
      var_arr[j] = v_biased
      rm[j] = (1.0 - self.momentum) * rm[j] + self.momentum * m
      rv[j] = (1.0 - self.momentum) * rv[j] + self.momentum * v_unbiased
    }
    self.running_mean = @jax_spec.Tensor::from_array(rm, shape=[1, d])
    self.running_var = @jax_spec.Tensor::from_array(rv, shape=[1, d])
  } else {
    for j = 0; j < d; j = j + 1 {
      mean[j] = rm[j]
      var_arr[j] = rv[j]
    }
  }
  let out = Array::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      let norm = (xv[i * d + j] - mean[j]) / (var_arr[j] + self.eps).sqrt()
      out[i * d + j] = norm * gv[j] + bv[j]
    }
  }
  @jax_spec.Tensor::from_array(out, shape=sh)
}

///|
pub impl @dl_mod.Module for BatchNorm1d with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  sd.insert("\{p}gamma", @dl_mod.Param, self.gamma)
  sd.insert("\{p}beta", @dl_mod.Param, self.beta)
  sd.insert("\{p}running_mean", @dl_mod.State, self.running_mean)
  sd.insert("\{p}running_var", @dl_mod.State, self.running_var)
  sd
}

///|
pub impl @dl_mod.Module for BatchNorm1d with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    num_features: self.num_features,
    eps: self.eps,
    momentum: self.momentum,
    training: self.training,
    gamma: sd.get("\{p}gamma").unwrap_or(self.gamma),
    beta: sd.get("\{p}beta").unwrap_or(self.beta),
    running_mean: sd.get("\{p}running_mean").unwrap_or(self.running_mean),
    running_var: sd.get("\{p}running_var").unwrap_or(self.running_var),
  }
}

///|
pub impl @dl_mod.Module for BatchNorm1d with fn summary_name(self) {
  "BatchNorm1d(\{self.num_features})"
}

///|
/// Group Normalization over `[N, C]` feature tensors divided into `num_groups`.
pub struct GroupNorm {
  num_groups : Int32
  num_channels : Int32
  eps : Double
  gamma : @jax_spec.Tensor
  beta : @jax_spec.Tensor
}

///|
/// Create a group normalisation layer with the given group count.
pub fn GroupNorm::new(
  num_groups : Int32,
  num_channels : Int32,
  eps~ : Double = 1.0e-5,
) -> GroupNorm raise @jax_spec.Refused {
  if num_groups <= 0 || num_channels <= 0 || num_channels % num_groups != 0 {
    raise @jax_spec.InvalidArgument(
      "GroupNorm: num_channels must be divisible by num_groups",
    )
  }
  {
    num_groups,
    num_channels,
    eps,
    gamma: @jax_spec.Tensor::ones([1, num_channels]),
    beta: @jax_spec.Tensor::zeros([1, num_channels]),
  }
}

///|
pub impl @dl_mod.Module for GroupNorm with fn forward(self, x) {
  let sh = x.shape()
  if x.aval().shape.length() != 2 || sh[1] != self.num_channels {
    return x
  }
  let n = sh[0].to_int()
  let c = sh[1].to_int()
  let g = self.num_groups.to_int()
  let gc = c / g
  let xv = x.to_doubles()
  let gv = self.gamma.to_doubles()
  let bv = self.beta.to_doubles()
  let out = Array::make(n * c, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for gi = 0; gi < g; gi = gi + 1 {
      let start = gi * gc
      let mut s = 0.0
      for j = 0; j < gc; j = j + 1 {
        s = s + xv[bi * c + start + j]
      }
      let m = s / gc.to_double()
      let mut vs = 0.0
      for j = 0; j < gc; j = j + 1 {
        let diff = xv[bi * c + start + j] - m
        vs = vs + diff * diff
      }
      let inv_std = 1.0 / (vs / gc.to_double() + self.eps).sqrt()
      for j = 0; j < gc; j = j + 1 {
        let ch = start + j
        out[bi * c + ch] = (xv[bi * c + ch] - m) * inv_std * gv[ch] + bv[ch]
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=sh)
}

///|
pub impl @dl_mod.Module for GroupNorm with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  sd.insert("\{p}gamma", @dl_mod.Param, self.gamma)
  sd.insert("\{p}beta", @dl_mod.Param, self.beta)
  sd
}

///|
pub impl @dl_mod.Module for GroupNorm with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    num_groups: self.num_groups,
    num_channels: self.num_channels,
    eps: self.eps,
    gamma: sd.get("\{p}gamma").unwrap_or(self.gamma),
    beta: sd.get("\{p}beta").unwrap_or(self.beta),
  }
}

///|
pub impl @dl_mod.Module for GroupNorm with fn summary_name(self) {
  "GroupNorm(groups=\{self.num_groups}, ch=\{self.num_channels})"
}
