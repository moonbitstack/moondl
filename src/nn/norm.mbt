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
