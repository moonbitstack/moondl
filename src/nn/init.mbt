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
/// Return a Xavier-normal weight tensor of shape `[rows, cols]`.
pub fn xavier_normal(
  rows : Int32,
  cols : Int32,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let std = (2.0 / (rows + cols).to_double()).sqrt()
  let vals : Array[Double] = []
  let n = rows.to_int() * cols.to_int()
  for _i = 0; _i < n; _i = _i + 1 {
    vals.push(@moonrand.gauss(rng, mu=0.0, sigma=std))
  }
  @jax_spec.Tensor::from_array(vals, shape=[rows, cols])
}

///|
/// Return a Kaiming-uniform weight tensor of shape `[rows, cols]`.
pub fn kaiming_uniform(
  rows : Int32,
  cols : Int32,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let limit = (6.0 / rows.to_double()).sqrt()
  let vals : Array[Double] = []
  let n = rows.to_int() * cols.to_int()
  for _i = 0; _i < n; _i = _i + 1 {
    let u = @moonrand.random(rng) * 2.0 - 1.0
    vals.push(u * limit)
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
/// Element-wise Mish activation `x * tanh(softplus(x))`.
pub fn mish(x : @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused {
  x * softplus(x).tanh()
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
