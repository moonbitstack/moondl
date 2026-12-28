///|
/// Physics-Informed Neural Network scalar residual `(u_pred - u_target)^2` + gradient norm.
pub fn pinn_residual(
  u_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  x : @jax_spec.Tensor,
  rhs : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let du_dx = @moonjax.grad(t => u_fn(t).sum(), x)
  let r = du_dx - rhs
  (r * r).mean()
}

///|
/// 4th-order Runge-Kutta Neural ODE integrator.
pub fn neural_ode_rk4(
  f : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  y0 : @jax_spec.Tensor,
  dt~ : Double = 0.05,
  steps~ : Int32 = 10,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @jax_spec.Tensor::scalar(dt)
  let half_h = @jax_spec.Tensor::scalar(0.5 * dt)
  let sixth = @jax_spec.Tensor::scalar(dt / 6.0)
  let two = @jax_spec.Tensor::scalar(2.0)
  let mut y = y0
  for _s = 0; _s < steps.to_int(); _s = _s + 1 {
    let k1 = f(y)
    let k2 = f(y + k1 * half_h)
    let k3 = f(y + k2 * half_h)
    let k4 = f(y + k3 * h)
    y = y + (k1 + two * k2 + two * k3 + k4) * sixth
  }
  y
}

///|
/// 1D Fourier Neural Operator spectral projection layer.
pub struct SpectralConv1d {
  modes : Int32
  weights : @jax_spec.Tensor
}

///|
/// Create a 1D spectral convolution keeping `modes` Fourier modes.
pub fn SpectralConv1d::new(
  modes~ : Int32 = 4,
) -> SpectralConv1d raise @jax_spec.Refused {
  {
    modes,
    weights: @jax_spec.Tensor::from_array(Array::make(modes.to_int(), 1.0), shape=[
      1, modes,
    ]),
  }
}

///|
/// Apply the spectral projection to a `[batch, length]` or `[length]` tensor.
pub fn SpectralConv1d::forward(
  self : SpectralConv1d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let xv = x.to_doubles()
  let wv = self.weights.to_doubles()
  let n = xv.length()
  let m = self.modes.to_int()
  let out = Array::make(n, 0.0)
  for k = 0; k < m && k < n; k = k + 1 {
    let mut re = 0.0
    let mut im = 0.0
    for j = 0; j < n; j = j + 1 {
      let ang = 2.0 * @math.PI * k.to_double() * j.to_double() / n.to_double()
      re = re + xv[j] * @math.cos(ang)
      im = im - xv[j] * @math.sin(ang)
    }
    let wk = wv[k]
    for j = 0; j < n; j = j + 1 {
      let ang = 2.0 * @math.PI * k.to_double() * j.to_double() / n.to_double()
      out[j] = out[j] +
        wk * (re * @math.cos(ang) - im * @math.sin(ang)) / n.to_double()
    }
  }
  @jax_spec.Tensor::from_array(out, shape=x.shape())
}

///|
/// Deep Operator Network (DeepONet) combining a branch network (function samples)
/// and trunk network (query coordinates) via inner product.
pub struct DeepONet {
  branch : @nn.Linear
  trunk : @nn.Linear
  bias : @jax_spec.Tensor
}

///|
/// Create a DeepONet with the given branch and trunk widths.
pub fn DeepONet::new(
  branch_in : Int32,
  trunk_in : Int32,
  latent_dim~ : Int32 = 8,
  seed~ : UInt64 = 42UL,
) -> DeepONet raise @jax_spec.Refused {
  {
    branch: @nn.Linear::new(branch_in, latent_dim, seed~),
    trunk: @nn.Linear::new(trunk_in, latent_dim, seed=seed + 1UL),
    bias: @jax_spec.Tensor::zeros([1, 1]),
  }
}

///|
/// Evaluate the DeepONet on branch and trunk inputs.
pub fn DeepONet::eval(
  self : DeepONet,
  u_sensors : @jax_spec.Tensor,
  y_coords : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let b = @dl_mod.Module::forward(self.branch, u_sensors).tanh()
  let t = @dl_mod.Module::forward(self.trunk, y_coords).tanh()
  b.matmul(t.transpose()) + self.bias.broadcast_to([b.shape()[0], t.shape()[0]])
}
