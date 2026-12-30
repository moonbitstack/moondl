///|
/// Optimal-transport conditional flow matching (`OT-CFM`) velocity regression loss:
/// `x_t = (1 - t) * x0 + t * x1`, target velocity `u_t = x1 - x0`.
pub fn ot_cfm_loss(
  x0 : @jax_spec.Tensor,
  x1 : @jax_spec.Tensor,
  t : Double,
  velocity_fn : (@jax_spec.Tensor, Double) -> @jax_spec.Tensor raise @jax_spec.Refused,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let xt = x0 * @jax_spec.Tensor::scalar(1.0 - t) +
    x1 * @jax_spec.Tensor::scalar(t)
  let target_v = x1 - x0
  let pred_v = velocity_fn(xt, t)
  let diff = pred_v - target_v
  (diff * diff).mean()
}

///|
/// Deterministic first-order Euler ODE sampler integrating `dx/dt = v(x, t)` from `t=0` to `t=1`.
pub fn euler_flow_sample(
  x0 : @jax_spec.Tensor,
  steps : Int32,
  velocity_fn : (@jax_spec.Tensor, Double) -> @jax_spec.Tensor raise @jax_spec.Refused,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if steps <= 0 {
    raise @jax_spec.InvalidArgument("euler_flow_sample: steps must be > 0")
  }
  let dt = 1.0 / steps.to_double()
  let mut x = x0
  for s = 0; s < steps.to_int(); s = s + 1 {
    let t = s.to_double() * dt
    let v = velocity_fn(x, t)
    x = x + v * @jax_spec.Tensor::scalar(dt)
  }
  x
}

///|
/// Second-order Heun predictor-corrector ODE sampler achieving quadratic local truncation error convergence.
pub fn heun_flow_sample(
  x0 : @jax_spec.Tensor,
  steps : Int32,
  velocity_fn : (@jax_spec.Tensor, Double) -> @jax_spec.Tensor raise @jax_spec.Refused,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if steps <= 0 {
    raise @jax_spec.InvalidArgument("heun_flow_sample: steps must be > 0")
  }
  let dt = 1.0 / steps.to_double()
  let mut x = x0
  for s = 0; s < steps.to_int(); s = s + 1 {
    let t = s.to_double() * dt
    let v1 = velocity_fn(x, t)
    let x_pred = x + v1 * @jax_spec.Tensor::scalar(dt)
    let v2 = velocity_fn(x_pred, t + dt)
    x = x + (v1 + v2) * @jax_spec.Tensor::scalar(0.5 * dt)
  }
  x
}
