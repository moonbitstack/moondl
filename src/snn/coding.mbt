///|
/// Plug-in surrogate gradient functions for differentiable binary Heaviside spikes.
pub(all) enum SurrogateGrad {
  ATan
  FastSigmoid
  Triangle
  SuperSpike
  Gaussian
  Custom((Double) -> Double)
}

///|
/// Membrane reset modes after spike emission.
pub(all) enum ResetMode {
  SoftSubtract
  HardZero
}

///|
fn eval_surrogate(kind : SurrogateGrad, u : Double) -> Double {
  match kind {
    ATan => {
      let s = @math.PI * u
      1.0 / (1.0 + s * s)
    }
    FastSigmoid => {
      let d = 1.0 + 2.0 * u.abs()
      1.0 / (d * d)
    }
    Triangle => {
      let v = 1.0 - u.abs()
      if v > 0.0 {
        v
      } else {
        0.0
      }
    }
    SuperSpike => {
      let d = 1.0 + 10.0 * u.abs()
      1.0 / (d * d)
    }
    Gaussian => @math.exp(-2.0 * u * u)
    Custom(f) => f(u)
  }
}

///|
/// True binary Heaviside forward `Theta(v - threshold) in {0.0, 1.0}` with surrogate backward via `@jax_spec.custom_vjp`.
pub fn spike_fn(
  v : @jax_spec.Tensor,
  threshold~ : Double = 1.0,
  surrogate~ : SurrogateGrad = FastSigmoid,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @jax_spec.custom_vjp(
    ins => {
      let mem = ins[0]
      let out = mem
        .to_doubles()
        .map(fn(x) { if x >= threshold { 1.0 } else { 0.0 } })
      (@jax_spec.Tensor::from_array(out, shape=mem.shape()), [mem])
    },
    (res, g) => {
      let mem = res[0]
      let sg = mem
        .to_doubles()
        .map(fn(x) { eval_surrogate(surrogate, x - threshold) })
      [g * @jax_spec.Tensor::from_array(sg, shape=mem.shape())]
    },
    [v],
  )
}

///|
/// Temporal rate encoding converting normalized intensities into binary spike counts.
pub fn rate_encode(
  x : @jax_spec.Tensor,
  steps~ : Int32 = 4,
) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused {
  let xd = x.to_doubles()
  let sh = x.shape()
  Array::makei(steps, fn(t) {
    let thr = (t.to_double() + 0.5) / steps.to_double()
    let sp = xd.map(fn(v) { if v >= thr { 1.0 } else { 0.0 } })
    @jax_spec.Tensor::from_array(sp, shape=sh) catch {
      _ => x
    }
  })
}

///|
/// Temporal Efficient Training (TET) loss averaging cross-entropy/MSE over all simulation steps.
pub fn tet_loss(
  step_outputs : Array[@jax_spec.Tensor],
  target : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let mut acc = @jax_spec.Tensor::scalar(0.0)
  for out in step_outputs {
    let diff = out - target
    acc = acc + (diff * diff).mean()
  }
  acc * @jax_spec.Tensor::scalar(1.0 / step_outputs.length().to_double())
}

///|
/// Reward-modulated STDP (R-STDP) eligibility trace synaptic update.
pub fn r_stdp_update(
  weight : Double,
  pre_spike : Bool,
  post_spike : Bool,
  reward : Double,
  a_plus~ : Double = 0.01,
  a_minus~ : Double = 0.01,
) -> Double {
  let elig = (if post_spike && pre_spike { a_plus } else { 0.0 }) -
    (if !post_spike && pre_spike { a_minus } else { 0.0 })
  weight + reward * elig
}
