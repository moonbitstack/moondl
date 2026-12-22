// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Classic `Adagrad` adaptive subgradient optimizer.
pub struct Adagrad {
  lr : Double
  eps : Double
}

///|
/// Creates an `Adagrad` transform with step size `lr`.
pub fn adagrad(lr~ : Double = 0.01, eps~ : Double = 1.0e-8) -> Adagrad {
  { lr, eps, }
}

///|
pub impl GradTransform for Adagrad with fn update(self, grads, _params, state) {
  let out : Map[String, @jax_spec.Tensor] = Map([])
  for k, g in grads {
    let prev = state.v.get(k).unwrap_or(@jax_spec.Tensor::zeros(g.shape()))
    let acc = prev + g * g
    state.v[k] = acc
    out[k] = g /
      (acc.sqrt() + @jax_spec.Tensor::scalar(self.eps)) *
      @jax_spec.Tensor::scalar(-self.lr)
  }
  out
}

///|
/// `RMSprop` exponentially weighted moving-average squared-gradient optimizer.
pub struct Rmsprop {
  lr : Double
  decay : Double
  eps : Double
}

///|
/// Creates an `Rmsprop` transform.
pub fn rmsprop(
  lr~ : Double = 0.01,
  decay~ : Double = 0.99,
  eps~ : Double = 1.0e-8,
) -> Rmsprop {
  { lr, decay, eps, }
}

///|
pub impl GradTransform for Rmsprop with fn update(self, grads, _params, state) {
  let out : Map[String, @jax_spec.Tensor] = Map([])
  let d = @jax_spec.Tensor::scalar(self.decay)
  let od = @jax_spec.Tensor::scalar(1.0 - self.decay)
  for k, g in grads {
    let prev = state.v.get(k).unwrap_or(@jax_spec.Tensor::zeros(g.shape()))
    let v = prev * d + g * g * od
    state.v[k] = v
    out[k] = g /
      (v.sqrt() + @jax_spec.Tensor::scalar(self.eps)) *
      @jax_spec.Tensor::scalar(-self.lr)
  }
  out
}

///|
/// Standard `Adam` optimizer (zero decoupled weight decay).
pub fn adam(
  lr~ : Double = 1.0e-3,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.999,
  eps~ : Double = 1.0e-8,
) -> AdamW {
  adamw(lr~, beta1~, beta2~, eps~, weight_decay=0.0)
}

///|
/// Micro-batch gradient accumulator (`Optax` `MultiSteps`).
pub struct AccumGrad {
  steps : Int32
  mut count : Int32
  buf : Map[String, @jax_spec.Tensor]
}

///|
/// Creates an `AccumGrad` accumulating `steps` micro-batches before emitting their exact mean.
pub fn AccumGrad::new(steps~ : Int32 = 4) -> AccumGrad {
  { steps: if steps < 1 { 1 } else { steps }, count: 0, buf: Map([]), }
}

///|
/// Pushes one micro-batch gradient list. Returns `Some(averaged_grads)` every `steps` calls.
pub fn AccumGrad::push(
  self : AccumGrad,
  grads : Array[(String, @jax_spec.Tensor)],
) -> Array[(String, @jax_spec.Tensor)]? {
  for pair in grads {
    let (k, g) = pair
    let cur = match self.buf.get(k) {
      Some(prev) => prev + g
      None => g
    }
    self.buf[k] = cur
  }
  self.count = self.count + 1
  if self.count >= self.steps {
    let inv = @jax_spec.Tensor::scalar(1.0 / self.steps.to_double())
    let out : Array[(String, @jax_spec.Tensor)] = []
    for pair in grads {
      let (k, _) = pair
      out.push((k, self.buf[k] * inv))
    }
    self.buf.clear()
    self.count = 0
    Some(out)
  } else {
    None
  }
}

///|
/// Lookahead slow/fast weight interpolation (`theta_slow <- theta_slow + alpha * (theta_fast - theta_slow)`).
pub fn lookahead_sync(
  slow : @jax_spec.Tensor,
  fast : @jax_spec.Tensor,
  alpha~ : Double = 0.5,
) -> @jax_spec.Tensor {
  slow + (fast - slow) * @jax_spec.Tensor::scalar(alpha)
}
