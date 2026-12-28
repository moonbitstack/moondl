///|
/// Optimizer state storing first/second moments per parameter path and step counter.
pub struct OptState {
  mut step : Int32
  m : Map[String, @jax_spec.Tensor]
  v : Map[String, @jax_spec.Tensor]
}

///|
/// Create empty optimizer state for momentum and Adam accumulators.
pub fn OptState::new() -> OptState {
  { step: 0, m: Map([]), v: Map([]), }
}

///|
/// Stateless composable gradient transformation (`Optax`-style).
pub(open) trait GradTransform {
  fn update(
    Self,
    grads : Map[String, @jax_spec.Tensor],
    params : @dl_mod.StateDict,
    state : OptState,
  ) -> Map[String, @jax_spec.Tensor] raise @jax_spec.Refused
}

///|
/// SGD gradient transform with optional momentum.
pub struct Sgd {
  lr : Double
  momentum : Double
}

///|
/// Create an SGD transform with learning rate and momentum.
pub fn sgd(lr~ : Double = 0.01, momentum~ : Double = 0.0) -> Sgd {
  { lr, momentum, }
}

///|
pub impl GradTransform for Sgd with fn update(self, grads, _params, state) {
  let updates : Map[String, @jax_spec.Tensor] = Map([])
  let neg_lr = @jax_spec.Tensor::scalar(-self.lr)
  let mu = @jax_spec.Tensor::scalar(self.momentum)
  for k, g in grads {
    if self.momentum > 0.0 {
      let prev = state.m.get(k).unwrap_or(@jax_spec.Tensor::zeros(g.shape()))
      let v = prev * mu + g
      state.m[k] = v
      updates[k] = v * neg_lr
    } else {
      updates[k] = g * neg_lr
    }
  }
  updates
}

///|
/// Decoupled-weight-decay Adam transform with bias-corrected moments.
pub struct AdamW {
  lr : Double
  beta1 : Double
  beta2 : Double
  eps : Double
  weight_decay : Double
}

///|
/// Create an AdamW transform with learning rate, betas, epsilon and weight decay.
pub fn adamw(
  lr~ : Double = 0.001,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.999,
  eps~ : Double = 1.0e-8,
  weight_decay~ : Double = 0.01,
) -> AdamW {
  { lr, beta1, beta2, eps, weight_decay, }
}

///|
pub impl GradTransform for AdamW with fn update(self, grads, params, state) {
  state.step = state.step + 1
  let t = state.step.to_double()
  let b1_t = @math.pow(self.beta1, t)
  let b2_t = @math.pow(self.beta2, t)
  let one = @jax_spec.Tensor::scalar(1.0)
  let b1 = @jax_spec.Tensor::scalar(self.beta1)
  let one_b1 = @jax_spec.Tensor::scalar(1.0 - self.beta1)
  let b2 = @jax_spec.Tensor::scalar(self.beta2)
  let one_b2 = @jax_spec.Tensor::scalar(1.0 - self.beta2)
  let inv_1_b1 = @jax_spec.Tensor::scalar(1.0 / (1.0 - b1_t))
  let inv_1_b2 = @jax_spec.Tensor::scalar(1.0 / (1.0 - b2_t))
  let eps_t = @jax_spec.Tensor::scalar(self.eps)
  let lr_t = @jax_spec.Tensor::scalar(self.lr)
  let wd_t = @jax_spec.Tensor::scalar(self.lr * self.weight_decay)
  let updates : Map[String, @jax_spec.Tensor] = Map([])
  for k, g in grads {
    let m0 = state.m.get(k).unwrap_or(@jax_spec.Tensor::zeros(g.shape()))
    let v0 = state.v.get(k).unwrap_or(@jax_spec.Tensor::zeros(g.shape()))
    let m1 = b1 * m0 + one_b1 * g
    let v1 = b2 * v0 + one_b2 * (g * g)
    state.m[k] = m1
    state.v[k] = v1
    let m_hat = m1 * inv_1_b1
    let v_hat = v1 * inv_1_b2
    let step_u = lr_t * m_hat / (v_hat.sqrt() + eps_t)
    let wd_u = match params.get(k) {
      Some(p) => p * wd_t
      None => @jax_spec.Tensor::zeros(g.shape())
    }
    let _ = one
    updates[k] = -(step_u + wd_u)
  }
  updates
}

///|
/// Gradient transform that rescales updates whose global L2 norm exceeds `max_norm`.
pub struct ClipByGlobalNorm {
  max_norm : Double
}

///|
/// Create a global-norm gradient clipping transform.
pub fn clip_by_global_norm(max_norm~ : Double = 1.0) -> ClipByGlobalNorm {
  { max_norm, }
}

///|
pub impl GradTransform for ClipByGlobalNorm with fn update(
  self,
  grads,
  _params,
  _state,
) {
  let mut norm_sq = 0.0
  for _, g in grads {
    for v in g.to_doubles() {
      norm_sq = norm_sq + v * v
    }
  }
  let gnorm = norm_sq.sqrt()
  if gnorm <= self.max_norm || gnorm < 1.0e-12 {
    return grads
  }
  let scale = @jax_spec.Tensor::scalar(self.max_norm / gnorm)
  let out : Map[String, @jax_spec.Tensor] = Map([])
  for k, g in grads {
    out[k] = g * scale
  }
  out
}

///|
/// Linear warmup followed by cosine decay to zero at `total_steps`.
pub fn warmup_cosine_schedule(
  step : Int32,
  warmup_steps : Int32,
  total_steps : Int32,
  peak_lr : Double,
) -> Double {
  if step < warmup_steps && warmup_steps > 0 {
    peak_lr * step.to_double() / warmup_steps.to_double()
  } else if step >= total_steps {
    0.0
  } else {
    let denom = (total_steps - warmup_steps).to_double()
    let prog = if denom <= 0.0 {
      1.0
    } else {
      (step - warmup_steps).to_double() / denom
    }
    0.5 * peak_lr * (1.0 + @math.cos(@math.PI * prog))
  }
}

///|
/// Apply parameter updates `p_new = p + update` returning a new `StateDict`.
pub fn apply_updates(
  params : @dl_mod.StateDict,
  updates : Map[String, @jax_spec.Tensor],
) -> @dl_mod.StateDict {
  let out = @dl_mod.StateDict::empty()
  for k, s in params.entries {
    let next_v = match updates.get(k) {
      Some(u) => s.value + u
      None => s.value
    }
    out.insert(k, s.role, next_v)
  }
  out
}

///|
/// Mixed-precision dynamic `AmpScaler`.
pub struct AmpScaler {
  mut scale : Double
  growth_factor : Double
  backoff_factor : Double
}

///|
/// Create a dynamic loss scaler with an initial scale and growth/backoff factors.
pub fn AmpScaler::new(init_scale~ : Double = 65536.0) -> AmpScaler {
  { scale: init_scale, growth_factor: 2.0, backoff_factor: 0.5, }
}

///|
/// Grow the scale after a finite step and back off when non-finite values are found.
pub fn AmpScaler::update(self : AmpScaler, found_inf : Bool) -> Unit {
  if found_inf {
    self.scale = self.scale * self.backoff_factor
  } else {
    self.scale = self.scale * self.growth_factor
  }
}
