///|
/// Variational Autoencoder (encoder + reparameterization + decoder).
pub struct Vae {
  enc_h : @nn.Linear
  enc_mu : @nn.Linear
  enc_logvar : @nn.Linear
  dec_h : @nn.Linear
  dec_out : @nn.Linear
}

///|
/// Create a VAE with an encoder, latent projections and a decoder.
pub fn Vae::new(
  in_dim : Int32,
  hidden_dim~ : Int32 = 16,
  latent_dim~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> Vae raise @jax_spec.Refused {
  {
    enc_h: @nn.Linear::new(in_dim, hidden_dim, seed~),
    enc_mu: @nn.Linear::new(hidden_dim, latent_dim, seed=seed + 1UL),
    enc_logvar: @nn.Linear::new(hidden_dim, latent_dim, seed=seed + 2UL),
    dec_h: @nn.Linear::new(latent_dim, hidden_dim, seed=seed + 3UL),
    dec_out: @nn.Linear::new(hidden_dim, in_dim, seed=seed + 4UL),
  }
}

///|
/// Encode a batch into `(mu, logvar)` latent statistics.
pub fn Vae::encode(
  self : Vae,
  x : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.enc_h, x).relu()
  (
    @dl_mod.Module::forward(self.enc_mu, h),
    @dl_mod.Module::forward(self.enc_logvar, h),
  )
}

///|
/// Decode latent samples back to input space.
pub fn Vae::decode(
  self : Vae,
  z : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.dec_h, z).relu()
  @dl_mod.Module::forward(self.dec_out, h)
}

///|
/// Sample `mu + eps * exp(0.5 * logvar)` for the reparameterisation trick.
pub fn reparameterize(
  mu : @jax_spec.Tensor,
  logvar : @jax_spec.Tensor,
  eps : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let std = (logvar * @jax_spec.Tensor::scalar(0.5)).exp()
  mu + eps * std
}

///|
/// DDPM linear beta noise scheduler.
pub struct DdpmScheduler {
  num_steps : Int32
  alphas_cumprod : Array[Double]
}

///|
/// Build a linear-beta DDPM noise schedule over `num_steps` steps.
pub fn DdpmScheduler::new(
  num_steps~ : Int32 = 100,
  beta_start~ : Double = 0.0001,
  beta_end~ : Double = 0.02,
) -> DdpmScheduler {
  let alphas_cumprod : Array[Double] = []
  let mut prod = 1.0
  for t = 0; t < num_steps.to_int(); t = t + 1 {
    let frac = if num_steps <= 1 {
      0.0
    } else {
      t.to_double() / (num_steps - 1).to_double()
    }
    let beta = beta_start + frac * (beta_end - beta_start)
    prod = prod * (1.0 - beta)
    alphas_cumprod.push(prod)
  }
  { num_steps, alphas_cumprod, }
}

///|
/// Mix `x0` with `noise` at diffusion step `t` using the cumulative alpha schedule.
pub fn DdpmScheduler::add_noise(
  self : DdpmScheduler,
  x0 : @jax_spec.Tensor,
  noise : @jax_spec.Tensor,
  t : Int32,
) -> @jax_spec.Tensor {
  let ac = self.alphas_cumprod[t.to_int()]
  let s1 = @jax_spec.Tensor::scalar(ac.sqrt())
  let s2 = @jax_spec.Tensor::scalar((1.0 - ac).sqrt())
  x0 * s1 + noise * s2
}

///|
/// Mean squared error between predicted and target flow velocities.
pub fn flow_matching_loss(
  v_pred : @jax_spec.Tensor,
  x0 : @jax_spec.Tensor,
  x1 : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let diff = v_pred - (x1 - x0)
  (diff * diff).mean()
}

///|
/// Implement `Module` for `Vae` using deterministic mean latent decoding (`decode(encode(x).0)`).
pub impl @dl_mod.Module for Vae with fn forward(self, x) {
  let (mu, _logvar) = self.encode(x)
  self.decode(mu)
}

///|
pub impl @dl_mod.Module for Vae with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  for k, s in @dl_mod.Module::split(self.enc_h, prefix="\{p}enc_h").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.enc_mu, prefix="\{p}enc_mu").entries {
    sd.entries[k] = s
  }
  for
    k, s in @dl_mod.Module::split(self.enc_logvar, prefix="\{p}enc_logvar").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.dec_h, prefix="\{p}dec_h").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.dec_out, prefix="\{p}dec_out").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for Vae with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    enc_h: @dl_mod.Module::merge(self.enc_h, sd, prefix="\{p}enc_h"),
    enc_mu: @dl_mod.Module::merge(self.enc_mu, sd, prefix="\{p}enc_mu"),
    enc_logvar: @dl_mod.Module::merge(
      self.enc_logvar,
      sd,
      prefix="\{p}enc_logvar",
    ),
    dec_h: @dl_mod.Module::merge(self.dec_h, sd, prefix="\{p}dec_h"),
    dec_out: @dl_mod.Module::merge(self.dec_out, sd, prefix="\{p}dec_out"),
  }
}

///|
pub impl @dl_mod.Module for Vae with fn summary_name(_self) {
  "Vae"
}

///|
/// Beta-VAE ELBO loss: MSE reconstruction + `beta` * mean KL divergence to `N(0, I)`.
pub fn vae_elbo_loss(
  recon : @jax_spec.Tensor,
  x : @jax_spec.Tensor,
  mu : @jax_spec.Tensor,
  logvar : @jax_spec.Tensor,
  beta~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let diff = recon - x
  let recon_loss = (diff * diff).mean()
  let one = @jax_spec.Tensor::scalar(1.0)
  let half = @jax_spec.Tensor::scalar(-0.5)
  let kl = (one + logvar - mu * mu - logvar.exp()).mean() * half
  recon_loss + kl * @jax_spec.Tensor::scalar(beta)
}

///|
/// Deterministic/stochastic DDIM reverse step from timestep `t` to `t_prev`.
pub fn DdpmScheduler::ddim_step(
  self : DdpmScheduler,
  x_t : @jax_spec.Tensor,
  eps_pred : @jax_spec.Tensor,
  t : Int32,
  t_prev : Int32,
) -> @jax_spec.Tensor {
  let ac_t = self.alphas_cumprod[t.to_int()]
  let ac_prev = if t_prev < 0 {
    1.0
  } else {
    self.alphas_cumprod[t_prev.to_int()]
  }
  let x0_pred = (x_t - eps_pred * @jax_spec.Tensor::scalar((1.0 - ac_t).sqrt())) /
    @jax_spec.Tensor::scalar(ac_t.sqrt())
  x0_pred * @jax_spec.Tensor::scalar(ac_prev.sqrt()) +
  eps_pred * @jax_spec.Tensor::scalar((1.0 - ac_prev).sqrt())
}
