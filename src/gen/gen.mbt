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
pub fn Vae::decode(
  self : Vae,
  z : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.dec_h, z).relu()
  @dl_mod.Module::forward(self.dec_out, h)
}

///|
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
pub fn flow_matching_loss(
  v_pred : @jax_spec.Tensor,
  x0 : @jax_spec.Tensor,
  x1 : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let diff = v_pred - (x1 - x0)
  (diff * diff).mean()
}
