///|
/// Generative Adversarial Network objective selector with an open `Custom` escape hatch.
pub(all) enum GanObjective {
  Vanilla
  LsGan
  Hinge
  WganGp
  R1Penalty
  Custom((Array[Double], Array[Double]) -> Double)
}

///|
/// Compute discriminator/generator loss term for common GAN objectives.
pub fn gan_loss(
  real_logits : @jax_spec.Tensor,
  fake_logits : @jax_spec.Tensor,
  objective~ : GanObjective = LsGan,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  match objective {
    LsGan => {
      let one = @jax_spec.Tensor::scalar(1.0)
      let dr = ((real_logits - one) * (real_logits - one)).mean()
      let df = (fake_logits * fake_logits).mean()
      let g = ((fake_logits - one) * (fake_logits - one)).mean()
      ((dr + df) * @jax_spec.Tensor::scalar(0.5), g)
    }
    Hinge => {
      let one = @jax_spec.Tensor::scalar(1.0)
      let d = (one - real_logits).relu().mean() +
        (one + fake_logits).relu().mean()
      let g = (-fake_logits).mean()
      (d, g)
    }
    WganGp | R1Penalty => {
      let d = fake_logits.mean() - real_logits.mean()
      let g = (-fake_logits).mean()
      (d, g)
    }
    Vanilla => {
      let d = @jax_spec.softplus(-real_logits).mean() +
        @jax_spec.softplus(fake_logits).mean()
      let g = @jax_spec.softplus(-fake_logits).mean()
      (d, g)
    }
    Custom(f) => {
      let rv = real_logits.to_doubles()
      let fv = fake_logits.to_doubles()
      (@jax_spec.Tensor::scalar(f(rv, fv)), @jax_spec.Tensor::scalar(f([], fv)))
    }
  }
}

///|
/// Discriminator loss for `d_real` and `d_fake` logits/scores under the selected `GanObjective`.
pub fn gan_discriminator_loss(
  d_real : @jax_spec.Tensor,
  d_fake : @jax_spec.Tensor,
  objective~ : GanObjective = Vanilla,
) -> Double raise @jax_spec.Refused {
  let rv = d_real.to_doubles()
  let fv = d_fake.to_doubles()
  let nr = rv.length().to_double().max(1.0)
  let nf = fv.length().to_double().max(1.0)
  match objective {
    Vanilla => {
      let mut lr = 0.0
      for v in rv {
        let p = (1.0 / (1.0 + @math.exp(-v))).max(1.0e-7)
        lr = lr - @math.ln(p)
      }
      let mut lf = 0.0
      for v in fv {
        let p = (1.0 / (1.0 + @math.exp(-v))).min(1.0 - 1.0e-7)
        lf = lf - @math.ln(1.0 - p)
      }
      lr / nr + lf / nf
    }
    LsGan => {
      let mut lr = 0.0
      for v in rv {
        let d = v - 1.0
        lr = lr + d * d
      }
      let mut lf = 0.0
      for v in fv {
        lf = lf + v * v
      }
      0.5 * (lr / nr + lf / nf)
    }
    Hinge => {
      let mut lr = 0.0
      for v in rv {
        let m = 1.0 - v
        if m > 0.0 {
          lr = lr + m
        }
      }
      let mut lf = 0.0
      for v in fv {
        let m = 1.0 + v
        if m > 0.0 {
          lf = lf + m
        }
      }
      lr / nr + lf / nf
    }
    WganGp | R1Penalty => {
      let mut mr = 0.0
      for v in rv {
        mr = mr + v
      }
      let mut mf = 0.0
      for v in fv {
        mf = mf + v
      }
      mf / nf - mr / nr
    }
    Custom(f) => f(rv, fv)
  }
}

///|
/// Generator adversarial loss for discriminator scores on fake samples.
pub fn gan_generator_loss(
  d_fake : @jax_spec.Tensor,
  objective~ : GanObjective = Vanilla,
) -> Double raise @jax_spec.Refused {
  let fv = d_fake.to_doubles()
  let nf = fv.length().to_double().max(1.0)
  match objective {
    Vanilla => {
      let mut s = 0.0
      for v in fv {
        let p = (1.0 / (1.0 + @math.exp(-v))).max(1.0e-7)
        s = s - @math.ln(p)
      }
      s / nf
    }
    LsGan => {
      let mut s = 0.0
      for v in fv {
        let d = v - 1.0
        s = s + d * d
      }
      0.5 * s / nf
    }
    Hinge | WganGp | R1Penalty => {
      let mut s = 0.0
      for v in fv {
        s = s - v
      }
      s / nf
    }
    Custom(f) => f([], fv)
  }
}

///|
/// WGAN-GP gradient penalty term `lambda * mean((||grad||_2 - 1)^2)`.
pub fn gradient_penalty(
  grad_norms : ArrayView[Double],
  lambda~ : Double = 10.0,
) -> Double {
  if grad_norms.is_empty() {
    return 0.0
  }
  let mut acc = 0.0
  for g in grad_norms {
    let d = g - 1.0
    acc = acc + d * d
  }
  lambda * acc / grad_norms.length().to_double()
}

///|
/// Compact DCGAN-style generator mapping latent codes `[N, z_dim]` to `[N, out_dim]`.
pub struct DcganGenerator {
  fc1 : @nn.Linear
  fc2 : @nn.Linear
}

///|
/// Construct a `DcganGenerator`.
pub fn DcganGenerator::new(
  z_dim : Int32,
  hidden_dim~ : Int32 = 32,
  out_dim~ : Int32 = 16,
  seed~ : UInt64 = 42UL,
) -> DcganGenerator raise @jax_spec.Refused {
  {
    fc1: @nn.Linear::new(z_dim, hidden_dim, seed~),
    fc2: @nn.Linear::new(hidden_dim, out_dim, seed=seed + 1UL),
  }
}

///|
/// Generate samples in `[-1, 1]` from latent tensor `z`.
pub fn DcganGenerator::forward(
  self : DcganGenerator,
  z : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.fc1, z).relu()
  @dl_mod.Module::forward(self.fc2, h).tanh()
}

///|
/// Compact PatchGAN local discriminator scoring each patch/row in `[N, in_dim]`.
pub struct PatchGan {
  fc1 : @nn.Linear
  score : @nn.Linear
}

///|
/// Construct a `PatchGan` discriminator.
pub fn PatchGan::new(
  in_dim : Int32,
  hidden_dim~ : Int32 = 32,
  seed~ : UInt64 = 77UL,
) -> PatchGan raise @jax_spec.Refused {
  {
    fc1: @nn.Linear::new(in_dim, hidden_dim, seed~),
    score: @nn.Linear::new(hidden_dim, 1, seed=seed + 1UL),
  }
}

///|
/// Score input samples returning unnormalized discriminator logits `[N, 1]`.
pub fn PatchGan::forward(
  self : PatchGan,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @nn.leaky_relu(@dl_mod.Module::forward(self.fc1, x))
  @dl_mod.Module::forward(self.score, h)
}

///|
/// Conditional GAN pairing a projection generator and discriminator over `(data, cond)`.
pub struct CondGan {
  gen_proj : @nn.Linear
  disc_proj : @nn.Linear
}

///|
/// Construct a `CondGan` over feature dim `data_dim` and condition dim `cond_dim`.
pub fn CondGan::new(
  data_dim : Int32,
  cond_dim : Int32,
  z_dim~ : Int32 = 8,
  seed~ : UInt64 = 99UL,
) -> CondGan raise @jax_spec.Refused {
  {
    gen_proj: @nn.Linear::new(z_dim + cond_dim, data_dim, seed~),
    disc_proj: @nn.Linear::new(data_dim + cond_dim, 1, seed=seed + 1UL),
  }
}

///|
/// Generate conditioned samples by concatenating `[z, cond]`.
pub fn CondGan::generate(
  self : CondGan,
  z : @jax_spec.Tensor,
  cond : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let zc = concat_cols(z, cond)
  @dl_mod.Module::forward(self.gen_proj, zc).tanh()
}

///|
/// Score `(x, cond)` pairs with the conditional discriminator.
pub fn CondGan::discriminate(
  self : CondGan,
  x : @jax_spec.Tensor,
  cond : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let xc = concat_cols(x, cond)
  @dl_mod.Module::forward(self.disc_proj, xc)
}

///|
fn concat_cols(
  a : @jax_spec.Tensor,
  b : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sa = a.shape()
  let sb = b.shape()
  if sa.length() != 2 || sb.length() != 2 || sa[0] != sb[0] {
    raise @jax_spec.ShapeMismatch("concat_cols: expected matching batch size")
  }
  let (n, ca, cb) = (sa[0], sa[1], sb[1])
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let out = Array::make(n * (ca + cb), 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < ca; j = j + 1 {
      out[i * (ca + cb) + j] = ad[i * ca + j]
    }
    for j = 0; j < cb; j = j + 1 {
      out[i * (ca + cb) + ca + j] = bd[i * cb + j]
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, ca + cb])
}
