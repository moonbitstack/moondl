///|
/// GAN objective families.
pub(all) enum GanObjective {
  Vanilla
  LsGan
  Hinge
  WganGp
  R1Penalty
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
  }
}

///|
/// Zero-initialized ControlNet conditional residual convolution (exact zero initial residual).
pub struct ControlNetZeroConv {
  layer : @nn.Linear
}

///|
/// Create a zero-initialised ControlNet conditioning convolution.
pub fn ControlNetZeroConv::new(
  dim : Int32,
) -> ControlNetZeroConv raise @jax_spec.Refused {
  let w = @jax_spec.Tensor::zeros([dim, dim])
  let b = @jax_spec.Tensor::zeros([dim])
  { layer: @nn.Linear::from_weights(w, bias=b), }
}

///|
pub impl @dl_mod.Module for ControlNetZeroConv with fn forward(self, x) {
  @dl_mod.Module::forward(self.layer, x)
}

///|
pub impl @dl_mod.Module for ControlNetZeroConv with fn split(self, prefix~) {
  @dl_mod.Module::split(self.layer, prefix~)
}

///|
pub impl @dl_mod.Module for ControlNetZeroConv with fn merge(self, sd, prefix~) {
  { layer: @dl_mod.Module::merge(self.layer, sd, prefix~), }
}

///|
pub impl @dl_mod.Module for ControlNetZeroConv with fn summary_name(_self) {
  "ControlNetZeroConv"
}

///|
/// Spacetime DiT block with AdaLN-Zero conditioning (exact zero initial residual gate).
pub struct SpacetimeDiTBlock {
  dim : Int32
  gate_scale : @jax_spec.Tensor
  proj : @nn.Linear
}

///|
/// Create a spatio-temporal diffusion Transformer block.
pub fn SpacetimeDiTBlock::new(
  dim : Int32,
  seed~ : UInt64 = 123UL,
) -> SpacetimeDiTBlock raise @jax_spec.Refused {
  {
    dim,
    gate_scale: @jax_spec.Tensor::zeros([dim]),
    proj: @nn.Linear::new(dim, dim, seed~),
  }
}

///|
pub impl @dl_mod.Module for SpacetimeDiTBlock with fn forward(self, x) {
  x + self.gate_scale * @dl_mod.Module::forward(self.proj, x).tanh()
}

///|
pub impl @dl_mod.Module for SpacetimeDiTBlock with fn split(self, prefix~) {
  let sd = @dl_mod.Module::split(self.proj, prefix="\{prefix}.proj")
  sd.insert("\{prefix}.gate_scale", Param, self.gate_scale)
  sd
}

///|
pub impl @dl_mod.Module for SpacetimeDiTBlock with fn merge(self, sd, prefix~) {
  {
    dim: self.dim,
    gate_scale: sd.get("\{prefix}.gate_scale").unwrap_or(self.gate_scale),
    proj: @dl_mod.Module::merge(self.proj, sd, prefix="\{prefix}.proj"),
  }
}

///|
pub impl @dl_mod.Module for SpacetimeDiTBlock with fn summary_name(_self) {
  "SpacetimeDiTBlock"
}

///|
/// Single-step consistency distillation MSE objective `||f(x_t, t) - f(x_s, s)||^2`.
pub fn consistency_loss(
  pred_t : @jax_spec.Tensor,
  target_s : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let d = pred_t - target_s.stop_gradient()
  (d * d).mean()
}
