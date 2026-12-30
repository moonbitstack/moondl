///|
/// Three-layer `@moonknob` configuration governing training loop hyperparameters.
pub(all) struct TrainConfig {
  epochs : Int32
  batch_size : Int32
  grad_accum_steps : Int32
  max_grad_norm : Double
  patience : Int32
  seed : UInt64
}

///|
/// Return the default `TrainConfig` preset.
pub fn TrainConfig::default() -> TrainConfig {
  {
    epochs: 10,
    batch_size: 32,
    grad_accum_steps: 1,
    max_grad_norm: 1.0,
    patience: 5,
    seed: 42UL,
  }
}

///|
/// Introspection schema for `TrainConfig` knobs.
pub fn TrainConfig::schema() -> @moonknob.KnobSchema {
  @moonknob.KnobSchema::new([
    @moonknob.KnobMeta::new("epochs", type_name="Int32", default_repr="10"),
    @moonknob.KnobMeta::new("batch_size", type_name="Int32", default_repr="32"),
    @moonknob.KnobMeta::new(
      "grad_accum_steps",
      type_name="Int32",
      default_repr="1",
    ),
    @moonknob.KnobMeta::new(
      "max_grad_norm",
      type_name="Double",
      default_repr="1.0",
    ),
    @moonknob.KnobMeta::new("patience", type_name="Int32", default_repr="5"),
    @moonknob.KnobMeta::new("seed", type_name="UInt64", default_repr="42"),
  ])
}

///|
pub impl @moonknob.Mergeable for TrainConfig with fn merge_into(
  self,
  other,
  m,
  prefix,
) {
  {
    epochs: m.pick(
      @moonknob.Merge::scoped_name(prefix, "epochs"),
      self.epochs,
      Some(other.epochs),
    ),
    batch_size: m.pick(
      @moonknob.Merge::scoped_name(prefix, "batch_size"),
      self.batch_size,
      Some(other.batch_size),
    ),
    grad_accum_steps: m.pick(
      @moonknob.Merge::scoped_name(prefix, "grad_accum_steps"),
      self.grad_accum_steps,
      Some(other.grad_accum_steps),
    ),
    max_grad_norm: m.pick(
      @moonknob.Merge::scoped_name(prefix, "max_grad_norm"),
      self.max_grad_norm,
      Some(other.max_grad_norm),
    ),
    patience: m.pick(
      @moonknob.Merge::scoped_name(prefix, "patience"),
      self.patience,
      Some(other.patience),
    ),
    seed: m.pick(
      @moonknob.Merge::scoped_name(prefix, "seed"),
      self.seed,
      Some(other.seed),
    ),
  }
}

///|
/// Resolve `TrainConfig` by merging `Preset < extra` with validation guards.
pub fn TrainConfig::resolve(
  extra : TrainConfig,
  wins~ : @moonknob.Wins = Extra,
) -> TrainConfig raise @jax_spec.Refused {
  let m = @moonknob.Merge::new(wins)
  let cfg = m.combine(TrainConfig::default(), extra, prefix="train")
  if cfg.epochs <= 0 || cfg.batch_size <= 0 || cfg.grad_accum_steps <= 0 {
    raise @jax_spec.InvalidArgument(
      "TrainConfig: epochs, batch_size and grad_accum_steps must be > 0",
    )
  }
  cfg
}

///|
/// Three-layer `@moonknob` configuration governing optimizer hyperparameters.
pub(all) struct OptConfig {
  lr : Double
  weight_decay : Double
  beta1 : Double
  beta2 : Double
  eps : Double
}

///|
/// Return the default `OptConfig` preset.
pub fn OptConfig::default() -> OptConfig {
  { lr: 1.0e-3, weight_decay: 0.01, beta1: 0.9, beta2: 0.999, eps: 1.0e-8, }
}

///|
pub impl @moonknob.Mergeable for OptConfig with fn merge_into(
  self,
  other,
  m,
  prefix,
) {
  {
    lr: m.pick(
      @moonknob.Merge::scoped_name(prefix, "lr"),
      self.lr,
      Some(other.lr),
    ),
    weight_decay: m.pick(
      @moonknob.Merge::scoped_name(prefix, "weight_decay"),
      self.weight_decay,
      Some(other.weight_decay),
    ),
    beta1: m.pick(
      @moonknob.Merge::scoped_name(prefix, "beta1"),
      self.beta1,
      Some(other.beta1),
    ),
    beta2: m.pick(
      @moonknob.Merge::scoped_name(prefix, "beta2"),
      self.beta2,
      Some(other.beta2),
    ),
    eps: m.pick(
      @moonknob.Merge::scoped_name(prefix, "eps"),
      self.eps,
      Some(other.eps),
    ),
  }
}

///|
/// Resolve `OptConfig` with validation guards.
pub fn OptConfig::resolve(
  extra : OptConfig,
  wins~ : @moonknob.Wins = Extra,
) -> OptConfig raise @jax_spec.Refused {
  let m = @moonknob.Merge::new(wins)
  let cfg = m.combine(OptConfig::default(), extra, prefix="opt")
  if cfg.lr <= 0.0 || cfg.weight_decay < 0.0 || cfg.eps <= 0.0 {
    raise @jax_spec.InvalidArgument(
      "OptConfig: require lr > 0, weight_decay >= 0 and eps > 0",
    )
  }
  cfg
}

///|
/// Three-layer `@moonknob` configuration governing AutoDL / hyperparameter search budgets.
pub(all) struct AutoConfig {
  trials : Int32
  lr_min : Double
  lr_max : Double
  seed : UInt64
}

///|
/// Return the default `AutoConfig` preset.
pub fn AutoConfig::default() -> AutoConfig {
  { trials: 16, lr_min: 1.0e-5, lr_max: 1.0, seed: 42UL, }
}

///|
pub impl @moonknob.Mergeable for AutoConfig with fn merge_into(
  self,
  other,
  m,
  prefix,
) {
  {
    trials: m.pick(
      @moonknob.Merge::scoped_name(prefix, "trials"),
      self.trials,
      Some(other.trials),
    ),
    lr_min: m.pick(
      @moonknob.Merge::scoped_name(prefix, "lr_min"),
      self.lr_min,
      Some(other.lr_min),
    ),
    lr_max: m.pick(
      @moonknob.Merge::scoped_name(prefix, "lr_max"),
      self.lr_max,
      Some(other.lr_max),
    ),
    seed: m.pick(
      @moonknob.Merge::scoped_name(prefix, "seed"),
      self.seed,
      Some(other.seed),
    ),
  }
}

///|
/// Resolve `AutoConfig` with validation guards.
pub fn AutoConfig::resolve(
  extra : AutoConfig,
  wins~ : @moonknob.Wins = Extra,
) -> AutoConfig raise @jax_spec.Refused {
  let m = @moonknob.Merge::new(wins)
  let cfg = m.combine(AutoConfig::default(), extra, prefix="auto")
  if cfg.trials <= 0 || cfg.lr_min <= 0.0 || cfg.lr_min >= cfg.lr_max {
    raise @jax_spec.InvalidArgument(
      "AutoConfig: require trials > 0 and 0 < lr_min < lr_max",
    )
  }
  cfg
}
