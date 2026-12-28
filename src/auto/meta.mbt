///|
/// Declarative neural architecture search space.
pub struct ArchSpace {
  candidates : Array[String]
  min_layers : Int32
  max_layers : Int32
}

///|
/// Create a searchable architecture space over layer choices.
pub fn ArchSpace::new(
  candidates : Array[String],
  min_layers~ : Int32 = 1,
  max_layers~ : Int32 = 4,
) -> ArchSpace {
  { candidates, min_layers, max_layers, }
}

///|
/// Joint TPE + ASHA multi-fidelity hyperparameter tuning delegating to `@moonopt/bo`.
pub fn tune_hpo_tpe_asha(
  eval_fn : (Double, Double) -> Double,
  lr_min~ : Double = 1.0e-4,
  lr_max~ : Double = 1.0,
  n_trials~ : Int32 = 8,
  seed~ : UInt64 = 42UL,
) -> (Double, Double) raise @jax_spec.Refused {
  let space = @opt_spec.SearchSpace::new().add_float(
    "lr",
    lr_min,
    lr_max,
    log_scale=true,
  ) catch {
    _ => raise @jax_spec.InvalidArgument("invalid search space bounds")
  }
  let tpe = @bo.TpeOptimizer::new(space, n_startup=3, seed~)
  let asha = @bo.AshaScheduler::new(
    min_resource=1.0,
    max_resource=4.0,
    reduction_factor=2.0,
  )
  let mut best_lr = lr_min
  let mut best_loss = 1.0e308
  for i = 0; i < n_trials; i = i + 1 {
    let params = @opt_spec.AskTellOptimizer::ask(tpe)
    let lr = params.get("lr").unwrap_or(lr_min)
    let loss1 = eval_fn(lr, 1.0)
    let pruned = @opt_spec.MultiFidelityScheduler::should_prune(
      asha, i, 1.0, loss1,
    )
    let final_loss = if pruned { loss1 } else { eval_fn(lr, 4.0) }
    @opt_spec.AskTellOptimizer::tell(
      tpe,
      @opt_spec.Trial::complete(
        i,
        params,
        [final_loss],
        fidelity=if pruned { 1.0 } else { 4.0 },
      ),
    )
    if final_loss < best_loss {
      best_loss = final_loss
      best_lr = lr
    }
  }
  (best_lr, best_loss)
}

///|
/// Continuous relaxation DARTS supernet wrapping `@moe.MoeContainer` in dense tracing mode.
pub struct DartsSupernet {
  container : @moe.MoeContainer
}

///|
/// Create a DARTS-style supernet from the given architecture space.
pub fn DartsSupernet::new(
  in_dim : Int32,
  ops : Array[@dl_mod.Layer],
  seed~ : UInt64 = 42UL,
) -> DartsSupernet raise @jax_spec.Refused {
  let container = @moe.MoeContainer::new(
    in_dim,
    ops,
    input_mode=Shared,
    router_spec=Dense,
    combine_mode=Fuse(rule=WeightedSum),
    seed~,
  )
  { container, }
}

///|
/// Run a candidate architecture through the supernet.
pub fn DartsSupernet::forward(
  self : DartsSupernet,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let ctx = @dl_mod.TrainCtx::new(training=true, tracing=true)
  self.container.forward_with_ctx(x, ctx)
}

///|
/// Task-agnostic inner-loop MAML adaptation step returning fast task-adapted parameters.
pub fn maml_adapt(
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  params : @jax_spec.Tensor,
  inner_lr~ : Double = 0.05,
  steps~ : Int32 = 3,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let mut p = params
  let lr = @jax_spec.Tensor::scalar(inner_lr)
  for _s = 0; _s < steps; _s = _s + 1 {
    let g = @jax_trace.grad(loss_fn, p)
    p = p - g * lr
  }
  p
}

///|
/// First-order Reptile meta-update moving meta-parameters toward task-adapted parameters.
pub fn reptile_update(
  meta_params : @jax_spec.Tensor,
  adapted_params : @jax_spec.Tensor,
  meta_lr~ : Double = 0.1,
) -> @jax_spec.Tensor {
  meta_params +
  (adapted_params - meta_params) * @jax_spec.Tensor::scalar(meta_lr)
}

///|
/// Prototypical Network negative squared Euclidean distance logits `[Q, C]`.
pub fn proto_logits(
  queries : @jax_spec.Tensor,
  prototypes : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let qd = queries.to_doubles()
  let pd = prototypes.to_doubles()
  let (nq, d) = (queries.shape()[0], queries.shape()[1])
  let nc = prototypes.shape()[0]
  let out = Array::make(nq * nc, 0.0)
  for q = 0; q < nq; q = q + 1 {
    for c = 0; c < nc; c = c + 1 {
      let mut dist2 = 0.0
      for j = 0; j < d; j = j + 1 {
        let diff = qd[q * d + j] - pd[c * d + j]
        dist2 = dist2 + diff * diff
      }
      out[q * nc + c] = -dist2
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[nq, nc])
}
