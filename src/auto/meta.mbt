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

///|
/// Meta-learning algorithm variant for `MetaLearner`.
pub(all) enum MetaKind {
  Maml
  Fomaml
  Imaml
  Reptile
}

///|
/// Generic bi-level meta-learning kernel supporting `Maml`, `Fomaml`, proximal `Imaml`, and `Reptile`.
pub struct MetaLearner {
  kind : MetaKind
  inner_lr : Double
  meta_lr : Double
  inner_steps : Int32
  lambda_reg : Double
}

///|
/// Create a `MetaLearner` with the specified algorithm variant and step sizes.
pub fn MetaLearner::new(
  kind : MetaKind,
  inner_lr~ : Double = 0.05,
  meta_lr~ : Double = 0.1,
  inner_steps~ : Int32 = 3,
  lambda_reg~ : Double = 1.0,
) -> MetaLearner {
  { kind, inner_lr, meta_lr, inner_steps, lambda_reg, }
}

///|
/// Run inner-loop task adaptation starting from `params`.
/// For `Imaml`, adds proximal regularization `0.5 * lambda_reg * ||p - params||^2`.
pub fn MetaLearner::adapt(
  self : MetaLearner,
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  params : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  match self.kind {
    Imaml => {
      let half_lam = @jax_spec.Tensor::scalar(0.5 * self.lambda_reg)
      let reg_loss = fn(
        p : @jax_spec.Tensor,
      ) -> @jax_spec.Tensor raise @jax_spec.Refused {
        let diff = p - params
        loss_fn(p) + (diff * diff).sum() * half_lam
      }
      maml_adapt(
        reg_loss,
        params,
        inner_lr=self.inner_lr,
        steps=self.inner_steps,
      )
    }
    Maml | Fomaml | Reptile =>
      maml_adapt(
        loss_fn,
        params,
        inner_lr=self.inner_lr,
        steps=self.inner_steps,
      )
  }
}

///|
/// Perform one outer meta-update step across a batch of `(support_loss, query_loss)` task pairs.
pub fn MetaLearner::meta_step(
  self : MetaLearner,
  tasks : Array[
    (
      (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
      (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
    ),
  ],
  params : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if tasks.is_empty() {
    return params
  }
  let n_inv = @jax_spec.Tensor::scalar(1.0 / tasks.length().to_double())
  match self.kind {
    Reptile => {
      let mut acc = @jax_spec.Tensor::zeros(params.shape())
      for t in tasks {
        let adapted = self.adapt(t.0, params)
        acc = acc + (adapted - params)
      }
      params + acc * n_inv * @jax_spec.Tensor::scalar(self.meta_lr)
    }
    Fomaml | Maml | Imaml => {
      let mut grad_acc = @jax_spec.Tensor::zeros(params.shape())
      for t in tasks {
        let adapted = self.adapt(t.0, params)
        let g = match self.kind {
          Maml => {
            let meta_loss = fn(
              p : @jax_spec.Tensor,
            ) -> @jax_spec.Tensor raise @jax_spec.Refused {
              let a = self.adapt(t.0, p)
              (t.1)(a)
            }
            @jax_trace.grad(meta_loss, params)
          }
          Imaml => {
            // Exact Rayleigh-quotient 1-step solver for (I + (1/lambda) H) v = g_q
            let gq = @jax_trace.grad(t.1, adapted)
            let eps = @jax_spec.Tensor::scalar(1.0e-3)
            let gp = @jax_trace.grad(t.0, adapted + gq * eps)
            let gm = @jax_trace.grad(t.0, adapted - gq * eps)
            let hvp = (gp - gm) / (@jax_spec.Tensor::scalar(2.0) * eps)
            let lhs = gq + hvp / @jax_spec.Tensor::scalar(self.lambda_reg)
            let num = (gq * gq).sum().to_doubles()[0]
            let den = (gq * lhs).sum().to_doubles()[0]
            let alpha = if den > 1.0e-12 {
              (num / den).max(0.0).min(1.0)
            } else {
              1.0
            }
            gq * @jax_spec.Tensor::scalar(alpha)
          }
          _ => @jax_trace.grad(t.1, adapted)
        }
        grad_acc = grad_acc + g
      }
      params - grad_acc * n_inv * @jax_spec.Tensor::scalar(self.meta_lr)
    }
  }
}

///|
/// Matching Network attention-weighted class logits `[Q, num_classes]` using cosine similarity.
pub fn match_net_logits(
  queries : @jax_spec.Tensor,
  support_x : @jax_spec.Tensor,
  support_y : ArrayView[Int32],
  num_classes~ : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let (nq, d) = (queries.shape()[0], queries.shape()[1])
  let ns = support_x.shape()[0]
  let qd = queries.to_doubles()
  let sd = support_x.to_doubles()
  let out = Array::make(nq * num_classes, 0.0)
  for q = 0; q < nq; q = q + 1 {
    let mut qnorm = 0.0
    for j = 0; j < d; j = j + 1 {
      let v = qd[q * d + j]
      qnorm = qnorm + v * v
    }
    qnorm = qnorm.sqrt().max(1.0e-12)
    let sims = Array::make(ns, 0.0)
    let mut max_s = -1.0e308
    for s = 0; s < ns; s = s + 1 {
      let mut dot = 0.0
      let mut snorm = 0.0
      for j = 0; j < d; j = j + 1 {
        let sv = sd[s * d + j]
        dot = dot + qd[q * d + j] * sv
        snorm = snorm + sv * sv
      }
      let sim = dot / (qnorm * snorm.sqrt().max(1.0e-12))
      sims[s] = sim
      if sim > max_s {
        max_s = sim
      }
    }
    let mut denom = 0.0
    for s = 0; s < ns; s = s + 1 {
      let w = @math.exp(sims[s] - max_s)
      sims[s] = w
      denom = denom + w
    }
    for s = 0; s < ns; s = s + 1 {
      let c = support_y[s]
      if c >= 0 && c < num_classes {
        out[q * num_classes + c] = out[q * num_classes + c] + sims[s] / denom
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[nq, num_classes])
}

///|
/// Relation Network similarity score comparing query and prototype vectors via L1 distance.
pub fn rel_net_score(
  query : @jax_spec.Tensor,
  proto : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let qd = query.to_doubles()
  let pd = proto.to_doubles()
  let n = qd.length().min(pd.length())
  if n == 0 {
    return 0.0
  }
  let mut dist = 0.0
  for i = 0; i < n; i = i + 1 {
    dist = dist + (qd[i] - pd[i]).abs()
  }
  1.0 / (1.0 + @math.exp(dist / n.to_double()))
}
