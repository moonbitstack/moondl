///|
/// Input dispatch axis for `MoeContainer`.
pub(all) enum InputMode {
  Shared
  PositionalSplit(Array[Int32])
  SemiDynamic(static_channels~ : Int32)
}

///|
/// Load-balancing auxiliary loss rule for `TopK` routers.
pub(all) enum BalanceKind {
  Switch
  GShardGate
  UniformMse
  RouterZLoss
  Custom((@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused)
}

///|
/// Routing and load-balancing axis for `MoeContainer`.
pub(all) enum RouterSpec {
  Dense
  TopK(
    k~ : Int32,
    clamp_logit~ : Double,
    dynamic_threshold~ : Double,
    dense_training~ : Bool,
    sparse_inference~ : Bool,
    balance~ : BalanceKind,
  )
}

///|
/// Same-shape expert output fusion rule.
pub(all) enum FusionKind {
  WeightedSum
  Mean
  Max
  GatedResidual
}

///|
/// Feature combination axis (`Fuse` requires identical expert shapes; `Concat` allows heterogeneous sizes).
pub(all) enum CombineMode {
  Fuse(rule~ : FusionKind)
  Concat(axis~ : Int32, gate_scale~ : Bool)
}

///|
/// Auxiliary-loss-free dynamic bias router adjusting per-expert routing biases `b_i += lr * (mean_load - load_i)`
/// during routing selection while leaving gating weights uncontaminated by auxiliary loss gradients.
pub struct AuxFreeRouter {
  num_experts : Int32
  top_k : Int32
  bias_lr : Double
  biases : Array[Double]
}

///|
/// Create an `AuxFreeRouter` for `num_experts` selecting `top_k` experts per token.
pub fn AuxFreeRouter::new(
  num_experts : Int32,
  top_k~ : Int32 = 2,
  bias_lr~ : Double = 0.01,
) -> AuxFreeRouter raise @jax_spec.Refused {
  if num_experts <= 0 || top_k <= 0 || top_k > num_experts {
    raise @jax_spec.InvalidArgument(
      "AuxFreeRouter::new: require 0 < top_k <= num_experts",
    )
  }
  {
    num_experts,
    top_k,
    bias_lr,
    biases: Array::make(num_experts.to_int(), 0.0),
  }
}

///|
/// Select top-k experts per row using `logits + biases` and return `(weights, load_counts)`.
/// When `update_bias` is true, updates `self.biases` in place toward uniform load.
pub fn AuxFreeRouter::route(
  self : AuxFreeRouter,
  logits : @jax_spec.Tensor,
  update_bias~ : Bool = true,
) -> (Array[Double], Array[Int32]) raise @jax_spec.Refused {
  let sh = logits.shape()
  if sh.length() != 2 || sh[1] != self.num_experts {
    raise @jax_spec.ShapeMismatch(
      "AuxFreeRouter::route: expected [tokens, num_experts]",
    )
  }
  let t = sh[0].to_int()
  let e = self.num_experts.to_int()
  let k = self.top_k.to_int()
  let lv = logits.to_doubles()
  let probs = @nn.softmax(logits).to_doubles()
  let loads = Array::make(e, 0)
  let out_w = Array::make(t * e, 0.0)
  for row = 0; row < t; row = row + 1 {
    let base = row * e
    let order = Array::makei(e, fn(i) { i })
    order.sort_by(fn(a, b) {
      let sa = lv[base + a] + self.biases[a]
      let sb = lv[base + b] + self.biases[b]
      if sb < sa {
        -1
      } else if sb > sa {
        1
      } else {
        0
      }
    })
    let mut sum_w = 0.0
    for r = 0; r < k; r = r + 1 {
      let idx = order[r]
      loads[idx] = loads[idx] + 1
      out_w[base + idx] = probs[base + idx]
      sum_w = sum_w + probs[base + idx]
    }
    if sum_w > 0.0 {
      for i = 0; i < e; i = i + 1 {
        out_w[base + i] = out_w[base + i] / sum_w
      }
    }
  }
  if update_bias && t > 0 {
    let mean_load = (t * k).to_double() / e.to_double()
    for i = 0; i < e; i = i + 1 {
      let err = mean_load - loads[i].to_double()
      self.biases[i] = self.biases[i] + self.bias_lr * err
    }
  }
  (out_w, loads)
}

///|
fn clamp_logits(
  t : @jax_spec.Tensor,
  lim : Double,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let vals = t
    .to_doubles()
    .map(fn(v) { if v > lim { lim } else if v < -lim { -lim } else { v } })
  @jax_spec.Tensor::from_array(vals, shape=t.shape())
}

///|
fn compute_balance_loss(
  logits : @jax_spec.Tensor,
  probs : @jax_spec.Tensor,
  kind : BalanceKind,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let e = probs.shape()[probs.ndim() - 1].to_double()
  match kind {
    Switch => {
      let mean_p = probs.mean(axis=0)
      (mean_p * mean_p).sum() * @jax_spec.Tensor::scalar(e)
    }
    GShardGate => {
      let u = probs.mean(axis=0)
      (u * u).sum() * @jax_spec.Tensor::scalar(e)
    }
    UniformMse => {
      let target = @jax_spec.Tensor::scalar(1.0 / e)
      let diff = probs.mean(axis=0) - target
      (diff * diff).mean()
    }
    RouterZLoss => {
      let lse = @jax_spec.logsumexp(logits, axis=logits.ndim() - 1)
      (lse * lse).mean()
    }
    Custom(f) => f(probs)
  }
}

///|
fn route_weights(
  logits_raw : @jax_spec.Tensor,
  spec : RouterSpec,
  ctx : @dl_mod.TrainCtx,
  aux_weight : Double,
) -> Array[Double] raise @jax_spec.Refused {
  let n_exp = logits_raw.shape()[logits_raw.ndim() - 1]
  match spec {
    Dense => Array::make(n_exp, 1.0 / n_exp.to_double())
    TopK(
      k~,
      clamp_logit~,
      dynamic_threshold~,
      dense_training~,
      sparse_inference~,
      balance~,
    ) => {
      let clamped = clamp_logits(logits_raw, clamp_logit)
      let probs = @nn.softmax(clamped)
      let bal = compute_balance_loss(clamped, probs, balance)
      ctx.add_aux_loss(
        "moe_balance",
        bal * @jax_spec.Tensor::scalar(aux_weight),
      )
      let mean_p = probs.mean(axis=0).to_doubles()
      if ctx.tracing ||
        (ctx.training && dense_training) ||
        (!ctx.training && !sparse_inference) {
        return mean_p
      }
      let eff_k = if k < 1 { 1 } else if k > n_exp { n_exp } else { k }
      let order = Array::makei(n_exp, fn(i) { i })
      order.sort_by(fn(a, b) {
        if mean_p[b] < mean_p[a] {
          -1
        } else if mean_p[b] > mean_p[a] {
          1
        } else {
          0
        }
      })
      let weights = Array::make(n_exp, 0.0)
      let mut sum_w = 0.0
      for r = 0; r < eff_k; r = r + 1 {
        let idx = order[r]
        weights[idx] = mean_p[idx]
        sum_w = sum_w + mean_p[idx]
      }
      if sum_w > 0.0 {
        for i = 0; i < n_exp; i = i + 1 {
          weights[i] = weights[i] / sum_w
        }
      }
      if !ctx.training && dynamic_threshold > 0.0 {
        let top1 = order[0]
        let mut rsum = 0.0
        for i = 0; i < n_exp; i = i + 1 {
          if i != top1 && weights[i] < dynamic_threshold {
            weights[i] = 0.0
          }
          rsum = rsum + weights[i]
        }
        if rsum > 0.0 {
          for i = 0; i < n_exp; i = i + 1 {
            weights[i] = weights[i] / rsum
          }
        }
      }
      weights
    }
  }
}
